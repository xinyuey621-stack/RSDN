"""Bounded-memory RSDN variant, not an equivalent implementation of original 712.

The variant uses feature-generated candidate keys instead of an N-way identity
head, sampled local graphs, LayerNorm in place of full-graph BatchNorm, and
candidate-set policy gradients for adversarial negatives. No parameter depends
on the number of graph nodes. Dense adjacency is local to bounded subgraphs.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical


def _finite(name, *values):
    if any(not torch.isfinite(value).all().item() for value in values):
        raise FloatingPointError('Non-finite ' + name)


def _mlp(input_dim, dim, dropout):
    return nn.Sequential(nn.Linear(input_dim, dim), nn.LayerNorm(dim), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(dim, dim), nn.LayerNorm(dim),
                         nn.GELU())


class SubgraphPretrainer(nn.Module):
    """Two local GCN layers followed by Transformer masked identity prediction.

    Padding and masked-node input features are removed before message passing,
    so they cannot leak through neighboring nodes. Identity targets are encoded
    by the same feature-to-key encoder; candidates are supplied by the caller.
    """
    def __init__(self, input_dim, dim=128, heads=4, transformer_layers=3, dropout=.1):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.input_dim, self.dim = input_dim, dim
        self.key_encoder = nn.Sequential(nn.Linear(input_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.mask_token = nn.Parameter(torch.zeros(dim))
        self.center_token = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_token, std=.02)
        nn.init.normal_(self.center_token, std=.02)
        self.gcn_layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(2)])
        self.gcn_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(2)])
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim,
                                       dropout=dropout, activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(transformer_layers)
        ])
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, features, adjacency, valid, mask=None, return_context=True):
        if features.ndim != 3 or features.shape[-1] != self.input_dim:
            raise ValueError('features must have shape [batch, slots, input_dim]')
        batch, slots, _ = features.shape
        if slots < 1 or adjacency.shape != (batch, slots, slots) or valid.shape != (batch, slots):
            raise ValueError('Invalid subgraph adjacency or valid mask shape')
        valid = valid.bool()
        if mask is None:
            mask = torch.zeros_like(valid)
        if mask.shape != valid.shape:
            raise ValueError('mask must have the same shape as valid')
        mask = mask.bool() & valid
        visible = valid & ~mask
        # torch.where also removes NaN padding instead of multiplying NaN by 0.
        cleaned = torch.where(visible.unsqueeze(-1), features, torch.zeros_like(features))
        h = self.key_encoder(cleaned)
        h = torch.where(mask.unsqueeze(-1), self.mask_token, h)
        h = torch.where(valid.unsqueeze(-1), h, torch.zeros_like(h))
        center = torch.zeros_like(h)
        center[:, 0] = self.center_token
        h = h + center * valid.unsqueeze(-1)
        adjacent_valid = valid[:, :, None] & valid[:, None, :]
        adjacency = torch.where(adjacent_valid, adjacency, torch.zeros_like(adjacency)).to(features.dtype)
        adjacency = adjacency + torch.diag_embed(valid.to(features.dtype))
        inverse_degree = adjacency.sum(-1).clamp_min(1).rsqrt()
        normalized = adjacency * inverse_degree[:, :, None] * inverse_degree[:, None, :]
        layers = []
        for layer, norm in zip(self.gcn_layers, self.gcn_norms):
            h = self.dropout(F.gelu(norm(layer(torch.bmm(normalized, h)))))
            h = torch.where(valid.unsqueeze(-1), h, torch.zeros_like(h))
            layers.append(h)
        if not return_context:
            _finite('exported GCN representations', *layers)
            return {'context': None, 'layer0': layers[0], 'layer1': layers[1]}
        # PyTorch attention is undefined when every key is padded. An artificial
        # zero key for empty graphs makes the operation finite; all outputs are
        # masked back to zero and never used as identity targets.
        attention_valid = valid.clone()
        attention_valid[~valid.any(dim=1), 0] = True
        for layer in self.transformer:
            h = layer(h, src_key_padding_mask=~attention_valid)
            h = torch.where(valid.unsqueeze(-1), h, torch.zeros_like(h))
        context = self.final_norm(h)
        context = torch.where(valid.unsqueeze(-1), context, torch.zeros_like(context))
        _finite('subgraph representations', context, *layers)
        return {'context': context, 'layer0': layers[0], 'layer1': layers[1]}

    def identity_loss(self, context, mask, positive_features, candidate_features,
                      positive_ids, candidate_ids):
        queries = context[mask.bool()]
        if len(queries) != len(positive_features) or len(queries) != len(positive_ids):
            raise ValueError('Each masked slot needs one positive feature and ID')
        if len(candidate_features) != len(candidate_ids):
            raise ValueError('Candidate features and IDs must have equal lengths')
        if not len(queries):
            return context.sum() * 0
        queries = F.normalize(queries, dim=-1)
        positives = F.normalize(self.key_encoder(positive_features), dim=-1)
        positive_scores = (queries * positives).sum(-1, keepdim=True)
        candidates = F.normalize(self.key_encoder(candidate_features), dim=-1)
        candidate_scores = queries @ candidates.T
        # The true ID can accidentally occur in a sampled candidate pool. It
        # must not appear a second time as a negative class for that query.
        equal_id = positive_ids.reshape(-1, 1) == candidate_ids.reshape(1, -1)
        candidate_scores = candidate_scores.masked_fill(equal_id, -torch.inf)
        logits = torch.cat((positive_scores, candidate_scores), dim=1) / .2
        loss = F.cross_entropy(logits, torch.zeros(len(queries), device=context.device, dtype=torch.long))
        _finite('sampled identity loss', loss)
        return loss


class PairScorer(nn.Module):
    """Edge logits from bounded batches; symmetric features for undirected edges.

    Dropout is stochastic while training. In evaluation mode an undirected
    score is exactly unchanged by swapping endpoints. Directed features retain
    source/target order, including their signed difference.
    """
    def __init__(self, dim, directed=False, hidden_dim=None, dropout=.1):
        super().__init__()
        self.dim, self.directed = dim, directed
        hidden_dim = dim if hidden_dim is None else hidden_dim
        self.network = nn.Sequential(
            nn.Linear((4 if directed else 3) * dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def forward(self, u, v):
        if u.shape[-1] != self.dim or v.shape[-1] != self.dim:
            raise ValueError('PairScorer embedding dimension mismatch')
        u, v = torch.broadcast_tensors(u, v)
        if self.directed:
            pair = torch.cat((u, v, u * v, u - v), dim=-1)
        else:
            pair = torch.cat((u * v, torch.abs(u - v), (u + v) * .5), dim=-1)
        return self.network(pair).squeeze(-1)


class DualRSDN(nn.Module):
    """Independent encoders, pretrained residuals, adaptive fusion and policy."""
    def __init__(self, input_dim, dim=128, directed=False, dropout=.1):
        super().__init__()
        self.dim = dim
        self.base_a, self.base_b = nn.Linear(input_dim, dim), nn.Linear(input_dim, dim)
        self.scale_a, self.scale_b = nn.Parameter(torch.zeros(dim)), nn.Parameter(torch.zeros(dim))
        self.pre_weight_a = nn.Parameter(torch.ones(dim))
        self.pre_weight_b = nn.Parameter(torch.ones(dim))
        self.encoder_a, self.encoder_b = _mlp(dim, dim, dropout), _mlp(dim, dim, dropout)
        self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.scorers = nn.ModuleDict({name: PairScorer(dim, directed, dropout=dropout)
                                     for name in ('a', 'b', 'fused')})
        self.policy = nn.Sequential(nn.Linear(3, max(8, dim // 2)), nn.Tanh(),
                                    nn.Linear(max(8, dim // 2), 2))

    def encode(self, base, pre0, pre1):
        a = self.encoder_a((1 + self.scale_a) * self.base_a(base) + self.pre_weight_a * pre0)
        b = self.encoder_b((1 + self.scale_b) * self.base_b(base) + self.pre_weight_b * pre1)
        weight = torch.sigmoid(self.gate(torch.cat((a, b), dim=-1)))
        fused = weight * a + (1 - weight) * b
        return a, b, fused

    def score(self, u_emb, v_emb, branch='fused'):
        return self.scorers[branch](u_emb, v_emb)


def _kl_per_row(student, teacher, temperature):
    return F.kl_div(F.log_softmax(student / temperature, dim=-1),
                    F.softmax(teacher.detach() / temperature, dim=-1),
                    reduction='none').sum(-1) * temperature ** 2


def relational_losses(model, a, b, anchor_idx, context_idx, targets, temperature=.7):
    """Sampled PPMI alignment and direction-conditioned node/structure transfer.

    Policy reward is a detached *current teacher-quality surrogate*: choosing
    the branch with lower PPMI alignment error is rewarded. This is not claimed
    to measure actual post-update improvement. The policy graph is independent
    of the embedding graph, permitting separate backwards without retain_graph.
    """
    if temperature <= 0 or targets.ndim != 2 or not targets.numel():
        raise ValueError('Positive temperature and nonempty [anchors, contexts] targets required')
    if context_idx.shape != targets.shape or len(anchor_idx) != len(targets):
        raise ValueError('Context indices and targets must have matching shapes')
    targets = targets.detach()
    scores_a = model.score(a[anchor_idx, None], a[context_idx], branch='a')
    scores_b = model.score(b[anchor_idx, None], b[context_idx], branch='b')
    _finite('relation inputs', scores_a, scores_b, targets)
    target_prob = F.softmax(targets / temperature, dim=-1)
    align_a = F.kl_div(F.log_softmax(scores_a / temperature, -1), target_prob,
                       reduction='none').sum(-1) * temperature ** 2
    align_b = F.kl_div(F.log_softmax(scores_b / temperature, -1), target_prob,
                       reduction='none').sum(-1) * temperature ** 2
    high, low = targets.argmax(-1, keepdim=True), targets.argmin(-1, keepdim=True)
    gap = (targets.gather(1, high) - targets.gather(1, low)).squeeze(-1)
    # Rank the most and least related sampled contexts; equal targets contribute
    # no ordering constraint. Work is O(A*C), never all global node pairs.
    rank_a = F.softplus(-(scores_a.gather(1, high) - scores_a.gather(1, low)).squeeze(-1)) * gap
    rank_b = F.softplus(-(scores_b.gather(1, high) - scores_b.gather(1, low)).squeeze(-1)) * gap
    align_a, align_b = align_a + rank_a, align_b + rank_b
    disagreement = (F.softmax(scores_a / temperature, -1) - F.softmax(scores_b / temperature, -1)).square().mean(-1)
    states = torch.stack((align_a, align_b, disagreement), dim=-1).detach()
    distribution = Categorical(logits=model.policy(states))
    direction = distribution.sample()  # 0: A teaches B; 1: B teaches A.
    node_b_from_a = (b[anchor_idx] - a[anchor_idx].detach()).square().mean(-1)
    node_a_from_b = (a[anchor_idx] - b[anchor_idx].detach()).square().mean(-1)
    b_from_a = _kl_per_row(scores_b, scores_a, temperature) + .1 * node_b_from_a
    a_from_b = _kl_per_row(scores_a, scores_b, temperature) + .1 * node_a_from_b
    distill = torch.where(direction == 0, b_from_a, a_from_b).mean()
    rewards = torch.stack((align_b - align_a, align_a - align_b), dim=-1).detach()
    reward = rewards.gather(1, direction[:, None]).squeeze(-1)
    baseline = (distribution.probs.detach() * rewards).sum(-1)
    advantage = (reward - baseline).detach()
    policy = -(distribution.log_prob(direction) * advantage).mean() - .01 * distribution.entropy().mean()
    result = {'align': .5 * (align_a.mean() + align_b.mean()), 'distill': distill,
              'policy': policy, 'reward': reward.mean().detach()}
    _finite('relation losses', *result.values())
    return result


def _checked_step(loss, module, optimizer):
    _finite('optimization loss', loss)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    parameters = [parameter for parameter in module.parameters() if parameter.grad is not None]
    if not parameters:
        raise RuntimeError('Optimizer loss has no gradient path to its model')
    _finite('optimization gradients', *(parameter.grad for parameter in parameters))
    norm = torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
    optimizer.step()
    return float(norm.detach())


def adversarial_candidate_step(generator, discriminator, anchor, positive, candidates,
                               optimizer_g, optimizer_d):
    """Train a discriminator and a genuine candidate sampling policy.

    The generator's categorical sample receives REINFORCE gradients from the
    detached discriminator log-probability reward, with a candidate expectation
    baseline. All supplied embeddings are detached from the main RSDN graph.
    """
    if candidates.ndim != 3 or not candidates.shape[0] or not candidates.shape[1]:
        raise ValueError('Nonempty candidates [batch, candidates, dim] required')
    if anchor.shape != positive.shape or anchor.shape != candidates[:, 0].shape:
        raise ValueError('Anchor, positive and candidate embedding shapes disagree')
    if {id(p) for p in generator.parameters()} & {id(p) for p in discriminator.parameters()}:
        raise ValueError('Generator and discriminator must have independent parameters')
    anchor, positive, candidates = anchor.detach(), positive.detach(), candidates.detach()
    logits = generator(anchor[:, None], candidates)
    _finite('generator logits', logits)
    distribution = Categorical(logits=logits)
    selected = distribution.sample()
    batch = torch.arange(len(anchor), device=anchor.device)
    chosen = candidates[batch, selected]
    real_scores, fake_scores = discriminator(anchor, positive), discriminator(anchor, chosen)
    d_loss = .5 * (F.binary_cross_entropy_with_logits(real_scores, torch.ones_like(real_scores)) +
                  F.binary_cross_entropy_with_logits(fake_scores, torch.zeros_like(fake_scores)))
    d_norm = _checked_step(d_loss, discriminator, optimizer_d)
    with torch.no_grad():
        rewards = F.logsigmoid(discriminator(anchor[:, None], candidates))
        reward = rewards[batch, selected]
        baseline = (distribution.probs.detach() * rewards).sum(-1)
        advantage = reward - baseline
    g_loss = -(distribution.log_prob(selected) * advantage).mean() - .01 * distribution.entropy().mean()
    g_norm = _checked_step(g_loss, generator, optimizer_g)
    stats = {'generator_loss': float(g_loss.detach()), 'discriminator_loss': float(d_loss.detach()),
             'reward': float(reward.mean()), 'entropy': float(distribution.entropy().mean().detach()),
             'generator_grad_norm': g_norm, 'discriminator_grad_norm': d_norm}
    return selected.detach(), stats
