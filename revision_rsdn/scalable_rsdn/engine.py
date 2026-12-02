"""Streamed RSDN training. Node tables remain on CPU/disk; GPU sees batches only."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from .models import (SubgraphPretrainer, DualRSDN, PairScorer,
                     relational_losses, adversarial_candidate_step)
from .data import sample_subgraphs, sample_walk_context, sample_non_neighbors


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def finite_step(loss, optimizer, parameters, clip=5.):
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss; run stopped, no benchmark result produced.')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    optimizer.step()


def build_base_features(graph, position, output, use_features=True, chunk_size=65536):
    """Fit feature scaling on transductive node inputs, never held-out edges/labels."""
    raw = graph.node_features if use_features else None
    n, k = position.shape
    raw_dim = 0 if raw is None else raw.shape[1]
    width = k + raw_dim + 1
    result = np.lib.format.open_memmap(Path(output) / 'base_features.npy', mode='w+',
                                       dtype=np.float32, shape=(n, width))
    sums, squares = np.zeros(width, np.float64), np.zeros(width, np.float64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block = np.empty((end - start, width), np.float32)
        block[:, :k] = position[start:end]
        if raw is not None:
            block[:, k:k + raw_dim] = raw[start:end]
        block[:, -1] = np.log1p(np.diff(graph.adj.indptr[start:end + 1]))
        if not np.isfinite(block).all():
            raise FloatingPointError('Non-finite structural/node features')
        result[start:end] = block
        sums += block.sum(0, dtype=np.float64)
        squares += np.square(block.astype(np.float64)).sum(0)
    mean = sums / n
    scale = np.sqrt(np.maximum(squares / n - mean**2, 0))
    scale[scale < 1e-8] = 1.
    for start in range(0, n, chunk_size):
        result[start:start + chunk_size] = (result[start:start + chunk_size] - mean) / scale
    result.flush()
    write_json(Path(output) / 'feature_scaling.json', {
        'mean': mean.tolist(), 'scale': scale.tolist(), 'position_dim': k,
        'node_feature_dim': raw_dim, 'degree_feature': 'log1p_unweighted_train_degree',
        'scope': 'all_transductive_node_inputs_no_heldout_edges_or_labels',
    })
    return result


def _subgraph_inputs(graph, features, centers, args, rng, device):
    ids, adjacency, valid = sample_subgraphs(graph.adj, centers, args.subgraph_size,
                                             args.fanout, rng)
    x = np.asarray(features[np.maximum(ids, 0)], dtype=np.float32)
    x[~valid] = 0
    return ids, torch.from_numpy(x).to(device), torch.as_tensor(adjacency, device=device), \
        torch.as_tensor(valid, dtype=torch.bool, device=device)


def pretrain(graph, features, args, output, device, metrics):
    model = SubgraphPretrainer(features.shape[1], args.dim, args.heads,
                              args.transformer_layers, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed + 100)
    history = []
    for epoch in range(args.pretrain_epochs):
        model.train()
        total_loss, masks_seen, centers_seen, steps = 0., 0, 0, 0
        with metrics.stage('pretrain_epoch_%03d' % (epoch + 1)):
            order = rng.permutation(graph.num_nodes)
            for start in range(0, len(order), args.pretrain_batch_size):
                centers = order[start:start + args.pretrain_batch_size]
                ids, x, adjacency, valid = _subgraph_inputs(graph, features, centers, args, rng, device)
                mask = np.zeros(ids.shape, dtype=bool)
                for row in range(len(ids)):
                    slots = np.flatnonzero(ids[row] >= 0)
                    masked_slots = rng.choice(slots, max(1, int(len(slots) * args.mask_ratio)), replace=False)
                    mask[row, masked_slots] = True
                mask_t = torch.as_tensor(mask, device=device)
                targets = ids[mask]
                candidates = rng.choice(graph.num_nodes, min(args.identity_candidates, graph.num_nodes), replace=False)
                encoded = model(x, adjacency, valid, mask_t)
                loss = model.identity_loss(encoded['context'], mask_t,
                    torch.as_tensor(np.asarray(features[targets]), device=device),
                    torch.as_tensor(np.asarray(features[candidates]), device=device),
                    torch.as_tensor(targets, device=device), torch.as_tensor(candidates, device=device))
                finite_step(loss, optimizer, model.parameters())
                total_loss += float(loss.detach()) * len(targets)
                masks_seen += len(targets)
                centers_seen += len(centers)
                steps += 1
                if args.pretrain_max_steps and steps >= args.pretrain_max_steps:
                    break
        entry = {'epoch': epoch + 1, 'loss': total_loss / max(masks_seen, 1),
                 'centers': centers_seen, 'masked_targets': masks_seen, 'steps': steps,
                 'full_node_pass': centers_seen == graph.num_nodes}
        history.append(entry)
        write_json(output / 'pretrain_history.json', history)
        print('pretrain ' + json.dumps(entry), flush=True)
    torch.save({'state_dict': model.state_dict(), 'input_dim': features.shape[1],
                'dim': args.dim, 'heads': args.heads, 'transformer_layers': args.transformer_layers,
                'dropout': args.dropout}, output / 'pretrain.pt')
    model.eval()
    paths = [output / 'pretrained_layer0.npy', output / 'pretrained_layer1.npy']
    tables = [np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
               shape=(graph.num_nodes, args.dim)) for path in paths]
    export_rng = np.random.default_rng(args.seed + 101)
    with metrics.stage('pretrain_export'), torch.no_grad():
        for start in range(0, graph.num_nodes, args.pretrain_batch_size):
            centers = np.arange(start, min(graph.num_nodes, start + args.pretrain_batch_size))
            _, x, adjacency, valid = _subgraph_inputs(graph, features, centers, args, export_rng, device)
            encoded = model(x, adjacency, valid, return_context=False)
            for index, table in enumerate(tables):
                values = encoded['layer%d' % index][:, 0].cpu().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError('Non-finite pretrained representations')
                table[centers] = values
        for table in tables:
            table.flush()
    del model, optimizer
    return tables


def _candidate_pool(graph, sources, positive, count, rng):
    pool = sample_non_neighbors(graph.train_adj, sources, count, rng)
    for _ in range(64):
        rows, columns = np.nonzero(pool == positive[:, None])
        if not len(rows):
            return pool
        pool[rows, columns] = sample_non_neighbors(graph.train_adj, sources[rows], 1, rng)[:, 0]
    raise RuntimeError('Could not construct non-edge candidates excluding current positive targets')


def _proposal_features(pretrained, ids, device):
    # Frozen pretrained features make proposal scoring independent of an N-row GPU table.
    values = (np.asarray(pretrained[0][ids]) + np.asarray(pretrained[1][ids])) * .5
    return torch.as_tensor(values, device=device)


def _adversary_batch(graph, pretrained, sources, positive, args, rng, device,
                     generator, discriminator, optimizer_g, optimizer_d):
    pool = _candidate_pool(graph, sources, positive, args.candidate_count, rng)
    selected, stats = adversarial_candidate_step(generator, discriminator,
        _proposal_features(pretrained, sources, device),
        _proposal_features(pretrained, positive, device),
        _proposal_features(pretrained, pool, device), optimizer_g, optimizer_d)
    chosen = selected.detach().cpu().numpy()
    uniform = rng.random(len(sources)) < args.uniform_negative_fraction
    chosen[uniform] = rng.integers(args.candidate_count, size=int(uniform.sum()))
    return pool[np.arange(len(sources)), chosen], stats


def train_main(graph, features, pretrained, ppmi, args, output, device, metrics):
    model = DualRSDN(features.shape[1], args.dim, graph.directed, args.dropout).to(device)
    generator = PairScorer(args.dim, graph.directed, dropout=0.).to(device)
    discriminator = PairScorer(args.dim, graph.directed, dropout=0.).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=args.gan_lr)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.gan_lr)
    rng = np.random.default_rng(args.seed + 200)
    active = np.flatnonzero(np.diff(graph.adj.indptr) > 0)
    if not len(active):
        raise ValueError('Training graph has no non-isolated node')
    # Warmup is separately measured; the generator has a real log-probability gradient.
    with metrics.stage('negative_sampler_warmup'):
        warmup_history = []
        for step in range(args.gan_warmup_steps):
            edge_ids = rng.integers(len(graph.train_edges), size=args.main_batch_size)
            edges = np.asarray(graph.train_edges[edge_ids])
            _, stats = _adversary_batch(graph, pretrained, edges[:, 0], edges[:, 1], args,
                rng, device, generator, discriminator, optimizer_g, optimizer_d)
            warmup_history.append({'step': step + 1, **stats})
        write_json(output / 'sampler_history.json', warmup_history)
    history = []
    for epoch in range(args.epochs):
        model.train()
        steps, pairs_seen, totals = 0, 0, {}
        with metrics.stage('main_epoch_%03d' % (epoch + 1)):
            for repeat in range(args.main_pairs_per_node):
                order = rng.permutation(active)
                for start in range(0, len(order), args.main_batch_size):
                    sources = order[start:start + args.main_batch_size]
                    walks = sample_walk_context(graph.adj, sources, max(1, args.walk_length - 1), rng)
                    positive = walks[np.arange(len(sources)), rng.integers(walks.shape[1], size=len(sources))]
                    positive = np.where(positive == sources, walks[:, 0], positive)
                    negatives, sampler_stats = _adversary_batch(graph, pretrained, sources, positive,
                        args, rng, device, generator, discriminator, optimizer_g, optimizer_d)
                    anchors = sources[:min(args.anchors, len(sources))]
                    local = sample_walk_context(graph.adj, anchors, args.contexts, rng)
                    distant = sample_non_neighbors(graph.train_adj, anchors, args.contexts, rng)
                    contexts = np.concatenate((local, distant), axis=1)
                    targets = ppmi.lookup(np.broadcast_to(anchors[:, None], contexts.shape), contexts)
                    # Encode only the union actually consumed by this loss.
                    edge_sources = np.concatenate((sources, sources))
                    edge_targets = np.concatenate((positive, negatives))
                    flat = np.concatenate((edge_sources, edge_targets, anchors, contexts.ravel()))
                    unique, inverse = np.unique(flat, return_inverse=True)
                    e = len(edge_sources)
                    u = torch.as_tensor(inverse[:e], device=device)
                    v = torch.as_tensor(inverse[e:2 * e], device=device)
                    anchor_idx = torch.as_tensor(inverse[2 * e:2 * e + len(anchors)], device=device)
                    context_idx = torch.as_tensor(inverse[2 * e + len(anchors):].reshape(contexts.shape), device=device)
                    a, b, fused = model.encode(
                        torch.as_tensor(np.asarray(features[unique]), device=device),
                        torch.as_tensor(np.asarray(pretrained[0][unique]), device=device),
                        torch.as_tensor(np.asarray(pretrained[1][unique]), device=device))
                    y = torch.cat((torch.ones(len(sources), device=device), torch.zeros(len(sources), device=device)))
                    sup_a = F.binary_cross_entropy_with_logits(model.score(a[u], a[v], 'a'), y)
                    sup_b = F.binary_cross_entropy_with_logits(model.score(b[u], b[v], 'b'), y)
                    gate = F.binary_cross_entropy_with_logits(model.score(fused[u], fused[v], 'fused'), y)
                    relation = relational_losses(model, a, b, anchor_idx, context_idx,
                                                 torch.as_tensor(targets, device=device))
                    loss = sup_a + sup_b + args.gate_weight * gate \
                           + args.align_weight * relation['align'] \
                           + args.distill_weight * relation['distill'] + relation['policy']
                    finite_step(loss, optimizer, model.parameters())
                    components = {'loss': float(loss.detach()), 'supervision': float((sup_a + sup_b).detach()),
                        'gate': float(gate.detach()), 'alignment': float(relation['align'].detach()),
                        'distillation': float(relation['distill'].detach()), 'policy': float(relation['policy'].detach())}
                    components.update({key: float(value) for key, value in sampler_stats.items()})
                    for key, value in components.items():
                        totals[key] = totals.get(key, 0.) + value * len(sources)
                    pairs_seen += len(sources)
                    steps += 1
                    if args.main_max_steps and steps >= args.main_max_steps:
                        break
                if args.main_max_steps and steps >= args.main_max_steps:
                    break
        entry = {'epoch': epoch + 1, 'steps': steps, 'positive_pairs': pairs_seen,
                 'negative_pairs': pairs_seen, 'active_nodes': len(active),
                 'planned_positive_pairs': len(active) * args.main_pairs_per_node,
                 **{key: value / max(pairs_seen, 1) for key, value in totals.items()}}
        history.append(entry)
        write_json(output / 'main_history.json', history)
        print('main ' + json.dumps(entry), flush=True)
        torch.save({'model': model.state_dict(), 'generator': generator.state_dict(),
                    'discriminator': discriminator.state_dict(), 'epoch': epoch + 1,
                    'input_dim': features.shape[1], 'dim': args.dim, 'directed': graph.directed}, output / 'main.pt')
    model.eval()
    embeddings = np.lib.format.open_memmap(output / 'embeddings.npy', mode='w+',
                    dtype=np.float32, shape=(graph.num_nodes, args.dim))
    with metrics.stage('embedding_export'), torch.no_grad():
        for start in range(0, graph.num_nodes, args.export_batch_size):
            end = min(graph.num_nodes, start + args.export_batch_size)
            # Copies prevent PyTorch exposing a read-only memory-mapped array for mutation.
            _, _, fused = model.encode(torch.tensor(np.asarray(features[start:end]), device=device),
                torch.tensor(np.asarray(pretrained[0][start:end]), device=device),
                torch.tensor(np.asarray(pretrained[1][start:end]), device=device))
            block = fused.cpu().numpy()
            if not np.isfinite(block).all():
                raise FloatingPointError('Non-finite final node representations')
            embeddings[start:end] = block
        embeddings.flush()
    return embeddings
