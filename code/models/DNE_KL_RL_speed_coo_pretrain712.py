import itertools
import os
import random
import warnings
import math
from torch.nn import MarginRankingLoss, KLDivLoss
from models.node2vec import Node2Vec
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import torch.nn.functional as F
from collections import defaultdict
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from collections import defaultdict
import numpy as np
import networkx as nx
import os
from tqdm import tqdm
from models.le import LE
from utils.walker import RandomWalker

class ContrastiveLoss(nn.Module):

    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, y_true, y_pred):
        y_true = y_true.float()
        square_pred = torch.square(y_pred)
        margin_square = torch.square(torch.clamp(self.margin - y_pred, min=0))
        loss_contrastive = torch.mean((1 - y_true) * square_pred + y_true * margin_square)
        pairwise_loss = (1 - y_true.float()) * square_pred + y_true.float() * margin_square
        return (loss_contrastive, pairwise_loss)

class GraphMLP1(nn.Module):

    def __init__(self, x_pos_dim, x_dim=None, hidden_dim=128, dropout=0.3, n_heads=4):
        super(GraphMLP1, self).__init__()
        self.use_dual_encoding = x_dim is not None
        hidden_dim_pos = hidden_dim // 2 if self.use_dual_encoding else hidden_dim
        self.encoder_pos = MLP(x_pos_dim, hidden_dim_pos, dropout)
        self.encoder_feat = MLP(x_dim, hidden_dim // 2, dropout) if self.use_dual_encoding else None
        self.similarity2 = Similarity2(hidden_dim, activation_fn=None)
        self.similarity = Similarity(hidden_dim, out_dim=1, activation_fn=torch.sigmoid)

    def reset_parameters(self):
        self.encoder_pos.reset_parameters()
        if self.encoder_feat:
            self.encoder_feat.reset_parameters()
        if self.cross_attention:
            for module in self.cross_attention.children():
                if hasattr(module, 'reset_parameters'):
                    module.reset_parameters()

    def dual_encoder(self, x_pos, x_feat=None, edge_index=None):
        z_pos = self.encoder_pos(x_pos)
        z_feat = self.encoder_feat(x_feat) if self.encoder_feat and x_feat is not None else None
        if x_feat is not None:
            out = torch.cat((z_pos, z_feat), dim=1)
        else:
            out = z_pos
        return out

    def forward(self, x_pos_1, x_pos_2, x_feat_1=None, x_feat_2=None):
        h_1 = self.dual_encoder(x_pos_1, x_feat_1)
        h_2 = self.dual_encoder(x_pos_2, x_feat_2)
        h = torch.stack((h_1, h_2), dim=1)
        out = self.similarity(h)
        return out

class GraphMLP2(nn.Module):

    def __init__(self, x_pos_dim, x_dim=None, hidden_dim=128, dropout=0.3, n_heads=4):
        super(GraphMLP2, self).__init__()
        self.use_dual_encoding = x_dim is not None
        hidden_dim_pos = hidden_dim // 2 if self.use_dual_encoding else hidden_dim
        self.encoder_pos = MLP(x_pos_dim, hidden_dim_pos, dropout)
        self.encoder_feat = MLP(256, hidden_dim // 2, dropout) if self.use_dual_encoding else None
        self.similarity = Similarity(hidden_dim, out_dim=1, activation_fn=torch.sigmoid)
        self.similarity2 = Similarity2(hidden_dim, activation_fn=None)

    def reset_parameters(self):
        self.encoder_pos.reset_parameters()
        if self.encoder_feat:
            self.encoder_feat.reset_parameters()
        if self.cross_attention:
            for module in self.cross_attention.children():
                if hasattr(module, 'reset_parameters'):
                    module.reset_parameters()

    def dual_encoder(self, x_pos, x_feat=None, edge_index=None):
        z_pos = self.encoder_pos(x_pos)
        z_feat = self.encoder_feat(x_feat) if self.encoder_feat and x_feat is not None else None
        if x_feat is not None:
            out = torch.cat((z_pos, z_feat), dim=1)
        else:
            out = z_pos
        return out

    def forward(self, x_pos_1, x_pos_2, x_feat_1=None, x_feat_2=None):
        h_1 = self.dual_encoder(x_pos_1, x_feat_1)
        h_2 = self.dual_encoder(x_pos_2, x_feat_2)
        h = torch.stack((h_1, h_2), dim=1)
        out, = self.similarity(h)
        return out

class Similarity(nn.Module):

    def __init__(self, input_dim, out_dim=1, activation_fn=None):
        super(Similarity, self).__init__()
        self.dense = nn.Linear(input_dim, out_dim)
        self.activation_fn = activation_fn

    def forward(self, x):
        l1_distance = torch.abs(x[:, 0, :] - x[:, 1, :])
        output = self.dense(l1_distance)
        if self.activation_fn:
            output = self.activation_fn(output)
        return output

class Similarity2(nn.Module):

    def __init__(self, input_dim, out_dim=1, activation_fn=None):
        super(Similarity2, self).__init__()
        self.dense = nn.Linear(input_dim, out_dim)
        self.activation_fn = activation_fn

    def forward(self, x):
        l1_distance = torch.abs(x[:, 0, :] - x[:, 1, :])
        output = self.dense(l1_distance)
        if self.activation_fn:
            output = self.activation_fn(output)
        return output

class MLP(nn.Module):

    def __init__(self, input_dim, hidden_dim, dropout=0.3):
        super(MLP, self).__init__()
        self.mlp_layers = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.BatchNorm1d(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.BatchNorm1d(hidden_dim), nn.Dropout(dropout))

    def forward(self, x):
        z = self.mlp_layers(x)
        return z

class GraphGANGenerator(nn.Module):

    def __init__(self, embed_dim, hidden_dim, temperature=1.0):
        super().__init__()
        self.edge_predictor = nn.Sequential(nn.Linear(4 * embed_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())
        self.temperature = temperature
        self.kl_weight = 0.1

    def forward(self, u_emb, v_emb):
        edge_feat = torch.cat([u_emb, v_emb], dim=-1)
        return self.edge_predictor(edge_feat).squeeze()

    def sample(self, graph, node_emb, num_samples):
        all_nodes = list(graph.nodes())
        device = node_emb.device
        n = len(all_nodes)
        if isinstance(node_emb, np.ndarray):
            node_emb = torch.FloatTensor(node_emb).to(device)
        if not hasattr(self, 'node_to_idx'):
            self.node_to_idx = {node: i for i, node in enumerate(all_nodes)}
        valid_edges = []
        attempts = 0
        max_attempts = num_samples * 5
        while len(valid_edges) < num_samples and attempts < max_attempts:
            u_node = np.random.choice(all_nodes)
            u_idx = self.node_to_idx[u_node]
            try:
                u_emb = node_emb[u_idx:u_idx + 1]
            except IndexError:
                print(f'Index error: u_idx={u_idx}, node_emb shape={node_emb.shape}')
                continue
            with torch.no_grad():
                sim_scores = torch.mm(node_emb, u_emb.t()).squeeze()
                sim_scores[u_idx] = -float('inf')
                probs = F.softmax(sim_scores, dim=0)
                v_idx = torch.multinomial(probs, 1).item()
                v_node = all_nodes[v_idx]
                if not graph.has_edge(u_node, v_node):
                    valid_edges.append((u_node, v_node))
            attempts += 1
        if len(valid_edges) < num_samples:
            print(f'Warning: Only generated {len(valid_edges)}/{num_samples} valid edges')
            valid_edges += self._random_padding(graph, num_samples - len(valid_edges))
        return torch.tensor(valid_edges).t().to(device)

    def _get_prob_matrix(self, node_emb):
        n = len(node_emb)
        with torch.no_grad():
            sim_matrix = torch.mm(node_emb, node_emb.t())
            prob_matrix = torch.sigmoid(sim_matrix)
            prob_matrix.fill_diagonal_(0)
            prob_matrix /= prob_matrix.sum()
        return prob_matrix

    def _sample_pair(self, nodes, prob_matrix):
        prob = prob_matrix.cpu().numpy()
        np.fill_diagonal(prob, 0)
        prob /= prob.sum()
        flat_idx = np.random.choice(len(prob) ** 2, p=prob.flatten())
        u, v = np.unravel_index(flat_idx, prob.shape)
        return (nodes[u], nodes[v])

    def _random_padding(self, graph, num):
        nodes = list(graph.nodes())
        return [(np.random.choice(nodes), np.random.choice(nodes)) for _ in range(num)]

class GraphGANDiscriminator(nn.Module):

    def __init__(self, node_embedding_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * node_embedding_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, node_embeddings, edges):
        src_emb = node_embeddings[edges[0]]
        dst_emb = node_embeddings[edges[1]]
        edge_features = torch.cat([src_emb, dst_emb], dim=1)
        return self.net(edge_features).squeeze()

def edge_jaccard(u, v, x, y, adjacency_dict):
    neighbors_uv = set(adjacency_dict[u].keys()) | set(adjacency_dict[v].keys())
    neighbors_xy = set(adjacency_dict[x].keys()) | set(adjacency_dict[y].keys())
    union_nodes = neighbors_uv | neighbors_xy
    intersection_nodes = neighbors_uv & neighbors_xy
    if len(union_nodes) == 0:
        return 0.0
    else:
        return len(intersection_nodes) / len(union_nodes)

def convert_neighbors_dict(neighbors_dict_all, node2idx):
    converted_dict = {}
    for node, neighbors in neighbors_dict_all.items():
        if node in node2idx:
            new_node = node2idx[node]
            new_neighbors = [node2idx[nei] for nei in neighbors if nei in node2idx]
            converted_dict[new_node] = new_neighbors
    return converted_dict

class PolicyNetwork(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(state_dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 2))

    def forward(self, state):
        action_prob = torch.softmax(self.fc(state), dim=-1)
        return action_prob
from models.node2vec2 import Node2Vec2

def compute_co_occurrence(walks, num_nodes, hops=3, rank=64, device='cuda'):
    if isinstance(num_nodes, torch.Tensor):
        num_nodes = int(num_nodes.max().item()) + 1
    elif not isinstance(num_nodes, int):
        raise TypeError('num_nodes must be int or 1-D Tensor of node ids')
    C = torch.zeros(num_nodes, num_nodes, device=device)
    for walk in walks:
        walk = walk if isinstance(walk, list) else walk.tolist()
        for i, u in enumerate(walk):
            for v in walk[i + 1:i + hops + 1]:
                C[u, v] += 1
                C[v, u] += 1
    total = C.sum()
    P_uv = C / (total + 1e-09)
    P_u = P_uv.sum(1, keepdim=True)
    S = torch.log(P_uv / (P_u @ P_u.t() + 1e-09) + 1e-09)
    S = torch.clamp(S, min=0)
    U, Sigma, _ = torch.svd_lowrank(S, q=rank)
    E = U @ torch.diag(Sigma.sqrt())
    return (S, E)
import torch
import torch.nn as nn

class AdaptiveGate(nn.Module):

    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.gate_network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2), nn.Softmax(dim=1))

    def forward(self, phi_emb, psi_emb, node_features=None):
        if node_features is not None:
            gate_input = torch.cat([phi_emb, psi_emb, node_features], dim=1)
        else:
            gate_input = torch.cat([phi_emb, psi_emb], dim=1)
        weights = self.gate_network(gate_input)
        w_phi = weights[:, 0].unsqueeze(1)
        w_psi = weights[:, 1].unsqueeze(1)
        return (w_phi * phi_emb + w_psi * psi_emb, weights)
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

class FreeKD_DNE_QL_speed:

    def __init__(self, graph, feat, neighbors_dict_all, args, hidden_dim=256, num_pos_features=128, gamma=0.2, lr=0.001, mu=0.5, rho=0.5):
        self.args = args
        self.embed_size = self.args.embed_size if self.args else 128
        self.mu = mu
        self.rho = rho
        self.graph = graph
        self.feat = feat
        self.hidden_dim = hidden_dim
        self.num_pos_features = num_pos_features
        self.num_features = feat.shape[1] if feat is not None else None
        self.reward_baseline = 0.0
        self.baseline_decay = 0.9
        self.idx2node, self.node2idx = self._preprocess_nxgraph(graph)
        self.neighbors_dict_all_ID = convert_neighbors_dict(neighbors_dict_all, self.node2idx)
        self.graph_ = nx.relabel_nodes(graph, self.node2idx)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.edge_index = self._get_edge_index(graph).to(self.device)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.loss_history = []
        self.loss_history_phi_ = []
        self.loss_history_psi_ = []
        self.baseline = 0.0
        self.prev_batch_rewards = None
        self.projection = nn.Linear(32, self.hidden_dim).to(self.device)
        from paths import load_pretrained_embeddings
        self.retrain_x_pos1, self.retrain_x_pos2 = load_pretrained_embeddings(args, self.graph.number_of_nodes(), self.num_pos_features, self.device)
        self.existing_edges = set((frozenset((u, v)) for u, v in self.graph_.edges()))
        self.is_directed = nx.is_directed(graph)
        self._embeddings = {}
        self.gamma = gamma
        self.history = []

    def _get_edge_index(self, graph):
        edges = list(graph.edges())
        edge_index = torch.tensor([[self.node2idx[u], self.node2idx[v]] for u, v in edges], dtype=torch.long).t().contiguous()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return edge_index.to(self.device)

    def _build_global_graph(self, node_pairs):
        G = nx.Graph()
        G.add_edges_from(node_pairs.cpu().numpy())
        return G

    def _preprocess_nxgraph(self, graph):
        node2idx = {node: i for i, node in enumerate(graph.nodes())}
        idx2node = {i: node for node, i in node2idx.items()}
        return (idx2node, node2idx)

    def _simulate_walks(self, n, l, p, q, use_rejection_sampling=True):
        walker = RandomWalker(self.graph, p=p, q=q, use_rejection_sampling=use_rejection_sampling)
        walker.preprocess_transition_probs()
        walks = walker.simulate_walks(num_walks=n, walk_length=l, workers=1, verbose=1)
        return walks

    def deduplicate_edges(self, edge_tensor):
        if edge_tensor.numel() == 0:
            return edge_tensor
        u = edge_tensor[0].cpu().numpy()
        v = edge_tensor[1].cpu().numpy()
        seen = set()
        unique_idx = []
        for i, (ui, vi) in enumerate(zip(u, v)):
            key = (ui, vi) if ui <= vi else (vi, ui)
            if key not in seen:
                seen.add(key)
                unique_idx.append(i)
        unique_idx = torch.tensor(unique_idx, dtype=torch.long, device=edge_tensor.device)
        return edge_tensor[:, unique_idx]

    def prepare_data(self, n, l, p, q, top_k_ratio: float=1.0, uniform_ratio: float=0.7, seed: int=0, verbose: bool=True):
        torch.manual_seed(seed)
        np.random.seed(seed)
        walks = self._simulate_walks(n=n, l=l, p=p, q=q)
        targets = [walk[0] for walk in walks]
        positive_pairs = torch.tensor([(target, context) for target, walk in zip(targets, walks) for context in walk[1:]], dtype=torch.long, device=self.device)
        print('GAN+random固定比例不保证锚节点不变')
        positive_set = set(((u.item(), v.item()) for u, v in positive_pairs))
        positive_set |= set(((v.item(), u.item()) for u, v in positive_pairs))
        total_negative = int(len(positive_pairs) * top_k_ratio)
        uniform_num = int(total_negative * uniform_ratio)
        gan_num = total_negative - uniform_num
        if verbose:
            print(f'[HybridSampling] total_pos={len(positive_pairs)} total_neg={total_negative} uniform={uniform_num} gan={gan_num}')
        negative_list = []
        if uniform_num > 0:
            uniform_pairs = self._uniform_sampling(num_samples=uniform_num, exclude_set=positive_set)
            negative_list.append(uniform_pairs)
        if gan_num > 0:
            if self.gan_generator is None or self.gan_discriminator is None:
                raise RuntimeError('gan_num > 0 但未提供 gan_generator / gan_discriminator！')
            node_emb = torch.from_numpy(self.compute_pos_emb()).float().to(self.device)
            gan_pairs = self.generate_negative_samples(generator=self.gan_generator, discriminator=self.gan_discriminator, node_embeddings=node_emb, num_samples=gan_num, positive_set=positive_set)
            negative_list.append(gan_pairs.t())
        if len(negative_list) > 0:
            negative_pairs = torch.cat(negative_list, dim=0)
        else:
            negative_pairs = torch.empty((0, 2), dtype=torch.long, device=self.device)
        neg_edges_t = negative_pairs.t()
        neg_edges_t = self.filter_edges(neg_edges_t, positive_set, self.device)
        neg_edges_t = self.deduplicate_edges(neg_edges_t)
        if neg_edges_t.size(1) < total_negative:
            need_more = total_negative - neg_edges_t.size(1)
            more_uniform = self._uniform_sampling(num_samples=need_more, exclude_set=positive_set.union({(u.item(), v.item()) for u, v in neg_edges_t.t()}))
            extra_t = more_uniform.t()
            neg_edges_t = torch.cat([neg_edges_t, extra_t], dim=1)
            neg_edges_t = self.deduplicate_edges(neg_edges_t)
        if neg_edges_t.size(1) > total_negative:
            neg_edges_t = neg_edges_t[:, :total_negative]
        negative_pairs = neg_edges_t.t()
        node_pairs = torch.cat([positive_pairs, negative_pairs], dim=0)
        labels = torch.cat([torch.ones(len(positive_pairs), dtype=torch.long, device=self.device), torch.zeros(len(negative_pairs), dtype=torch.long, device=self.device)], dim=0)
        perm = torch.randperm(len(node_pairs), generator=torch.Generator().manual_seed(seed))
        node_pairs = node_pairs[perm]
        labels = labels[perm]
        return (node_pairs, labels, negative_pairs, positive_pairs, walks)

    def generate_negative_samples(self, generator, discriminator, node_embeddings, num_samples, positive_set):
        with torch.no_grad():
            cand_num = num_samples * 2
            fake_edges = generator.sample(self.graph_, node_embeddings, cand_num).to(self.device)
            fake_edges = self.filter_edges(fake_edges, positive_set, self.device)
            if fake_edges.size(1) == 0:
                raise RuntimeError('GAN 生成的候选全被过滤掉了，请增大 cand_num 或放宽过滤条件。')
            probs = discriminator(node_embeddings, fake_edges).to(self.device)
            k = min(num_samples, fake_edges.size(1))
            _, top_idx = torch.topk(probs, k=k)
            return fake_edges[:, top_idx]

    def _check_distribution(self, edges, embeddings):
        src_emb = embeddings[edges[0]]
        dst_emb = embeddings[edges[1]]
        center = torch.mean(torch.cat([src_emb, dst_emb]), dim=0)
        anchor_dist = F.pairwise_distance(center, self.gan_generator.anchor.prototype, p=2).item()
        all_embs = torch.cat([src_emb, dst_emb])
        variance = torch.var(all_embs, dim=0).mean().item()
        return {'anchor_distance': anchor_dist, 'variance': variance, 'center_norm': torch.norm(center).item()}

    def _uniform_sampling(self, num_samples, exclude_set):
        all_nodes = list(self.graph.nodes())
        candidates = set()
        attempts = 0
        max_attempts = num_samples * 10
        while len(candidates) < num_samples and attempts < max_attempts:
            u = np.random.choice(all_nodes)
            v = np.random.choice(all_nodes)
            if u == v:
                attempts += 1
                continue
            if self.graph.has_edge(u, v):
                attempts += 1
                continue
            if (u, v) in exclude_set or (v, u) in exclude_set:
                attempts += 1
                continue
            candidates.add((u, v))
            attempts += 1
        if len(candidates) < num_samples:
            raise RuntimeError(f'[UniformSampling] Failed to generate {num_samples} valid negative samples.')
        sampled_pairs = list(candidates)[:num_samples]
        return torch.tensor(sampled_pairs, dtype=torch.long).to(self.device)

    def filter_edges(self, edge_tensor, exclude_set, device):
        u_list = edge_tensor[0].tolist()
        v_list = edge_tensor[1].tolist()
        keep = []
        for u, v in zip(u_list, v_list):
            if (u, v) not in exclude_set and (v, u) not in exclude_set:
                keep.append(True)
            else:
                keep.append(False)
        keep_mask = torch.tensor(keep, dtype=torch.bool, device=device)
        return edge_tensor[:, keep_mask]

    def _fallback_sampling(self, num_samples):
        nodes = list(self.graph.nodes())
        samples = []
        attempts = 0
        while len(samples) < num_samples and attempts < num_samples * 10:
            u, v = np.random.choice(nodes, 2, replace=False)
            if not self.graph.has_edge(u, v):
                samples.append([u, v])
            attempts += 1
        if len(samples) < num_samples:
            raise RuntimeError(f'无法生成足够负样本: {len(samples)}/{num_samples}')
        return torch.tensor(samples, dtype=torch.long).to(self.device)

    def compute_modularity_scores(self):
        import community as community_louvain
        partition = community_louvain.best_partition(self.graph.to_undirected())
        communities = defaultdict(list)
        for node, comm_id in partition.items():
            communities[comm_id].append(node)
        modular_scores = {}
        for node in self.graph.nodes():
            comm_id = partition[node]
            same_comm_nodes = communities[comm_id]
            neighbors = set(self.graph.neighbors(node))
            intra_links = len(neighbors & set(same_comm_nodes))
            modular_scores[node] = intra_links / (len(neighbors) + 1e-06)
        self.modular_scores = modular_scores
        return modular_scores

    def compute_pos_emb(self, num_pos_features=256):
        pos_emb_model = LE(self.graph, num_pos_features)
        x_pos = pos_emb_model._X
        return x_pos

    def compute_pos_emb_N2v(self, num_pos_features=256):
        n2Vmodel = Node2Vec2(self.graph, num_pos_features)
        n2Vmodel.train(window_size=5, epochs=3)
        x_pos = n2Vmodel.embeddings
        return x_pos

    def compute_pos_emb_N2v0(self, num_pos_features=256):
        n2Vmodel = Node2Vec(self.graph, num_pos_features)
        n2Vmodel.train(window_size=5, iter=3)
        x_pos = n2Vmodel.w2v_model.wv.vectors
        return x_pos

    def train_gan(self, node_embeddings, gan_epochs=30):
        generator = GraphGANGenerator(node_embeddings.shape[1], 256, temperature=0.7).to(self.device)
        discriminator = GraphGANDiscriminator(node_embeddings.shape[1], 256).to(self.device)
        optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.001, weight_decay=1e-05)
        optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.001, weight_decay=0.0001)
        gan_criterion = nn.BCELoss()
        edge_index = torch.tensor(list(self.graph_.edges())).t().to(self.device)
        num_edges = edge_index.size(1)
        metrics = {'d_loss': [], 'g_loss': [], 'd_acc': [], 'g_div': []}
        for epoch in range(gan_epochs):
            generator.temperature = max(0.5, 1.0 - epoch / float(gan_epochs))
            optimizer_D.zero_grad(set_to_none=True)
            real_out = discriminator(node_embeddings, edge_index)
            loss_real = gan_criterion(real_out, torch.ones_like(real_out))
            with torch.no_grad():
                candidate_factor = 3 if epoch < gan_epochs // 3 else 2
                fake_edges = generator.sample(self.graph_, node_embeddings, num_edges * candidate_factor)
            fake_out = discriminator(node_embeddings, fake_edges)
            loss_fake = gan_criterion(fake_out, torch.zeros_like(fake_out))
            loss_D = loss_real + loss_fake
            loss_D.backward()
            optimizer_D.step()
            optimizer_G.zero_grad(set_to_none=True)
            improved_edges = generator.sample(self.graph_, node_embeddings, num_edges * 2)
            gen_scores = discriminator(node_embeddings, improved_edges)
            loss_adv = gan_criterion(gen_scores, torch.ones_like(gen_scores))
            unique_edges = torch.unique(improved_edges, dim=1)
            div_loss = 1.0 - unique_edges.size(1) / improved_edges.size(1)
            div_loss_t = torch.as_tensor(div_loss, dtype=torch.float32, device=self.device)
            loss_G = loss_adv + 0.3 * div_loss_t
            loss_G.backward()
            optimizer_G.step()
            metrics['d_loss'].append(float(loss_D.item()))
            metrics['g_loss'].append(float(loss_G.item()))
            d_acc = ((real_out > 0.5).float().mean() + (fake_out < 0.5).float().mean()).item() / 2.0
            metrics['d_acc'].append(d_acc)
            metrics['g_div'].append(float(div_loss_t.item()))
            if (epoch + 1) % 5 == 0 or epoch == gan_epochs - 1:
                print(f'Epoch {epoch + 1}/{gan_epochs}: D_loss={loss_D.item():.4f} (real:{loss_real.item():.4f} fake:{loss_fake.item():.4f}) | G_loss={loss_G.item():.4f} (adv:{loss_adv.item():.4f} div:{div_loss_t.item():.4f}) | D_acc={100.0 * d_acc:.1f}%')
        generator.eval()
        discriminator.eval()
        self.gan_generator = generator
        self.gan_discriminator = discriminator
        return (self.gan_generator, self.gan_discriminator)
    import torch

    def get_batch_subgraph(self, batch_node_pairs):
        batch_nodes = torch.unique(batch_node_pairs.view(-1)).cpu().numpy()
        return self.global_graph.subgraph(batch_nodes)

    def check_gradient_alignment(self, model, loss1, loss2, params):
        original_requires_grad = [p.requires_grad for p in params]
        for p in params:
            p.requires_grad_(True)
        try:
            model.zero_grad()
            loss1.backward(retain_graph=True)
            grad1 = torch.cat([p.grad.view(-1) for p in params if p.grad is not None])
            model.zero_grad()
            loss2.backward(retain_graph=True)
            grad2 = torch.cat([p.grad.view(-1) for p in params if p.grad is not None])
            min_len = min(len(grad1), len(grad2))
            grad1, grad2 = (grad1[:min_len], grad2[:min_len])
            return F.cosine_similarity(grad1.unsqueeze(0), grad2.unsqueeze(0), dim=1).item()
        finally:
            for p, rg in zip(params, original_requires_grad):
                p.requires_grad_(rg)

    def sample_context_nodes(self, anchor_nodes, walks, global_nodes_dict, p=8, q=8, rw_step=3, hops=3):
        pos_samp, neg_samp = ([], [])
        for v in anchor_nodes.tolist():
            local = []
            anchor_walks = [walk for walk in walks if v in walk]
            for walk in anchor_walks[:rw_step]:
                idx = [i for i, node in enumerate(walk) if node == v]
                for i in idx:
                    for h in range(1, hops + 1):
                        if i + h < len(walk):
                            local.append(walk[i + h])
                        if len(local) >= p:
                            break
                    if len(local) >= p:
                        break
                if len(local) >= p:
                    break
            local = local[:p] + [v] * (p - len(local))
            global_nodes = global_nodes_dict.get(v, [])
            if len(global_nodes) < q:
                global_nodes += list(np.random.randint(0, self.graph.number_of_nodes(), q - len(global_nodes)))
            global_nodes = global_nodes[:q]
            pos_samp.append(torch.tensor([v] + local, dtype=torch.long, device=self.device))
            neg_samp.append(torch.tensor(global_nodes, dtype=torch.long, device=self.device))
        pos_samp = torch.stack(pos_samp)
        neg_samp = torch.stack(neg_samp)
        return (pos_samp, neg_samp)

    def _build_cooccurrence_graph(self, walks, window_size=3):
        self.cooccurrence_graph = defaultdict(lambda: defaultdict(int))
        for walk in walks:
            for i in range(len(walk)):
                for j in range(i + 1, min(i + window_size + 1, len(walk))):
                    u, v = (walk[i], walk[j])
                    if u != v:
                        self.cooccurrence_graph[u][v] += 1
                        self.cooccurrence_graph[v][u] += 1

    def _fallback_samplingcoo(self, v, walks, num_samples, rw_step=3, hops=3):
        local = []
        anchor_walks = [walk for walk in walks if v in walk]
        for walk in anchor_walks[:rw_step]:
            idx = [i for i, node in enumerate(walk) if node == v]
            for i in idx:
                for h in range(1, hops + 1):
                    if i + h < len(walk):
                        local.append(walk[i + h])
                    if len(local) >= num_samples:
                        break
                if len(local) >= num_samples:
                    break
            if len(local) >= num_samples:
                break
        return local[:num_samples] + [v] * (num_samples - len(local))

    def train_step(self, batch_size=1000, epochs=5, walk_number=50, walk_length=10, p=1.0, q=1.0, w_sup=1.0, w_edge=0.2, w_rel=0.2, delta=0.05, max_anchors=100, rw_step=3, hops=3, ns_rate=1):

        def _init_weights(module):
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='leaky_relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        feat = self.feat
        self.neighbors_dict_all = self.neighbors_dict_all_ID
        self.x_pos = self.compute_pos_emb(num_pos_features=self.num_pos_features)
        x_pos = torch.from_numpy(self.x_pos).float().to(self.device)
        x = torch.from_numpy(self.feat).float().to(self.device) if self.num_features else None
        self.x_feat = torch.from_numpy(self.feat).float().to(self.device) if self.feat is not None else None
        self.modular_scores = self.compute_modularity_scores()
        node_embeddings = torch.from_numpy(self.x_pos).float().to(self.device)
        self.gan_generator, self.gan_discriminator = self.train_gan(node_embeddings, 30)
        self.graph = nx.relabel_nodes(self.graph, self.node2idx)
        node_pairs, labels, negative_pairs, positive_pairs, walks = self.prepare_data(walk_number, walk_length, p, q)
        node_pairs = node_pairs.to(self.device)
        labels = labels.to(self.device)
        self.global_graph = self._build_global_graph(node_pairs)
        self.adjacency_dict = dict(self.global_graph.adjacency())
        dne_phi = GraphMLP1(self.num_pos_features, self.num_features, self.hidden_dim).to(self.device)
        dne_psi = GraphMLP1(self.num_pos_features, self.num_features, self.hidden_dim).to(self.device)
        self.gate_network = AdaptiveGate(self.num_pos_features * 2, self.hidden_dim).to(self.device)
        self.gate_optimizer = torch.optim.Adam(self.gate_network.parameters(), lr=0.001)
        self.w_scale = nn.Parameter(torch.zeros(self.num_pos_features))
        self.beta_pre = nn.Parameter(torch.zeros(self.num_pos_features))
        self.w_scale2 = nn.Parameter(torch.zeros(self.num_pos_features))
        self.beta_pre2 = nn.Parameter(torch.zeros(self.num_pos_features))

        def _init_policy(module):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.orthogonal_(param, gain=0.01)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
        self.node_policy = PolicyNetwork(state_dim=2, action_dim=2).to(self.device)
        _init_policy(self.node_policy)
        self.struct_policy = PolicyNetwork(state_dim=4, action_dim=2).to(self.device)
        _init_policy(self.struct_policy)
        self.gcn_transform_emb = nn.Parameter(self.retrain_x_pos1.clone())
        self.adapter = nn.Sequential(nn.Linear(self.num_pos_features, self.num_pos_features), nn.ReLU(), nn.Linear(self.num_pos_features, self.num_pos_features))
        params = []
        params1 = []
        params2 = []
        params_policy = []
        params_policy_node = []
        params_policy_topo = []
        params += list(dne_phi.parameters())
        params += list(dne_psi.parameters())
        optimizer = torch.optim.Adam(params, lr=0.001)
        self.residual_optimizer = torch.optim.Adam([self.w_scale, self.beta_pre, self.w_scale2, self.beta_pre2], lr=0.001)
        state_dim = 4
        action_dim = 2
        self.policy_edge = PolicyNetwork(4, action_dim).to(self.device)
        self.policy_rel = PolicyNetwork(3, action_dim).to(self.device)
        optimizer_policy_edge = torch.optim.Adam(self.policy_edge.parameters(), lr=0.001)
        optimizer_policy_rel = torch.optim.Adam(self.policy_rel.parameters(), lr=0.001)
        criterion = ContrastiveLoss().to(self.device)
        n_batch = (len(node_pairs) + batch_size - 1) // batch_size
        epoch_iter = tqdm(range(epochs), desc='Training Epochs')
        margin_loss = MarginRankingLoss(margin=delta).to(self.device)
        kl_div = KLDivLoss(reduction='batchmean').to(self.device)
        reward_mean, reward_var = (0.0, 1.0)
        alpha = 0.01
        baseline_edge = baseline_rel = 0.0
        num_nodes = self.graph.number_of_nodes()
        S_uv, E_uv = compute_co_occurrence(walks, num_nodes, hops=2, rank=256)
        S_uv_norm = torch.sigmoid(S_uv)
        for epoch in epoch_iter:
            if epoch > 0:
                self.gate_network.train()
            dne_phi.train()
            dne_psi.train()
            total_loss = 0.0
            total_loss_phi_ = 0.0
            total_loss_psi_ = 0.0
            total_policy_loss = 0
            hard_ratio = min(0.3, 0.1 + 0.05 * epoch)
            total_node_phi = 0.0
            total_node_psi = 0.0
            total_struct_feat_loss = 0
            total_struct_phi = 0.0
            total_struct_psi = 0.0
            total_align_phi = 0.0
            total_align_psi = 0.0
            total_gate_loss = 0
            total_align_context_phi = 0.0
            total_align_context_psi = 0.0
            total_policy = 0.0
            edge_log_probs = []
            rel_log_probs = []
            rewards = []
            self.x_pos_n2v = self.compute_pos_emb_N2v0(num_pos_features=self.num_pos_features)
            x_pos_n2v = torch.from_numpy(self.x_pos_n2v).float().to(self.device)
            print('LE+N2v')
            for i in range(n_batch - 1):
                start = i * batch_size
                end = min((i + 1) * batch_size, len(node_pairs))
                batch_node_pairs = node_pairs[start:end].to(self.device)
                batch_labels = labels[start:end].to(self.device)
                edge_index = torch.tensor(list(self.graph_.edges())).to(self.device)
                edge_index = edge_index.t().contiguous()
                global_nodes_dict = defaultdict(list)
                for u, v_neg in negative_pairs.cpu().numpy():
                    global_nodes_dict[int(u)].append(int(v_neg))
                if self.num_features is not None:
                    self.selected_node_pairs = batch_node_pairs.to(self.device)
                    self.selected_labels = batch_labels.to(self.device)
                    h_A = dne_phi.dual_encoder(self.retrain_x_pos * x_pos, x) if self.num_features else dne_phi.dual_encoder(self.retrain_x_pos * x_pos)
                    h_B = dne_psi.dual_encoder(self.retrain_x_pos * x_pos, x) if self.num_features else dne_psi.dual_encoder(self.retrain_x_pos * x_pos)
                    logit_A = dne_phi(x_pos[self.selected_node_pairs[:, 0]], x_pos[self.selected_node_pairs[:, 1]], self.x_feat[self.selected_node_pairs[:, 0]], self.x_feat[self.selected_node_pairs[:, 1]]).squeeze()
                    logit_B = dne_psi(x_pos[self.selected_node_pairs[:, 0]], x_pos[self.selected_node_pairs[:, 1]], self.x_feat[self.selected_node_pairs[:, 0]], self.x_feat[self.selected_node_pairs[:, 1]]).squeeze()
                    gate_input = torch.cat([h_A, h_B], dim=1)
                    gate_input = torch.cat([gate_input, self.x_feat], dim=1)
                else:
                    self.x1 = None
                    self.selected_node_pairs = batch_node_pairs.to(self.device)
                    self.selected_labels = batch_labels.to(self.device)
                    x_mod1 = (1 + self.w_scale.to(device)) * x_pos + self.beta_pre.to(device) * self.retrain_x_pos1
                    x_mod2 = (1 + self.w_scale2.to(device)) * x_pos + self.beta_pre2.to(device) * self.retrain_x_pos2
                    h_A = dne_phi.dual_encoder(x_mod1, x) if self.num_features else dne_phi.dual_encoder(x_mod1)
                    h_B = dne_psi.dual_encoder(x_mod2, x) if self.num_features else dne_psi.dual_encoder(x_mod2)
                    self.fused_emb, _ = self.gate_network(h_A, h_B)
                    ffff1 = x_mod1
                    ffff2 = x_mod2
                    logit_A = dne_phi(ffff1[batch_node_pairs[:, 0]], ffff1[batch_node_pairs[:, 1]]).squeeze()
                    logit_B = dne_psi(ffff2[batch_node_pairs[:, 0]], ffff2[batch_node_pairs[:, 1]]).squeeze()
                sup_A, _A = criterion(batch_labels, logit_A)
                sup_B, _B = criterion(batch_labels, logit_B)
                pos_pairs = positive_pairs[:batch_size]
                u_emb = self.fused_emb[pos_pairs[:, 0]]
                v_emb = self.fused_emb[pos_pairs[:, 1]]
                sim_scores = torch.sigmoid(torch.sum(u_emb * v_emb, dim=1))
                gate_loss = -torch.log(sim_scores + 1e-08).mean()
                S_ij = S_uv[batch_node_pairs[:, 0], batch_node_pairs[:, 1]]
                S_ij_norm = (S_ij - S_uv.min()) / (S_uv.max() - S_uv.min())
                u_emb = S_uv[batch_node_pairs[:, 0]]
                v_emb = S_uv[batch_node_pairs[:, 1]]
                u_emb_norm = F.normalize(u_emb)
                v_emb_norm = F.normalize(v_emb)
                E_sim = F.cosine_similarity(u_emb, v_emb, dim=-1)
                L_align_A_ = (logit_A - torch.sigmoid(S_ij_norm)) ** 2
                L_align_B_ = (logit_B - torch.sigmoid(S_ij_norm)) ** 2
                unique_nodes = torch.unique(batch_node_pairs.flatten()).long().to(self.device)
                anchor_nodes = unique_nodes[torch.randperm(len(unique_nodes))[:max_anchors]]
                pos_samp, neg_samp = self.sample_context_nodes(anchor_nodes, walks, global_nodes_dict, p=9, q=int(9 * ns_rate), rw_step=rw_step, hops=hops)
                samples = torch.cat((pos_samp, neg_samp), dim=1)
                anchor_embed_A = h_A[samples[:, 0]]
                context_nodes = samples[:, 1:]
                flat_context = context_nodes.reshape(-1)
                context_embed_A = h_A[flat_context].view(*context_nodes.shape, -1)
                anchor_embed_B = h_B[samples[:, 0]]
                context_embed_B = h_B[flat_context].view(*context_nodes.shape, -1)
                anchor_expanded_A = anchor_embed_A.unsqueeze(1).expand(-1, context_nodes.size(1), -1)
                anchor_expanded_B = anchor_embed_B.unsqueeze(1).expand(-1, context_nodes.size(1), -1)
                h_r_A = torch.stack((anchor_expanded_A.reshape(-1, h_A.size(1)), context_embed_A.reshape(-1, h_A.size(1))), dim=1)
                h_r_B = torch.stack((anchor_expanded_B.reshape(-1, h_B.size(1)), context_embed_B.reshape(-1, h_B.size(1))), dim=1)
                s_r_A = dne_phi.similarity2(h_r_A).view(context_nodes.shape)
                s_r_B = dne_psi.similarity2(h_r_B).view(context_nodes.shape)
                anchor_idx = samples[:, 0].unsqueeze(1).repeat(1, context_nodes.size(1)).flatten()
                context_idx = context_nodes.flatten()
                E_sim_rank = S_uv_norm[anchor_idx, context_idx].view(context_nodes.shape)
                tau_t = 0.07
                tau_s = 0.7
                P_target = F.softmax(E_sim_rank / tau_t, dim=-1)
                P_A = F.softmax(s_r_A / tau_s, dim=-1)
                P_B = F.softmax(s_r_B / tau_s, dim=-1)
                L_align_context_A = F.kl_div(P_A, P_target.detach(), reduction='batchmean')
                L_align_context_B = F.kl_div(P_B, P_target.detach(), reduction='batchmean')
                S_ij = S_uv[batch_node_pairs[:, 0], batch_node_pairs[:, 1]]
                L_align_A = F.mse_loss(logit_A, torch.sigmoid(S_ij))
                L_align_B = F.mse_loss(logit_B, torch.sigmoid(S_ij))
                with torch.no_grad():
                    kl_AB_vec = F.kl_div(P_A.log(), P_B, reduction='none').mean(dim=-1)
                    kl_BA_vec = F.kl_div(P_B.log(), P_A, reduction='none').mean(dim=-1)

                def compute_cooccurrence_loss(model_logits, E_sim_rank):
                    model_probs = torch.sigmoid(model_logits)
                    target_probs = torch.sigmoid(E_sim_rank)
                    return F.kl_div(torch.log(model_probs + 1e-08), target_probs, reduction='none').sum(dim=-1)

                def compute_ranking_loss(model_scores, E_scores, p, q, margin=1.0):
                    pos_model = model_scores[:, :p]
                    neg_model = model_scores[:, p:p + q]
                    pos_E = E_scores[:, :p]
                    neg_E = E_scores[:, p:p + q]
                    model_diff = pos_model.unsqueeze(2) - neg_model.unsqueeze(1)
                    model_loss = torch.clamp(margin - model_diff, min=0).mean(dim=(1, 2))
                    E_diff = pos_E.unsqueeze(2) - neg_E.unsqueeze(1)
                    E_loss = torch.clamp(margin - E_diff, min=0).mean(dim=(1, 2))
                    return F.mse_loss(model_loss, E_loss.detach(), reduction='none')

                def llp_ranking_loss(student_scores, teacher_scores, delta=0.05):
                    c = student_scores.shape[1]
                    i, j = torch.combinations(torch.arange(c), 2).unbind(1)
                    teacher_diff = teacher_scores[:, i] - teacher_scores[:, j]
                    r = torch.zeros_like(teacher_diff)
                    r[teacher_diff > delta] = 1
                    r[teacher_diff < -delta] = -1
                    student_diff = student_scores[:, i] - student_scores[:, j]
                    loss = torch.max(torch.zeros_like(student_diff), -r * student_diff + delta)
                    return loss.mean(dim=1)
                p = 9
                q = int(9 * ns_rate)
                loss_E_A = llp_ranking_loss(s_r_A, E_sim_rank, 0.1)
                loss_E_B = llp_ranking_loss(s_r_B, E_sim_rank, 0.1)
                state_rel = torch.stack([loss_E_A.detach(), loss_E_B.detach(), torch.abs(loss_E_A - loss_E_B).detach()], dim=-1)

                def listmle_loss(scores, target_rank):
                    s_sorted = scores[target_rank]
                    log_cumsums = torch.logcumsumexp(s_sorted.flip(0), dim=0).flip(0)
                    log_pl = s_sorted - log_cumsums
                    return -log_pl.mean()
                rel_probs = self.policy_rel(state_rel)
                rel_dist = torch.distributions.Categorical(rel_probs)
                rel_actions = rel_dist.sample()
                rel_log_probs = [rel_dist.log_prob(rel_actions)]
                distill_loss_A = torch.zeros_like(loss_E_A)
                distill_loss_B = torch.zeros_like(loss_E_B)
                mask_A_to_B = rel_actions == 0
                mask_B_to_A = rel_actions == 1
                temperature = 0.7
                if mask_A_to_B.any():
                    prob_A = F.softmax(s_r_A[mask_A_to_B] / temperature, dim=-1)
                    prob_B = F.softmax(s_r_B[mask_A_to_B] / temperature, dim=-1)
                    distill_loss_B[mask_A_to_B] = F.kl_div(prob_B.log(), prob_A.detach(), reduction='none').sum(-1)
                if mask_B_to_A.any():
                    prob_A = F.softmax(s_r_A[mask_B_to_A] / temperature, dim=-1)
                    prob_B = F.softmax(s_r_B[mask_B_to_A] / temperature, dim=-1)
                    distill_loss_A[mask_B_to_A] = F.kl_div(prob_A.log(), prob_B.detach(), reduction='none').sum(-1)
                distill_loss_A = distill_loss_A.mean() if mask_B_to_A.any() else torch.tensor(0.0, device=logit_A.device)
                distill_loss_B = distill_loss_B.mean() if mask_A_to_B.any() else torch.tensor(0.0, device=logit_A.device)
                L_align_A = torch.mean(loss_E_A)
                L_align_B = torch.mean(loss_E_B)
                w_coo = 0
                w_align = 0.1
                loss_A = 1 * sup_A + w_align * L_align_A + 0.1 * distill_loss_A + 0.1 * L_align_context_A
                loss_B = 1 * sup_B + w_align * L_align_B + 0.1 * distill_loss_B + 0.1 * L_align_context_B
                loss = loss_A + loss_B + gate_loss
                reward = -(loss_A + loss_B).item()
                rewards.append(reward)
                optimizer.zero_grad()
                self.gate_optimizer.zero_grad()
                self.residual_optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.gate_optimizer.step()
                total_loss += loss.item()
                self.residual_optimizer.step()
                reward_mean = (1 - alpha) * reward_mean + alpha * reward
                reward_var = (1 - alpha) * reward_var + alpha * (reward - reward_mean) ** 2
                reward_std = math.sqrt(reward_var) + 1e-06
                normalized_reward = (reward - reward_mean) / reward_std
                adv_edge = normalized_reward - baseline_edge
                adv_rel = normalized_reward - baseline_rel
                R = (reward - reward_mean) / (reward_std + 1e-06)
                adv_edge = R - baseline_edge
                adv_rel = R - baseline_rel
                rel_policy_loss = -torch.cat(rel_log_probs).mean() * torch.tensor(adv_rel, device=self.device)
                policy_loss = rel_policy_loss
                optimizer_policy_rel.zero_grad()
                policy_loss.backward()
                optimizer_policy_rel.step()
                edge_log_probs, rel_log_probs, rewards = ([], [], [])
                self.prev_batch_rewards = rewards.copy()
                total_struct_feat_loss += 0
                total_struct_phi += distill_loss_A.mean().item()
                total_struct_psi += distill_loss_B.mean().item()
                total_loss_phi_ += sup_A.item()
                total_loss_psi_ += sup_B.item()
                total_align_phi += L_align_A.item()
                total_align_psi += L_align_B.item()
                total_align_context_phi += L_align_context_A.item()
                total_align_context_psi += L_align_context_B.item()
                total_loss += loss.item()
                total_gate_loss += gate_loss.item()
                total_policy_loss += policy_loss.item()
            avg_loss_phi_ = total_loss_phi_ / n_batch
            avg_loss_psi_ = total_loss_psi_ / n_batch
            avg_node_phi = total_node_phi / n_batch
            avg_node_psi = total_node_psi / n_batch
            avg_struct_feat_loss = total_struct_feat_loss / n_batch
            avg_align_phi = total_align_phi / n_batch
            avg_align_psi = total_align_psi / n_batch
            avg_align_context_phi = total_align_context_phi / n_batch
            avg_align_context_psi = total_align_context_psi / n_batch
            avg_struct_phi = total_struct_phi / n_batch
            avg_struct_psi = total_struct_psi / n_batch
            avg_gate_loss = total_gate_loss / n_batch
            self.avg_loss = total_loss / n_batch
            self.avg_policy_loss = total_policy_loss / n_batch
            self.loss_history.append(self.avg_loss)
            log_msg = f'\nEpoch {epoch + 1}/{epochs}:\n  Contrastive Loss => Phi: {avg_loss_phi_:.4f} | Psi: {avg_loss_psi_:.4f}\n  KD_edge Distill Loss => Phi: {avg_node_phi:.4f} | Psi: {avg_node_psi:.4f}\n  LLP Distill Loss => Phi: {avg_struct_phi:.4f} | Psi: {avg_struct_psi:.4f}\n  L_align Loss => Phi: {avg_align_phi:.4f} | Psi: {avg_align_psi:.4f}\n  L_align_context Loss => Phi: {avg_align_context_phi:.4f} | Psi: {avg_align_context_psi:.4f}\n  Feat_adjusted_rewards => {avg_struct_feat_loss:.4f}\n  Policy Loss: {self.avg_policy_loss:.4f}\n  gate Loss: {avg_gate_loss:.4f}\n  Total Loss: {self.avg_loss:.4f}\n----------------------------------------'
            print(log_msg)
            epoch_iter.write(log_msg)
        self.dne_phi = dne_phi
        self.dne_psi = dne_psi

    def get_embeddings(self):
        self._embeddings = {}
        self._embeddings1 = {}
        self._embeddings2 = {}
        self._embeddings_fused = {}
        self.dne_phi.eval()
        self.dne_psi.eval()
        self.gate_network.eval()
        with torch.no_grad():
            x_pos = torch.from_numpy(self.x_pos).float().to(self.device)
            if self.feat is not None:
                x1 = torch.from_numpy(self.feat).float().to(self.device)
            else:
                x1 = None
            self.w_scale = nn.Parameter(self.w_scale.detach(), requires_grad=False)
            self.beta_pre = nn.Parameter(self.beta_pre.detach(), requires_grad=False)
            self.w_scale2 = nn.Parameter(self.w_scale2.detach(), requires_grad=False)
            self.beta_pre2 = nn.Parameter(self.beta_pre2.detach(), requires_grad=False)
            x_mod1 = (1 + self.w_scale.to(device)) * x_pos + self.beta_pre.to(device) * self.retrain_x_pos1
            x_mod2 = (1 + self.w_scale2.to(device)) * x_pos + self.beta_pre2.to(device) * self.retrain_x_pos2
            emb_phi = self.dne_phi.dual_encoder(x_mod1, x1)
            emb_psi = self.dne_psi.dual_encoder(x_mod2, x1)
            emb_avg = 0.5 * emb_phi + 0.5 * emb_psi
            if not hasattr(self, 'gate_network'):
                input_dim = emb_phi.size(1) * 2
                if self.feat is not None:
                    input_dim += self.feat.shape[1]
                self.gate_network = AdaptiveGate(input_dim * 2).to(self.device)
            raw_features = None
            if self.feat is not None:
                raw_features = torch.from_numpy(self.feat).float().to(self.device)
            emb_fused, gate_weights = self.gate_network(emb_phi, emb_psi)
            emb_phi = emb_phi.cpu().numpy()
            emb_psi = emb_psi.cpu().numpy()
            emb_avg = emb_avg.cpu().numpy()
            emb_fused = emb_fused.cpu().numpy()
            gate_weights = gate_weights.cpu().numpy()
            idx2node = self.idx2node
            for i, embedding in enumerate(emb_avg):
                self._embeddings[idx2node[i]] = embedding
            for i, embedding in enumerate(emb_phi):
                self._embeddings1[idx2node[i]] = embedding
            for i, embedding in enumerate(emb_psi):
                self._embeddings2[idx2node[i]] = embedding
            for i, embedding in enumerate(emb_fused):
                self._embeddings_fused[idx2node[i]] = embedding
            self.gate_weights = gate_weights
            return (self._embeddings_fused, self._embeddings1, self._embeddings2)
