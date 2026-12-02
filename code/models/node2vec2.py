import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from torch.optim import Adam
from models.node2vec import RandomWalker

class Node2Vec2:

    def __init__(self, graph, embed_size=128, lambda_=0.5, gamma=0.5, seed=42):
        self.graph = graph
        self.embed_size = embed_size
        self.lambda_ = lambda_
        self.gamma = gamma
        self._embeddings = None
        self.w2v_model = None
        self.sim_matrix, self.node_to_idx = self._compute_second_order_similarity()
        self.idx_to_node = {v: k for k, v in self.node_to_idx.items()}

    def _compute_second_order_similarity(self):
        nodes = list(self.graph.nodes())
        n = len(nodes)
        sim_matrix = np.zeros((n, n))
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        for u in nodes:
            neighbors_u = set(self.graph.neighbors(u))
            for v in nodes:
                if u == v:
                    continue
                neighbors_v = set(self.graph.neighbors(v))
                intersection = len(neighbors_u & neighbors_v)
                union = len(neighbors_u | neighbors_v) if len(neighbors_u | neighbors_v) > 0 else 1
                sim_matrix[node_to_idx[u]][node_to_idx[v]] = intersection / union
        return (sim_matrix, node_to_idx)

    class EnhancedRandomWalker(RandomWalker):

        def __init__(self, graph, p=1.0, q=1.0, sim_matrix=None, node_to_idx=None, lambda_=0.5):
            super().__init__(graph, p, q)
            self.sim_matrix = sim_matrix
            self.node_to_idx = node_to_idx
            self.lambda_ = lambda_

        def get_transition_prob(self, node, prev_node):
            neighbors = list(self.graph.neighbors(node))
            if not neighbors:
                return []
            probs = []
            for neighbor in neighbors:
                if prev_node is None:
                    alpha = 1.0
                elif prev_node == neighbor:
                    alpha = 1.0 / self.p
                elif self.graph.has_edge(prev_node, neighbor):
                    alpha = 1.0
                else:
                    alpha = 1.0 / self.q
                edge_weight = self.graph[node][neighbor].get('weight', 1.0)
                second_order_sim = self.sim_matrix[self.node_to_idx[node]][self.node_to_idx[neighbor]]
                combined = alpha * (edge_weight + self.lambda_ * second_order_sim)
                probs.append(combined)
            norm = sum(probs)
            return [p / norm for p in probs]

    def _simulate_walks(self, num_walks, walk_length, p, q):
        walker = self.EnhancedRandomWalker(self.graph, p=p, q=q, sim_matrix=self.sim_matrix, node_to_idx=self.node_to_idx, lambda_=self.lambda_)
        walker.preprocess_transition_probs()
        return walker.simulate_walks(num_walks=num_walks, walk_length=walk_length)

    class CombinedLoss(nn.Module):

        def __init__(self, gamma):
            super().__init__()
            self.gamma = gamma

        def forward(self, sg_loss, line_loss):
            return sg_loss + self.gamma * line_loss

    def _preprocess_nxgraph(self, graph):
        node2idx = {node: i for i, node in enumerate(graph.nodes())}
        idx2node = {i: node for node, i in node2idx.items()}
        return (idx2node, node2idx)

    def train(self, num_walks=100, walk_length=10, p=1.0, q=1.0, window_size=5, workers=3, epochs=5, lr=0.001):
        self.idx2node, self.node2idx = self._preprocess_nxgraph(self.graph)
        walks = self._simulate_walks(num_walks, walk_length, p, q)
        self.graph_ = nx.relabel_nodes(self.graph, self.node2idx)
        if len(walks) == 0:
            raise ValueError('No walks generated. Check graph connectivity.')
        model = Word2Vec(sentences=walks, vector_size=self.embed_size, window=window_size, sg=1, hs=0, workers=workers, epochs=epochs, min_count=1)
        missing_nodes = [n for n in self.graph_.nodes() if n not in model.wv.key_to_index]
        if missing_nodes:
            raise ValueError(f'Nodes {missing_nodes} missing in embedding. Try increasing num_walks/walk_length.')
        node_ids = [model.wv.key_to_index[n] for n in self.graph_.nodes()]
        embeddings = torch.tensor(model.wv.vectors[node_ids], requires_grad=True)
        optimizer = Adam([embeddings], lr=lr)
        loss_fn = self.CombinedLoss(self.gamma)
        for epoch in range(epochs):
            optimizer.zero_grad()
            sg_loss = torch.tensor(model.get_latest_training_loss(), requires_grad=True)
            line_loss = 0.0
            for u, v in self.graph_.edges():
                u_idx = self.node_to_idx[u]
                v_idx = self.node_to_idx[v]
                pos_score = torch.log(torch.sigmoid(torch.dot(embeddings[u_idx], embeddings[v_idx])))
                non_neighbors = list(set(self.graph_.nodes()) - set(self.graph_.neighbors(u)))
                neg_node = np.random.choice(non_neighbors)
                neg_idx = self.node_to_idx[neg_node]
                neg_score = torch.log(torch.sigmoid(-torch.dot(embeddings[u_idx], embeddings[neg_idx])))
                line_loss += -(pos_score + neg_score)
            line_loss /= len(self.graph_.edges())
            total_loss = loss_fn(sg_loss, line_loss)
            total_loss.backward()
            optimizer.step()
        self._embeddings = {n: embeddings[i].detach().numpy() for i, n in enumerate(self.graph_.nodes())}
        self.embeddings = embeddings

    def get_embeddings(self):
        return self._embeddings

    def get_reconstructed_adj(self):
        emb_matrix = np.array(list(self._embeddings.values()))
        return torch.sigmoid(torch.mm(torch.tensor(emb_matrix), torch.tensor(emb_matrix).T)).detach().numpy()
