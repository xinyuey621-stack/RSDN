"""The five requested topology scores, computed on encoder training edges."""
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.linalg import splu

METHODS = ('JC', 'CN', 'PA', 'RA', 'Katz')


def topology_scores(graph, edges, method, katz_beta=None):
    if method not in METHODS:
        raise ValueError(method)
    if method != 'Katz':
        neighbors = {u: set(graph.neighbors(u)) for u in graph}
        degrees = dict(graph.degree())
        result = []
        for u, v in edges:
            common = neighbors[u] & neighbors[v]
            if method == 'JC':
                union = neighbors[u] | neighbors[v]
                score = len(common) / len(union) if union else 0.0
            elif method == 'CN':
                score = len(common)
            elif method == 'PA':
                score = degrees[u] * degrees[v]
            else:
                score = sum(1.0 / degrees[w] for w in common)
            result.append(score)
        return np.asarray(result, dtype=float), {}

    nodes = list(graph)
    index = {u: i for i, u in enumerate(nodes)}
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=nodes, dtype=float, format='csc')
    bound = float(np.asarray(abs(adjacency).sum(axis=1)).max())
    beta = (0.5 / max(1.0, bound)) if katz_beta is None else katz_beta
    if not np.isfinite(beta) or not 0 < beta * max(1.0, bound) < 1:
        raise ValueError('Use 0 < katz_beta * max(1, adjacency row-sum bound) < 1.')
    # Selected columns of (I - beta*A)^(-1) - I; never form the dense inverse.
    factor = splu(sp.eye(len(nodes), format='csc') - beta * adjacency)
    grouped = {}
    for k, (u, v) in enumerate(edges):
        grouped.setdefault(index[u], []).append((k, index[v]))
    scores = np.empty(len(edges), dtype=float)
    sources = list(grouped)
    for start in range(0, len(sources), 32):
        block = sources[start:start + 32]
        basis = np.zeros((len(nodes), len(block)))
        basis[block, np.arange(len(block))] = 1.0
        solution = factor.solve(basis)
        for column, source in enumerate(block):
            for position, target in grouped[source]:
                scores[position] = solution[target, column] - float(source == target)
    return scores, {'katz_beta': beta, 'spectral_radius_upper_bound': bound}

