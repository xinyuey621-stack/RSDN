"""Train-only OGB graphs and bounded CSR sampling (no dense global adjacency)."""
from dataclasses import dataclass
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import os

import numpy as np
import scipy.sparse as sp

from .locks import file_lock


@dataclass
class GraphData:
    name: str
    num_nodes: int
    directed: bool
    adj: sp.csr_matrix
    train_adj: sp.csr_matrix
    train_edges: np.ndarray
    splits: dict
    node_features: object
    fingerprint: str
    audit: dict


def _hash_array(array, digest=None, chunk=262144):
    digest = hashlib.sha256() if digest is None else digest
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    bytes_per_row = int(np.prod(array.shape[1:], dtype=np.int64)) * array.dtype.itemsize
    chunk = min(chunk, max(1, 32 * 1024 ** 2 // max(1, bytes_per_row)))
    for start in range(0, len(array), chunk):
        digest.update(np.ascontiguousarray(array[start:start + chunk]).tobytes())
    return digest


def _source_signature(root):
    """Invalidate our cache when any official split/processed artifact changes."""
    result = []
    if root.exists():
        for path in sorted(root.rglob('*')):
            if path.is_file() and ('split' in path.parts or 'processed' in path.parts
                                   or path.name.startswith('RELEASE')):
                stat = path.stat()
                result.append([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns])
    return result


def _save_array(path, value, chunk=262144):
    value = np.asarray(value)
    bytes_per_row = int(np.prod(value.shape[1:], dtype=np.int64)) * value.dtype.itemsize
    chunk = min(chunk, max(1, 32 * 1024 ** 2 // max(1, bytes_per_row)))
    out = np.lib.format.open_memmap(path, mode='w+', dtype=value.dtype, shape=value.shape)
    for start in range(0, len(value), chunk):
        out[start:start + chunk] = value[start:start + chunk]
    out.flush()


def _save_csr(path, matrix):
    path.mkdir(parents=True, exist_ok=True)
    for field in ('indptr', 'indices', 'data'):
        _save_array(path / (field + '.npy'), getattr(matrix, field))


def _load_csr(path, n):
    arrays = [np.load(path / (field + '.npy'), mmap_mode='r')
              for field in ('data', 'indices', 'indptr')]
    return sp.csr_matrix(tuple(arrays), shape=(n, n), copy=False)


def _from_cache(directory, metadata, cache_hit=True):
    n = metadata['num_nodes']
    splits = {split: {key: np.load(directory / filename, mmap_mode='r')
                      for key, filename in files.items()}
              for split, files in metadata['split_files'].items()}
    features = (np.load(directory / 'node_features.npy', mmap_mode='r')
                if metadata['has_features'] else None)
    train = _load_csr(directory / 'train_adj', n)
    adj = _load_csr(directory / 'adj', n) if metadata['directed'] else train
    audit = deepcopy(metadata['audit'])
    audit['cache_hit'] = bool(cache_hit)
    return GraphData(metadata['name'], n, metadata['directed'], adj, train,
                     np.load(directory / 'train_edges.npy', mmap_mode='r'), splits,
                     features, metadata['fingerprint'], audit)


def load_graph(dataset, data_root, cache_dir, download=False):
    """Load official splits; structural graph uses training edges exclusively.

    ``download=True`` is the only path permitting a new network download. OGB's
    interactive version prompt is suppressed without deleting existing data.
    Split arrays/CSR arrays are subsequently memory mapped from our own cache.
    """
    allowed = {'ogbl-ddi', 'ogbl-collab', 'ogbl-ppa', 'ogbl-citation2'}
    if dataset not in allowed:
        raise ValueError('Unsupported OGB dataset: ' + dataset)
    data_root, cache_dir = Path(data_root), Path(cache_dir)
    official_root = data_root / dataset.replace('-', '_')
    destination = cache_dir / dataset
    destination.mkdir(parents=True, exist_ok=True)
    pointer = destination / 'manifest.json'
    signature = _source_signature(official_root)
    if pointer.exists():
        metadata = json.loads(pointer.read_text())
        if metadata.get('schema') == 1 and signature and signature == metadata['source_signature']:
            return _from_cache(destination / metadata['fingerprint'], metadata)

    # Coordinate even if different seed jobs chose different derived-cache roots:
    # OGB download/extraction/processed-data writes share the official data root.
    official_lock = data_root / '.scalable_rsdn_locks' / (dataset + '.lock')
    with file_lock(official_lock, 'official OGB loading/download: ' + dataset):
        with file_lock(destination / 'build.lock', 'derived graph cache: ' + dataset):
            # A previous builder may have finished between our fast-path check
            # and lock acquisition. Recheck before touching its completed files.
            signature = _source_signature(official_root)
            if pointer.exists():
                metadata = json.loads(pointer.read_text())
                if metadata.get('schema') == 1 and signature and signature == metadata['source_signature']:
                    return _from_cache(destination / metadata['fingerprint'], metadata)
            return _build_graph_cache(dataset, data_root, destination, download)


def _build_graph_cache(dataset, data_root, destination, download):
    """Caller holds both official-data and derived-cache exclusive locks."""
    official_root = data_root / dataset.replace('-', '_')
    pointer = destination / 'manifest.json'

    from ogb.linkproppred import dataset as ogb_dataset
    previous_decide = ogb_dataset.decide_download
    sentinel = object()
    previous_input = getattr(ogb_dataset, 'input', sentinel)

    def decide(_url):
        if not download:
            raise FileNotFoundError('OGB data missing; pass --download explicitly: ' + dataset)
        return True

    # OGB imports decide_download into this module. Do not patch builtins/input.
    ogb_dataset.decide_download = decide
    ogb_dataset.input = lambda _prompt: 'n'
    try:
        official = ogb_dataset.LinkPropPredDataset(name=dataset, root=str(data_root))
        raw = official[0]
        raw_splits = official.get_edge_split()
    finally:
        ogb_dataset.decide_download = previous_decide
        if previous_input is sentinel:
            del ogb_dataset.input
        else:
            ogb_dataset.input = previous_input

    splits = {part: {key: np.asarray(value) for key, value in fields.items()}
              for part, fields in raw_splits.items()}
    directed = dataset == 'ogbl-citation2'
    train = splits['train']
    edges = (np.column_stack((train['source_node'], train['target_node']))
             if directed else np.asarray(train['edge']))
    n = int(raw['num_nodes'])
    digest = hashlib.sha256((dataset + ':' + str(n) + ':' + str(directed)).encode())
    _hash_array(edges, digest)
    # All official split arrays affect dataset identity, including eval negatives.
    for part in sorted(splits):
        for key in sorted(splits[part]):
            digest.update((part + '/' + key).encode())
            _hash_array(splits[part][key], digest)
    features = raw.get('node_feat')
    if features is not None:
        _hash_array(np.asarray(features), digest)
    fingerprint = digest.hexdigest()
    directory = destination / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    _save_array(directory / 'train_edges.npy', edges)
    split_files = {}
    for part, fields in splits.items():
        split_files[part] = {}
        for key, value in fields.items():
            filename = 'split_' + part + '_' + key + '.npy'
            _save_array(directory / filename, value)
            split_files[part][key] = filename
    if features is not None:
        _save_array(directory / 'node_features.npy', features)

    # COO construction has O(M) storage; no N*N allocation or complement graph.
    train_adj = sp.coo_matrix((np.ones(len(edges), np.float32),
                               (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    train_adj.sum_duplicates()
    train_adj.data[:] = 1
    train_adj.setdiag(0)
    train_adj.eliminate_zeros()
    if not directed:
        train_adj = train_adj.maximum(train_adj.T).tocsr()
    train_adj.sort_indices()
    _save_csr(directory / 'train_adj', train_adj)
    adj = train_adj.maximum(train_adj.T).tocsr() if directed else train_adj
    adj.sort_indices()
    if directed:
        _save_csr(directory / 'adj', adj)
    audit = dict(dataset=dataset, synthetic=False, num_nodes=n,
                 official_train_positive_count=len(edges), train_adj_nnz=int(train_adj.nnz),
                 structural_adj_nnz=int(adj.nnz), directed_labels=directed,
                 graph_policy='official_train_only; symmetric unweighted structure',
                 validation_edges_added=False, test_edges_added=False,
                 repeated_edges_collapsed_in_structure=True,
                 temporal_weights_used=False, node_feature_dim=0 if features is None else features.shape[1],
                 installed_releases=sorted(p.name for p in official_root.glob('RELEASE*')),
                 split_shapes={part: {key: list(value.shape) for key, value in fields.items()}
                               for part, fields in splits.items()})
    metadata = dict(schema=1, name=dataset, num_nodes=n, directed=directed,
                    fingerprint=fingerprint, has_features=features is not None,
                    split_files=split_files, audit=audit,
                    source_signature=_source_signature(official_root))
    temporary = pointer.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(metadata, indent=2))
    os.replace(temporary, pointer)
    return _from_cache(directory, metadata, cache_hit=False)


def csr_contains(adj, sources, targets):
    """Vectorized binary search of sorted CSR rows, preserving input shape."""
    sources, targets = np.asarray(sources, dtype=np.int64), np.asarray(targets, dtype=np.int64)
    sources, targets = np.broadcast_arrays(sources, targets)
    shape = sources.shape
    src, dst = sources.ravel(), targets.ravel()
    if np.any(src < 0) or np.any(src >= adj.shape[0]) or np.any(dst < 0) or np.any(dst >= adj.shape[1]):
        raise ValueError('CSR lookup node IDs out of range')
    lo, end = adj.indptr[src].astype(np.int64), adj.indptr[src + 1].astype(np.int64)
    hi = end.copy()
    active = lo < hi
    while active.any():
        ix = np.flatnonzero(active)
        mid = (lo[ix] + hi[ix]) // 2
        right = adj.indices[mid] < dst[ix]
        lo[ix[right]] = mid[right] + 1
        hi[ix[~right]] = mid[~right]
        active = lo < hi
    found = np.zeros(len(src), dtype=bool)
    ix = np.flatnonzero(lo < end)
    found[ix] = adj.indices[lo[ix]] == dst[ix]
    return found.reshape(shape)


def sample_non_neighbors(train_adj, sources, count, rng):
    sources = np.asarray(sources, dtype=np.int64).reshape(-1)
    if count < 0:
        raise ValueError('count must be nonnegative')
    n = train_adj.shape[0]
    src = np.repeat(sources, count)
    if not len(src):
        return np.empty((len(sources), count), dtype=np.int64)
    available = n - 1 - (train_adj.indptr[sources + 1] - train_adj.indptr[sources])
    if np.any(available <= 0):
        raise ValueError('A source has no nonself nontraining target')
    result = np.empty(len(src), dtype=np.int64)
    pending = np.arange(len(src))
    for _ in range(256):
        dst = rng.integers(n, size=len(pending), dtype=np.int64)
        keep = (src[pending] != dst) & ~csr_contains(train_adj, src[pending], dst)
        result[pending[keep]] = dst[keep]
        pending = pending[~keep]
        if not len(pending):
            return result.reshape(len(sources), count)
    raise RuntimeError('Nonedge rejection budget exhausted; no invalid fallback was emitted')


def _neighbor_step(adj, current, rng):
    current = np.asarray(current, dtype=np.int64)
    start, end = adj.indptr[current], adj.indptr[current + 1]
    degree = end - start
    result = current.copy()
    live = degree > 0
    offset = (rng.random(int(live.sum())) * degree[live]).astype(np.int64)
    result[live] = adj.indices[start[live] + offset]
    return result


def sample_walk_context(adj, centers, count, rng):
    """Uniform CSR random-walk context; isolated centers repeat themselves."""
    current = np.asarray(centers, dtype=np.int64).reshape(-1).copy()
    result = np.empty((len(current), count), dtype=np.int64)
    for step in range(count):
        current = _neighbor_step(adj, current, rng)
        result[:, step] = current
    return result


def sample_subgraphs(adj, centers, size, fanout, rng):
    """Bounded two-hop sampling, without materializing full ego neighborhoods."""
    if size < 1 or fanout < 1:
        raise ValueError('size and fanout must be positive')
    centers = np.asarray(centers, dtype=np.int64).reshape(-1)
    ids = np.full((len(centers), size), -1, dtype=np.int64)
    for row, center in enumerate(centers):
        if center < 0 or center >= adj.shape[0]:
            raise ValueError('Subgraph center outside graph')
        if size == 1:
            ids[row, 0] = center
            continue
        chosen, seen, frontier = [int(center)], {int(center)}, [int(center)]
        for _hop in range(2):
            next_frontier = []
            for node in frontier:
                lo, hi = adj.indptr[node:node + 2]
                degree = int(hi - lo)
                if not degree:
                    continue
                # Limit temporary samples even for hubs. Underfilling is explicit.
                offsets = (np.arange(degree) if degree <= fanout else
                           np.unique(rng.integers(degree, size=2 * fanout)))
                rng.shuffle(offsets)
                offsets = offsets[:fanout]
                for target in adj.indices[lo + offsets]:
                    target = int(target)
                    if target not in seen:
                        chosen.append(target)
                        seen.add(target)
                        next_frontier.append(target)
                    if len(chosen) == size:
                        break
                if len(chosen) == size:
                    break
            frontier = next_frontier
            if len(chosen) == size or not frontier:
                break
        ids[row, :len(chosen)] = chosen
    valid = ids >= 0
    safe = ids.clip(min=0)
    local = csr_contains(adj, safe[:, :, None], safe[:, None, :])
    local &= valid[:, :, None] & valid[:, None, :]
    return ids, local.astype(np.float32), valid


def make_synthetic(seed=1, directed=False):
    """Small fixtures, explicitly not OGB benchmark results."""
    rng = np.random.default_rng(seed)
    n = 40
    src = np.repeat(np.arange(n), 2)
    dst = (src + np.tile([1, 2], n)) % n
    edges = np.column_stack((src, dst)).astype(np.int64)
    train_adj = sp.coo_matrix((np.ones(len(edges), np.float32), (src, dst)), shape=(n, n)).tocsr()
    if not directed:
        train_adj = train_adj.maximum(train_adj.T).tocsr()
    adj = train_adj.maximum(train_adj.T).tocsr()
    train_adj.sort_indices()
    adj.sort_indices()
    splits = {'train': ({'source_node': src, 'target_node': dst} if directed else {'edge': edges})}
    for split, offset in [('valid', 4), ('test', 5)]:
        source = np.arange(12, dtype=np.int64)
        target = (source + offset) % n
        if directed:
            neg = (source[:, None] + rng.integers(10, 30, size=(len(source), 20))) % n
            splits[split] = dict(source_node=source, target_node=target, target_node_neg=neg)
        else:
            neg_src = rng.integers(n, size=128)
            neg_dst = (neg_src + rng.integers(10, 30, size=128)) % n
            splits[split] = dict(edge=np.column_stack((source, target)),
                                 edge_neg=np.column_stack((neg_src, neg_dst)))
    name = 'ogbl-citation2' if directed else 'ogbl-collab'
    fingerprint = hashlib.sha256(('synthetic-v1:' + str(seed) + ':' + name).encode()).hexdigest()
    return GraphData(name, n, directed, adj, train_adj, edges, splits,
                     rng.normal(size=(n, 8)).astype(np.float32), fingerprint,
                     dict(synthetic=True, dataset=name, num_nodes=n,
                          graph_policy='synthetic_train_only', directed_labels=directed,
                          validation_edges_added=False, test_edges_added=False))
