"""Bounded sparse preprocessing with resumable, configuration-specific caches.

Completed caches are reusable; failed builds are rebuilt after lock release. No operation
materializes N-by-N arrays. Cooccurrence aggregation uses bounded sorted runs
and disk merges, including when one source shard is too large for RAM.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import shutil

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from .data import csr_contains, _neighbor_step
from .locks import file_lock


RECORD = np.dtype([('key', '<i8'), ('count', '<i8')])
EPSILON = 1e-9
MERGE_BLOCK = 262144


def _directory(output, graph, config):
    config = dict(config, graph_fingerprint=graph.fingerprint, schema=1)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:24]
    directory = Path(output) / signature
    directory.mkdir(parents=True, exist_ok=True)
    return directory, config


@contextmanager
def _building(directory):
    with file_lock(directory / 'build.lock', 'structural preprocessing: ' + str(directory)):
        scratch = directory / '_building'
        if scratch.exists():
            shutil.rmtree(scratch)
        scratch.mkdir()
        try:
            yield scratch
        except BaseException:
            shutil.rmtree(scratch, ignore_errors=True)
            raise


def _json_atomic(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True))
    os.replace(temporary, path)


def build_position(graph, output, dim=32, method='diffusion', steps=8, seed=1):
    """Approximate diffusion features, or sparse normalized-Laplacian vectors.

    Diffusion is an explicitly different structural encoding from exact LE:
    X_{t+1}=.5 R+.5 D^-1/2 A D^-1/2 X_t, X_0=R. Isolates retain random
    anchors. Final rows are L2-normalized. Laplacian never falls back to dense.
    """
    n = graph.num_nodes
    if dim < 1 or steps < 0 or method not in {'diffusion', 'laplacian'}:
        raise ValueError('Invalid position configuration')
    directory, config = _directory(output, graph, dict(kind='position', dim=dim,
                                      method=method, steps=steps, seed=seed, restart=.5))
    metadata_path, result_path = directory / 'metadata.json', directory / 'position.npy'
    if metadata_path.exists() and result_path.exists():
        if json.loads(metadata_path.read_text())['config'] != config:
            raise RuntimeError('Position cache configuration mismatch')
        return np.load(result_path, mmap_mode='r')
    with _building(directory) as scratch:
        # Another process may have committed between the first check and this
        # lock acquisition. Never truncate a completed mmap used by readers.
        if metadata_path.exists() and result_path.exists():
            if json.loads(metadata_path.read_text())['config'] != config:
                raise RuntimeError('Position cache configuration mismatch')
            shutil.rmtree(scratch)
            return np.load(result_path, mmap_mode='r')
        rng = np.random.default_rng(seed)
        degree = np.diff(graph.adj.indptr).astype(np.float64)
        invsqrt = np.zeros(n, dtype=np.float64)
        live = degree > 0
        invsqrt[live] = 1 / np.sqrt(degree[live])
        result = np.lib.format.open_memmap(result_path, mode='w+', shape=(n, dim), dtype=np.float32)
        if method == 'laplacian':
            if dim + 1 >= n:
                raise ValueError('Sparse eigsh requires dim+1 < number of nodes; reduce dim')
            # O(M+N*dim) sparse representation; ARPACK convergence is not guaranteed.
            normalized = sp.diags(invsqrt) @ graph.adj @ sp.diags(invsqrt)
            laplacian = sp.eye(n, format='csr') - normalized
            values, vectors = eigsh(laplacian, k=dim + 1, which='SM', tol=1e-4,
                                    v0=rng.normal(size=n))
            order = np.argsort(values)
            for start in range(0, n, 8192):
                result[start:start + 8192] = vectors[start:start + 8192, order[1:dim + 1]]
            eigenvalues = values[order].tolist()
        else:
            base = np.lib.format.open_memmap(scratch / 'random.npy', mode='w+',
                                             shape=(n, dim), dtype=np.float32)
            for start in range(0, n, 8192):
                end = min(n, start + 8192)
                base[start:end] = rng.normal(0, 1 / np.sqrt(dim), size=(end - start, dim))
            buffers = [np.lib.format.open_memmap(scratch / ('iterate%d.npy' % i), mode='w+',
                        shape=(n, dim), dtype=np.float32) for i in range(2)]
            current = base
            for step in range(steps):
                target = buffers[step % 2]
                for start in range(0, n, 4096):
                    end = min(n, start + 4096)
                    block = graph.adj[start:end].astype(np.float32, copy=True)
                    scale = np.repeat(invsqrt[start:end], np.diff(block.indptr))
                    block.data *= (scale * invsqrt[block.indices]).astype(np.float32)
                    target[start:end] = .5 * base[start:end] + .5 * (block @ current)
                target.flush()
                current = target
            for start in range(0, n, 8192):
                block = np.asarray(current[start:start + 8192])
                result[start:start + 8192] = block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
            eigenvalues = None
        result.flush()
        _json_atomic(metadata_path, dict(config=config, shape=[n, dim], dtype='float32',
                     encoding='approximate_random_projection_diffusion' if method == 'diffusion' else 'sparse_laplacian',
                     eigenvalues=eigenvalues, isolates=int((~live).sum())))
        shutil.rmtree(scratch)
    return np.load(result_path, mmap_mode='r')


def _walk_batch(adj, centers, length, rng, p=.5, q=1.):
    """Unweighted node2vec walks; isolated walks terminate with -1 padding."""
    if p <= 0 or q <= 0:
        raise ValueError('walk p/q must be positive')
    centers = np.asarray(centers, dtype=np.int64)
    walks = np.full((len(centers), length), -1, dtype=np.int64)
    walks[:, 0] = centers
    for step in range(1, length):
        previous = walks[:, step - 1]
        live = previous >= 0
        indices = np.flatnonzero(live)
        if not len(indices):
            break
        current = previous[indices]
        has_neighbor = adj.indptr[current + 1] > adj.indptr[current]
        indices, current = indices[has_neighbor], current[has_neighbor]
        if not len(indices):
            break
        if step == 1 or (p == 1 and q == 1):
            walks[indices, step] = _neighbor_step(adj, current, rng)
            continue
        back = walks[indices, step - 2]
        pending = np.arange(len(indices))
        envelope = max(1 / p, 1., 1 / q)
        for _attempt in range(1024):
            proposal = _neighbor_step(adj, current[pending], rng)
            weight = np.where(proposal == back[pending], 1 / p,
                              np.where(csr_contains(adj, back[pending], proposal), 1., 1 / q))
            accepted = rng.random(len(pending)) < weight / envelope
            walks[indices[pending[accepted]], step] = proposal[accepted]
            pending = pending[~accepted]
            if not len(pending):
                break
        if len(pending):
            raise RuntimeError('Biased walk rejection budget exhausted; no uniform fallback used')
    return walks


def _event_keys(walks, n, window):
    parts = []
    for offset in range(1, min(window, walks.shape[1] - 1) + 1):
        source, target = walks[:, :-offset].ravel(), walks[:, offset:].ravel()
        valid = (source >= 0) & (target >= 0)
        source, target = source[valid], target[valid]
        parts.extend((source * n + target, target * n + source))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def _write_records(path, keys, counts):
    records = np.empty(len(keys), dtype=RECORD)
    records['key'], records['count'] = keys, counts
    records.tofile(path)


def _records(path):
    return (np.memmap(path, dtype=RECORD, mode='r') if path.stat().st_size
            else np.empty(0, dtype=RECORD))


def _record_search(table, keys):
    """Lower-bound queries without NumPy copying a whole strided key field.

    ``table['key']`` has a 16-byte stride. Passing the complete field to
    searchsorted can trigger a contiguous temporary proportional to the shard.
    This vectorized binary search only reads O(number_of_queries) records/round.
    """
    lo = np.zeros(len(keys), dtype=np.int64)
    hi = np.full(len(keys), len(table), dtype=np.int64)
    active = lo < hi
    while active.any():
        indices = np.flatnonzero(active)
        mid = (lo[indices] + hi[indices]) // 2
        right = table['key'][mid] < keys[indices]
        lo[indices[right]] = mid[right] + 1
        hi[indices[~right]] = mid[~right]
        active = lo < hi
    return lo


def _merge_runs(first, second, output, block_size=MERGE_BLOCK):
    """Merge arbitrary-size sorted count files using <=2*block_size records."""
    left, right = _records(first), _records(second)
    li = ri = 0
    with output.open('wb') as handle:
        while li < len(left) or ri < len(right):
            if li == len(left):
                block = right[ri:ri + block_size]
                block.tofile(handle)
                ri += len(block)
                continue
            if ri == len(right):
                block = left[li:li + block_size]
                block.tofile(handle)
                li += len(block)
                continue
            la, rb = left[li:li + block_size], right[ri:ri + block_size]
            cutoff = min(la['key'][-1], rb['key'][-1])
            ln = int(np.searchsorted(la['key'], cutoff, side='right'))
            rn = int(np.searchsorted(rb['key'], cutoff, side='right'))
            keys = np.concatenate((la['key'][:ln], rb['key'][:rn]))
            values = np.concatenate((la['count'][:ln], rb['count'][:rn]))
            order = np.argsort(keys, kind='stable')
            keys, values = keys[order], values[order]
            starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
            records = np.empty(len(starts), dtype=RECORD)
            records['key'] = keys[starts]
            records['count'] = np.add.reduceat(values, starts)
            records.tofile(handle)
            li, ri = li + ln, ri + rn
    # Close mappings before unlinking intermediates (also works on Windows).
    del left, right


def _ppmi(keys, counts, marginals, total, n, mode):
    source, target = keys // n, keys % n
    if mode == 'legacy':
        z = float(total) + EPSILON
        joint = counts.astype(np.float64) / z
        denom = (marginals[source].astype(np.float64) / z) * (marginals[target].astype(np.float64) / z)
        value = np.log(joint / (denom + EPSILON) + EPSILON)
    elif mode == 'counts':
        # Distinct, explicitly recorded standard count-domain PPMI variant.
        value = (np.log(counts.astype(np.float64)) + np.log(max(total, 1))
                 - np.log(marginals[source].astype(np.float64))
                 - np.log(marginals[target].astype(np.float64)))
    else:
        raise ValueError('ppmi_mode must be legacy or counts')
    return np.maximum(value, 0)


class PPMIStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / 'metadata.json').read_text())
        self.n = self.metadata['num_nodes']
        self.marginals = np.load(self.directory / 'marginals.npy', mmap_mode='r')
        self.files = [_records(self.directory / name) for name in self.metadata['files']]
        self.shard_width = self.metadata['shard_width']

    def lookup(self, src, dst, normalize=True):
        src, dst = np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)
        if src.shape != dst.shape:
            raise ValueError('PPMI source and target arrays must have equal shapes')
        shape = src.shape
        src, dst = src.ravel(), dst.ravel()
        if np.any(src < 0) or np.any(src >= self.n) or np.any(dst < 0) or np.any(dst >= self.n):
            raise ValueError('PPMI node ID outside graph')
        keys = src * self.n + dst
        result = np.zeros(len(keys), dtype=np.float64)
        shard_ids = src // self.shard_width
        for shard in np.unique(shard_ids):
            query = np.flatnonzero(shard_ids == shard)
            table = self.files[int(shard)]
            if not len(table):
                continue
            positions = _record_search(table, keys[query])
            inside = positions < len(table)
            query, positions = query[inside], positions[inside]
            matches = table['key'][positions] == keys[query]
            query, positions = query[matches], positions[matches]
            if len(query):
                result[query] = _ppmi(keys[query], table['count'][positions], self.marginals,
                                      self.metadata['event_count'], self.n, self.metadata['ppmi_mode'])
        if normalize:
            result = ((result - self.metadata['ppmi_min']) /
                      (self.metadata['ppmi_max'] - self.metadata['ppmi_min'] + 1e-8))
        return result.reshape(shape).astype(np.float32)


def build_cooccurrence(graph, output, walks_per_node=10, walk_length=10, window=3,
                       chunk_nodes=4096, shards=32, seed=1, ppmi_mode='legacy', p=.5, q=1.):
    """Exact global counts for the sampled walks, with bounded-memory aggregation.

    No per-row top-k, missing-count approximation, or mini-batch normalization.
    Arithmetic uses float64 for PPMI and float32 outputs; this preserves the legacy
    formula, not bitwise float32 summation order. Source shards remain disk-backed.
    """
    n = graph.num_nodes
    if min(n, walks_per_node, walk_length, window, chunk_nodes, shards) < 1:
        raise ValueError('Positive graph/walk/chunk/shard sizes required')
    if ppmi_mode not in {'legacy', 'counts'} or p <= 0 or q <= 0:
        raise ValueError('Invalid PPMI mode or walk p/q')
    if n * n > np.iinfo(np.int64).max:
        raise ValueError('Encoded node pair does not fit int64')
    shards = min(shards, n)
    config = dict(kind='cooccurrence', walks_per_node=walks_per_node, walk_length=walk_length,
                  window=window, chunk_nodes=chunk_nodes, shards=shards, seed=seed,
                  ppmi_mode=ppmi_mode, p=p, q=q, sampler='node2vec_rejection_symmetric_train_csr',
                  context_sampler='uniform_walk_separate_from_ppmi_walks')
    directory, config = _directory(output, graph, config)
    metadata_path = directory / 'metadata.json'
    if metadata_path.exists():
        cached = PPMIStore(directory)
        if cached.metadata['config'] != config:
            raise RuntimeError('PPMI cache configuration mismatch')
        return cached
    event_upper = 2 * n * walks_per_node * sum(walk_length - a for a in range(1, min(window, walk_length - 1) + 1))
    # Records are int64 key + int64 count; merges can temporarily coexist with
    # both input generations. Budget three uncompressed event-record generations.
    disk_required = event_upper * RECORD.itemsize * 3 + n * 8 + 1024 ** 2
    free = shutil.disk_usage(directory).free
    if free < disk_required:
        raise OSError('Exact cooccurrence scratch preflight: conservative requirement %.2f GiB, free %.2f GiB. '
                      'Use a larger --cache-root filesystem or explicitly choose a smaller walk budget; '
                      'no budget was reduced.' % (disk_required / 2**30, free / 2**30))
    with _building(directory) as scratch:
        if metadata_path.exists():
            cached = PPMIStore(directory)
            if cached.metadata['config'] != config:
                raise RuntimeError('PPMI cache configuration mismatch')
            shutil.rmtree(scratch)
            return cached
        rng = np.random.default_rng(seed)
        marginals = np.zeros(n, dtype=np.int64)
        width = (n + shards - 1) // shards
        levels = [[] for _ in range(shards)]
        counter = 0
        event_count = 0

        def fresh(shard):
            nonlocal counter
            counter += 1
            return scratch / ('shard%03d_run%08d.bin' % (shard, counter))

        def add_run(shard, path):
            level = 0
            while level < len(levels[shard]) and levels[shard][level] is not None:
                other = levels[shard][level]
                merged = fresh(shard)
                _merge_runs(other, path, merged)
                other.unlink()
                path.unlink()
                levels[shard][level] = None
                path, level = merged, level + 1
            if level == len(levels[shard]):
                levels[shard].append(path)
            else:
                levels[shard][level] = path

        total_walks = n * walks_per_node
        walk_batch = min(chunk_nodes * walks_per_node, 65536)
        for start in range(0, total_walks, walk_batch):
            centers = np.arange(start, min(total_walks, start + walk_batch), dtype=np.int64) // walks_per_node
            walks = _walk_batch(graph.adj, centers, walk_length, rng, p=p, q=q)
            events = _event_keys(walks, n, window)
            event_count += len(events)
            if not len(events):
                continue
            keys, counts = np.unique(events, return_counts=True)
            del events, walks
            counts = counts.astype(np.int64, copy=False)
            rows = keys // n
            starts = np.r_[0, np.flatnonzero(rows[1:] != rows[:-1]) + 1]
            marginals[rows[starts]] += np.add.reduceat(counts, starts)
            boundaries = np.searchsorted(keys, np.arange(shards + 1, dtype=np.int64) * width * n)
            for shard in range(shards):
                lo, hi = boundaries[shard:shard + 2]
                if lo < hi:
                    path = fresh(shard)
                    _write_records(path, keys[lo:hi], counts[lo:hi])
                    add_run(shard, path)
        files, nnz = [], 0
        maximum, minimum = 0., float('inf')
        for shard in range(shards):
            runs = [path for path in levels[shard] if path is not None]
            if runs:
                path = runs.pop()
                for other in runs:
                    merged = fresh(shard)
                    _merge_runs(path, other, merged)
                    path.unlink()
                    other.unlink()
                    path = merged
            else:
                path = fresh(shard)
                path.touch()
            filename = 'counts_%03d.bin' % shard
            final_path = directory / filename
            os.replace(path, final_path)
            files.append(filename)
            records = _records(final_path)
            nnz += len(records)
            for start in range(0, len(records), MERGE_BLOCK):
                block = records[start:start + MERGE_BLOCK]
                values = _ppmi(block['key'], block['count'], marginals, event_count, n, ppmi_mode)
                maximum = max(maximum, float(values.max()))
                minimum = min(minimum, float(values.min()))
        if nnz < n * n or not nnz:
            minimum = 0.
        if int(marginals.sum()) != event_count:
            raise RuntimeError('Global cooccurrence count conservation failed')
        np.save(directory / 'marginals.npy', marginals)
        metadata = dict(config=config, num_nodes=n, nnz=nnz, event_count=event_count,
                        event_upper_bound=event_upper, ppmi_mode=ppmi_mode,
                        ppmi_min=minimum, ppmi_max=maximum, epsilon=EPSILON,
                        normalization_epsilon=1e-8, files=files, shard_width=width,
                        count_dtype='int64', max_merged_input_records=2 * MERGE_BLOCK,
                        max_walks_per_batch=walk_batch, scratch_preflight_bytes=disk_required,
                        numerical_policy='float64 legacy formula, float32 lookup; integer exact counts',
                        isolate_policy='terminate_walk_no_synthetic_self_counts')
        _json_atomic(metadata_path, metadata)
        shutil.rmtree(scratch)
    return PPMIStore(directory)
