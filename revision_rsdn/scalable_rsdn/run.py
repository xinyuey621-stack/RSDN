"""CLI for the isolated scalable RSDN variant. See the adjacent README.md."""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .data import load_graph, make_synthetic
from .preprocess import build_position, build_cooccurrence
from .engine import build_base_features, pretrain, train_main, write_json
from .downstream import fit_decoder
from .metrics import RunMetrics, write_provenance


ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['ogbl-collab', 'ogbl-ppa', 'ogbl-citation2', 'ogbl-ddi'], default='ogbl-collab')
    p.add_argument('--data-root', type=Path, default=ROOT / 'data' / 'ogb')
    p.add_argument('--cache-root', type=Path, default=ROOT / 'data' / 'rsdn_scalable')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--download', action='store_true', help='Download missing official OGB data, without interactive prompts')
    p.add_argument('--prepare-only', action='store_true', help='Build/reuse structural caches; do not train or report scores')
    p.add_argument('--encoder-only', action='store_true',
                   help='Train/export embeddings, leaving downstream to a separate common predictor')
    p.add_argument('--synthetic', action='store_true', help='Tiny functional fixture, explicitly not a benchmark result')
    p.add_argument('--device', default='auto', help='auto, cpu, cuda, or a logical cuda:index')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--cpu-threads', type=int, default=8)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--position-dim', type=int, default=32)
    p.add_argument('--position-method', choices=['diffusion', 'laplacian'], default='diffusion')
    p.add_argument('--diffusion-steps', type=int, default=8)
    p.add_argument('--no-node-features', action='store_true')
    p.add_argument('--walks-per-node', type=int, default=10)
    p.add_argument('--walk-length', type=int, default=10)
    p.add_argument('--walk-window', type=int, default=3)
    p.add_argument('--walk-p', type=float, default=.5)
    p.add_argument('--walk-q', type=float, default=1.)
    p.add_argument('--walk-chunk-nodes', type=int, default=1024)
    p.add_argument('--cooccurrence-shards', type=int, default=32)
    p.add_argument('--ppmi-mode', choices=['legacy', 'counts'], default='legacy')
    p.add_argument('--subgraph-size', type=int, default=32)
    p.add_argument('--fanout', type=int, default=8)
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--transformer-layers', type=int, default=3)
    p.add_argument('--mask-ratio', type=float, default=.15)
    p.add_argument('--identity-candidates', type=int, default=1024)
    p.add_argument('--pretrain-epochs', type=int, default=10)
    p.add_argument('--pretrain-batch-size', type=int, default=128)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--main-batch-size', type=int, default=512)
    p.add_argument('--main-pairs-per-node', type=int, default=10,
                   help='Online random-walk positive pairs per non-isolated node per main epoch')
    p.add_argument('--anchors', type=int, default=128)
    p.add_argument('--contexts', type=int, default=9)
    p.add_argument('--candidate-count', type=int, default=32)
    p.add_argument('--uniform-negative-fraction', type=float, default=.5)
    p.add_argument('--gan-warmup-steps', type=int, default=100)
    p.add_argument('--gan-lr', type=float, default=.001)
    p.add_argument('--lr', type=float, default=.001)
    p.add_argument('--weight-decay', type=float, default=.0001)
    p.add_argument('--dropout', type=float, default=.1)
    p.add_argument('--align-weight', type=float, default=.1)
    p.add_argument('--distill-weight', type=float, default=.1)
    p.add_argument('--gate-weight', type=float, default=.2)
    p.add_argument('--decoder-epochs', type=int, default=20)
    p.add_argument('--decoder-batch-size', type=int, default=8192)
    p.add_argument('--decoder-lr', type=float, default=.001)
    p.add_argument('--eval-every', type=int, default=1)
    p.add_argument('--eval-batch-size', type=int, default=65536)
    p.add_argument('--metric-query-batch', type=int, default=64)
    p.add_argument('--export-batch-size', type=int, default=8192)
    p.add_argument('--pretrain-max-steps', type=int, default=0, help='Debug cap per epoch; 0 means full pass')
    p.add_argument('--main-max-steps', type=int, default=0, help='Debug cap per epoch; 0 means configured full pair budget')
    p.add_argument('--downstream-max-steps', type=int, default=0, help='Debug cap per epoch; 0 means all training positives')
    return p


def validate_args(args):
    positive = ['cpu_threads', 'dim', 'position_dim', 'diffusion_steps', 'walks_per_node',
        'walk_length', 'walk_window', 'walk_chunk_nodes', 'cooccurrence_shards', 'subgraph_size',
        'fanout', 'heads', 'transformer_layers', 'identity_candidates', 'pretrain_epochs',
        'pretrain_batch_size', 'epochs', 'main_batch_size', 'main_pairs_per_node', 'anchors',
        'contexts', 'candidate_count', 'decoder_epochs', 'decoder_batch_size', 'eval_every',
        'eval_batch_size', 'metric_query_batch', 'export_batch_size']
    for name in positive:
        if getattr(args, name) <= 0:
            raise ValueError('--%s must be positive' % name.replace('_', '-'))
    if args.walk_length < 2 or args.candidate_count < 2:
        raise ValueError('walk-length and candidate-count must be at least 2')
    if args.dim % args.heads:
        raise ValueError('dim must be divisible by heads')
    for name in ['pretrain_max_steps', 'main_max_steps', 'downstream_max_steps', 'gan_warmup_steps']:
        if getattr(args, name) < 0:
            raise ValueError('%s cannot be negative' % name)
    for name in ['lr', 'decoder_lr', 'gan_lr', 'walk_p', 'walk_q']:
        if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError('%s must be finite and positive' % name)
    if not 0 < args.mask_ratio <= 1 or not 0 <= args.dropout < 1:
        raise ValueError('mask-ratio must be in (0,1], dropout in [0,1)')
    if not 0 <= args.uniform_negative_fraction <= 1:
        raise ValueError('uniform-negative-fraction must be in [0,1]')
    if args.seed < 0:
        raise ValueError('seed must be nonnegative')
    if args.synthetic and args.dataset not in ['ogbl-collab', 'ogbl-citation2']:
        raise ValueError('synthetic fixture supports collab/citation2 protocols only')


def run(args):
    validate_args(args)
    from .dependencies import check_ogb
    check_ogb()
    args.output = args.output.resolve()
    args.data_root = args.data_root.resolve()
    args.cache_root = args.cache_root.resolve()
    cache_dir = args.cache_root / (('synthetic-' if args.synthetic else '') + args.dataset)
    args.output.mkdir(parents=True, exist_ok=False)
    cache_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable in this process; select --device cpu or run on a GPU host')
    config = {**vars(args), 'cache_dir': cache_dir, 'device': str(device), 'version': __version__}
    write_json(args.output / 'config.json', {k: str(v) if isinstance(v, Path) else v for k, v in config.items()})
    sources = sorted(str(path.relative_to(ROOT)) for path in Path(__file__).parent.glob('*.py'))
    source_hashes = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in sources}
    write_json(args.output / 'source_start.json', source_hashes)
    metrics = RunMetrics(args.output, device if device.type == 'cuda' and not args.prepare_only else None,
                         stages=('loader', 'position', 'cooccurrence', 'base_features', 'downstream'))
    try:
        with metrics.stage('loader', use_cuda=False):
            graph = make_synthetic(args.seed, args.dataset == 'ogbl-citation2') if args.synthetic else \
                load_graph(args.dataset, args.data_root, cache_dir, download=args.download)
            metrics.profile['stages']['loader']['cache_hit'] = graph.audit.get('cache_hit', False)
        write_json(args.output / 'audit.json', {**graph.audit, 'fingerprint': graph.fingerprint,
            'model': 'rsdn_scalable_v1', 'node_features_used': not args.no_node_features and graph.node_features is not None,
            'test_edges_used_for_training': False, 'validation_edges_added_to_test_graph': False,
            'main_positive_policy': 'online_uniform_walk_contexts',
            'main_pairs_per_active_node': args.main_pairs_per_node,
            'debug_training_caps': bool(args.pretrain_max_steps or args.main_max_steps or args.downstream_max_steps)})
        events = 2 * graph.num_nodes * args.walks_per_node * sum(
            args.walk_length - offset for offset in range(1, min(args.walk_window, args.walk_length - 1) + 1))
        print(json.dumps({'dataset': graph.name, 'nodes': graph.num_nodes,
            'train_edges': len(graph.train_edges), 'device': str(device),
            'cooccurrence_event_upper_bound': events,
            'one_dense_fp32_matrix_GiB_avoided': 4 * graph.num_nodes**2 / 2**30,
            'scratch_free_GiB': shutil.disk_usage(cache_dir).free / 2**30}), flush=True)
        with metrics.stage('position', use_cuda=False):
            previous = set((cache_dir / 'position').glob('*/metadata.json'))
            positional = build_position(graph, cache_dir / 'position', dim=args.position_dim,
                method=args.position_method, steps=args.diffusion_steps, seed=args.seed)
            position_meta_path = Path(positional.filename).parent / 'metadata.json'
            position_metadata = json.loads(position_meta_path.read_text())
            write_json(args.output / 'position.json', position_metadata)
            metrics.profile['stages']['position']['cache_hit'] = position_meta_path in previous
        with metrics.stage('cooccurrence', use_cuda=False):
            previous = set((cache_dir / 'cooccurrence').glob('*/metadata.json'))
            ppmi = build_cooccurrence(graph, cache_dir / 'cooccurrence',
                walks_per_node=args.walks_per_node, walk_length=args.walk_length, window=args.walk_window,
                chunk_nodes=args.walk_chunk_nodes, shards=args.cooccurrence_shards, seed=args.seed,
                ppmi_mode=args.ppmi_mode, p=args.walk_p, q=args.walk_q)
            metrics.profile['stages']['cooccurrence']['cache_hit'] = ppmi.directory / 'metadata.json' in previous
            metrics.profile['stages']['cooccurrence']['cache_bytes'] = sum(
                path.stat().st_size for path in ppmi.directory.iterdir() if path.is_file())
            write_json(args.output / 'cooccurrence.json', ppmi.metadata)
        if args.prepare_only:
            metrics.finish('prepared_only')
            return {'status': 'prepared_only', 'num_nodes': graph.num_nodes, 'output': str(args.output)}
        with metrics.stage('base_features', use_cuda=False):
            features = build_base_features(graph, positional, args.output, not args.no_node_features)
        pretrained = pretrain(graph, features, args, args.output, device, metrics)
        embeddings = train_main(graph, features, pretrained, ppmi, args, args.output, device, metrics)
        if args.encoder_only:
            write_provenance(args.output, ROOT, embeddings, sources,
                             device if device.type == 'cuda' else None, source_hashes=source_hashes)
            metrics.finish('complete')
            print(json.dumps({'status': 'encoder_only_complete', 'dataset': graph.name,
                              'model': 'rsdn_scalable_v1', 'output': str(args.output)}), flush=True)
            return {'status': 'encoder_only_complete', 'output': str(args.output)}
        with metrics.stage('downstream'):
            result = fit_decoder(graph, embeddings, args.output, device,
                epochs=args.decoder_epochs, batch_size=args.decoder_batch_size, lr=args.decoder_lr,
                seed=args.seed, eval_every=args.eval_every, eval_batch_size=args.eval_batch_size,
                max_steps=args.downstream_max_steps, metric_query_batch=args.metric_query_batch)
        write_provenance(args.output, ROOT, embeddings, sources,
                         device if device.type == 'cuda' else None, source_hashes=source_hashes)
        result.update({'model': 'rsdn_scalable_v1', 'position_method': args.position_method,
            'ppmi_mode': args.ppmi_mode, 'pretrain_epochs': args.pretrain_epochs,
            'main_epochs': args.epochs, 'synthetic': args.synthetic,
            'debug_training_caps': bool(args.pretrain_max_steps or args.main_max_steps or args.downstream_max_steps),
            'formal_multiseed_claim': False})
        result['debug'] = result['debug_training_caps']
        result['status'] = ('synthetic_smoke' if args.synthetic else
                            'debug_steps' if result['debug'] else 'full_configured_budget')
        write_json(args.output / 'result.json', result)
        metrics.finish('complete')
        print(json.dumps(result, indent=2), flush=True)
        return result
    except BaseException as error:
        metrics.finish('failed', error)
        raise


def main():
    run(parser().parse_args())


if __name__ == '__main__':
    main()
