"""Train the released historical RSDN/712 model on Atha or Cele."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))


def file_record(path):
    return {'file': Path(path).name,
            'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['a_thaliana', 'c_elegans'], required=True)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--embedding-dir', type=Path, default=ROOT / 'pretrained')
    parser.add_argument('--embedding-layer0', type=Path)
    parser.add_argument('--embedding-layer1', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--trials', dest='n_trials', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=5120)
    parser.add_argument('--walk-number', dest='walk_number', type=int, default=20)
    parser.add_argument('--walk-length', dest='walk_length', type=int, default=10)
    parser.add_argument('--p', type=float, default=0.5)
    parser.add_argument('--q', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0,
                        help='Startup seed; historical trial seeds are 1..trials.')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    if min(args.n_trials, args.epochs, args.batch_size, args.walk_number, args.walk_length) <= 0:
        parser.error('Training budgets must be positive.')
    if args.p <= 0 or args.q <= 0:
        parser.error('p and q must be positive.')
    args.embed_size = 256  # Historical gate and positional dimensions are fixed.

    import torch
    import pandas as pd
    from dataset import GraphDataset
    from no1_contract import verify_no1_model
    from paths import load_pretrained_embeddings, resolve_embedding_paths
    from tasks.link_prediction import LinkPredictor, set_seed

    contract = verify_no1_model()
    data = GraphDataset(args.data_root)
    data.load_graph(args.dataset)
    graph = data.graph
    tensors = load_pretrained_embeddings(args, graph.number_of_nodes())
    print(f'{args.dataset}: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges')
    print(f'Pretrained shapes: {[tuple(t.shape) for t in tensors]}')
    print('Pinned 712 model/helper semantics: PASS')
    del tensors
    if args.check_inputs:
        print('Input/import checks passed. Historical pretraining provenance remains incomplete.')
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Historical 712 PPMI explicitly requires CUDA. '
                           'Input checks and the scalable CPU smoke test work without a GPU.')
    output = args.output or (ROOT / 'outputs' / 'rsdn' / args.dataset /
                             datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ('torch', 'numpy', 'scipy', 'networkx', 'gensim', 'pandas',
                    'scikit-learn', 'xgboost'):
        versions[package] = importlib.metadata.version(package)
    write_json(output / 'config.json', vars(args))
    write_json(output / 'provenance.json', {
        'model': 'historical_rsdn_712', 'source_contract': contract,
        'inputs': [file_record(args.data_root / args.dataset / 'edge_list.csv')] +
                  [file_record(p) for p in resolve_embedding_paths(args)],
        'node_order_sha256': hashlib.sha256('\n'.join(graph.nodes()).encode()).hexdigest(),
        'versions': versions, 'trial_seeds': list(range(1, args.n_trials + 1)),
        'representations': {'Average Embedding': 'psi', 'Phi Embedding': 'fused',
                            'Psi Embedding': 'phi'},
        'pretraining_provenance': 'Historical split/row-generation records unavailable.',
        'budget_status': 'Explicit release preset; final paper command not independently established.',
    })
    set_seed(args.seed)
    started = time.perf_counter()
    write_json(output / 'status.json', {'status': 'running'})
    try:
        predictor = LinkPredictor(args=args, graph=graph, results_path=str(output))
        result = predictor.train_and_evaluate('FreeKD_DNE_QL_speed', n_trials=args.n_trials)
        scores = pd.DataFrame(result['score'].tolist())
        scores.to_csv(output / 'per_trial.csv', index=False)
        scores.groupby('representation')[['auc_roc', 'auc_pr', 'acc', 'f1', 'bcc']].agg(
            ['mean', 'std']).to_csv(output / 'summary.csv')
        write_json(output / 'status.json', {'status': 'complete',
                   'seconds': time.perf_counter() - started})
    except BaseException as error:
        write_json(output / 'status.json', {'status': 'failed', 'error': repr(error)})
        raise
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()

