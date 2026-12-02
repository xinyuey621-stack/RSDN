"""Run only JC, CN, PA, RA, Katz, DeepWalk, and Node2Vec on Atha/Cele."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['a_thaliana', 'c_elegans'], required=True)
    parser.add_argument('--methods', nargs='+', default=['JC', 'CN', 'PA', 'RA', 'Katz',
                                                      'DeepWalk', 'Node2Vec'],
                        choices=['JC', 'CN', 'PA', 'RA', 'Katz', 'DeepWalk', 'Node2Vec'])
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--dim', type=int, default=256)
    parser.add_argument('--walk-number', type=int, default=20)
    parser.add_argument('--walk-length', type=int, default=10)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--w2v-epochs', type=int, default=5)
    parser.add_argument('--p', type=float, default=0.5)
    parser.add_argument('--q', type=float, default=1.0)
    parser.add_argument('--katz-beta', type=float)
    args = parser.parse_args()
    if min(args.trials, args.dim, args.walk_number, args.walk_length, args.window, args.w2v_epochs) <= 0:
        parser.error('Training budgets must be positive.')
    if args.p <= 0 or args.q <= 0:
        parser.error('p and q must be positive.')

    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score, average_precision_score
    from dataset import GraphDataset
    from heuristics import METHODS, topology_scores
    from models.node2vec import Node2Vec
    from tasks.link_prediction import LinkPredictor, binary_operators, set_seed, split_train_test_edges

    data = GraphDataset(args.data_root)
    data.load_graph(args.dataset)
    output = args.output or ROOT / 'outputs' / 'baselines' / args.dataset / datetime.now().strftime(
        '%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    records = []
    for trial in range(args.trials):
        seed = trial + 1
        set_seed(seed)
        graph, examples, labels = split_train_test_edges(data.graph, test_size=0.3, seed=seed)
        x_train, x_test, x_valid = examples
        y_train, y_test, y_valid = labels
        np.savez_compressed(output / f'split_seed{seed}.npz', X_train=x_train, X_valid=x_valid,
                            X_test=x_test, Y_train=y_train, Y_valid=y_valid, Y_test=y_test)
        for method in args.methods:
            set_seed(seed)
            metadata = {}
            if method in METHODS:
                probabilities, metadata = topology_scores(graph, x_test, method, args.katz_beta)
                # These are raw ranking scores; there is no classifier or probability calibration.
                auc = roc_auc_score(y_test, probabilities)
                ap = average_precision_score(y_test, probabilities)
            else:
                # p=q=1 invokes the walker's uniform DeepWalk path.
                p, q = (1.0, 1.0) if method == 'DeepWalk' else (args.p, args.q)
                model = Node2Vec(graph, embed_size=args.dim)
                model.train(workers=1, iter=args.w2v_epochs, window_size=args.window,
                            walk_number=args.walk_number, walk_length=args.walk_length,
                            p=p, q=q, seed=seed)
                embeddings = model.get_embeddings()
                evaluator = LinkPredictor(args=SimpleNamespace(embed_size=args.dim))
                candidates = []
                for operator in binary_operators:
                    classifier = evaluator.train(x_train, y_train, operator, embeddings)
                    valid = evaluator.predict(classifier, x_valid, y_valid, operator, embeddings)
                    candidates.append(valid)
                best = max(candidates, key=lambda row: row['score']['auc_roc'])
                test = evaluator.predict(best['classifier'], x_test, y_test,
                                         best['binary_operator'], embeddings)
                probabilities = test['Y_prob']
                auc = roc_auc_score(y_test, probabilities)
                ap = average_precision_score(y_test, probabilities)
                metadata = {'selected_operator': best['binary_operator'].__name__,
                            'selection_validation_auc_rounded': best['score']['auc_roc'],
                            'walk_p': p, 'walk_q': q, 'word2vec_workers': 1}
            record = {'method': method, 'trial': trial, 'seed': seed,
                      'auc_roc': float(auc), 'auc_pr': float(ap), **metadata}
            records.append(record)
            np.savez_compressed(output / f'{method}_seed{seed}.npz',
                                Y_true=y_test, scores=probabilities)
            print(json.dumps(record), flush=True)
    scores = pd.DataFrame(records)
    scores.to_csv(output / 'per_trial.csv', index=False)
    scores.groupby('method')[['auc_roc', 'auc_pr']].agg(['mean', 'std']).to_csv(output / 'summary.csv')
    print(f'Results: {output.resolve()}')


if __name__ == '__main__':
    main()

