"""Source identity, supplied inputs, and score formulas for the release."""
import hashlib
from pathlib import Path
import sys
import unittest

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))

from dataset import GraphDataset
from heuristics import topology_scores
from no1_contract import verify_no1_model
from paths import load_pretrained_embeddings
from types import SimpleNamespace


class ReleaseTests(unittest.TestCase):
    def test_core_and_helper_logic_matches_existing_no1_pins(self):
        self.assertEqual(verify_no1_model()['status'], 'verified')

    def test_dataset_order_and_tensor_shapes(self):
        expected = {
            'a_thaliana': (2774, 6205, 'fb5e1ed9e9df2c1e85ce547b40f998d264725847d551422c3bd1ba28a33929d6'),
            'c_elegans': (2528, 3864, '21c0797adf49bf0dc27f1867f76e5a8b160ae30fcf7e8fb1e52a2783257757c6'),
        }
        for name, (nodes, edges, node_hash) in expected.items():
            with self.subTest(dataset=name):
                data = GraphDataset(ROOT / 'data')
                data.load_graph(name)
                self.assertEqual((len(data.graph), data.graph.number_of_edges()), (nodes, edges))
                self.assertEqual(hashlib.sha256('\n'.join(data.graph.nodes()).encode()).hexdigest(), node_hash)
                args = SimpleNamespace(dataset=name, embedding_dir=ROOT / 'pretrained')
                self.assertEqual([tuple(v.shape) for v in load_pretrained_embeddings(args, nodes)],
                                 [(nodes, 256), (nodes, 256)])

    def test_local_scores_match_networkx_reference(self):
        graph = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)])
        pairs = [(0, 2), (0, 1), (1, 3)]
        references = {
            'JC': [s for _, _, s in nx.jaccard_coefficient(graph, pairs)],
            'PA': [s for _, _, s in nx.preferential_attachment(graph, pairs)],
            'RA': [s for _, _, s in nx.resource_allocation_index(graph, pairs)],
            'CN': [len(list(nx.common_neighbors(graph, u, v))) for u, v in pairs],
        }
        for name, expected in references.items():
            with self.subTest(method=name):
                actual, _ = topology_scores(graph, pairs, name)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)

    def test_sparse_katz_matches_dense_resolvent(self):
        graph = nx.cycle_graph(5)
        pairs = [(0, 2), (1, 3), (0, 0), (4, 1)]
        scores, metadata = topology_scores(graph, pairs, 'Katz')
        matrix = nx.to_numpy_array(graph)
        expected = np.linalg.inv(np.eye(5) - metadata['katz_beta'] * matrix) - np.eye(5)
        np.testing.assert_allclose(scores, [expected[u, v] for u, v in pairs], atol=1e-14)


if __name__ == '__main__':
    unittest.main()
