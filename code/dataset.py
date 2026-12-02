"""The original CSV reader, restricted to the two released PPI graphs.

Insertion order and string node identifiers are preserved for the historical
pretrained tables. No component filtering or node relabeling is applied here.
"""
from pathlib import Path

import networkx as nx
import pandas as pd


class GraphDataset:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.graph = None
        self.node_subjects = pd.DataFrame()

    def load_graph(self, dataset, add_feats=False):
        if dataset not in ('a_thaliana', 'c_elegans'):
            raise ValueError('Only a_thaliana and c_elegans are released.')
        if add_feats:
            raise ValueError('This release uses topology without extra node features.')
        graph = nx.Graph(name=dataset)
        with (self.base_path / dataset / 'edge_list.csv').open() as stream:
            next(stream)
            for line in stream:
                source, target = line.strip().split(',')[:2]
                graph.add_edge(source, target)
        self.graph = graph

