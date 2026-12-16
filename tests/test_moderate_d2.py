import json
import unittest

import numpy as np
import torch
from scipy.sparse import csr_matrix

from methods.moderate_d2 import d2_positions, moderate_positions, neighbor_graph
from scripts.build_moderate_d2_notebook import DESTINATION, build_moderate_d2


class CoresetTests(unittest.TestCase):
    def test_moderate_preserves_class_quotas_and_uses_middle_ranks(self):
        x = np.array([[0], [1], [2], [4], [20], [21], [45]], dtype=float)
        selected, quotas = moderate_positions(x, [0, 0, 0, 0, 1, 1, 1], 3)
        self.assertEqual(quotas, [2, 1])
        self.assertEqual(selected, [2, 0, 4])

    def test_graph_is_symmetric_and_excludes_self_even_for_duplicates(self):
        graph = neighbor_graph(torch.tensor([[0.], [0.], [2.]]), 1, 2).toarray()
        np.testing.assert_array_equal(graph, graph.T)
        np.testing.assert_array_equal(np.diag(graph), 0)
        self.assertEqual(graph[0, 1], 1)

    def test_d2_penalizes_selected_neighbors(self):
        graph = csr_matrix([[0., .9, 0., 0.], [.9, 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0., 0.]])
        self.assertEqual(d2_positions(graph, [1., .9, .8, 0.], 3), [0, 2, 1])

    def test_notebook_matches_generator(self):
        self.assertEqual(json.loads(DESTINATION.read_text(encoding="utf-8")), build_moderate_d2())
