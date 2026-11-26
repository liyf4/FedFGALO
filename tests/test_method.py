
import pathlib
import sys
import unittest

import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from config import args_parser
from data import get_labels, partition_clients, split_auxiliary
from optimizer import HybridCaputoSGD, history_weights
from server import guided_start, select_neighbors, top_m_aggregate
from train import run_experiment


class ToyDataset(Dataset):
    def __init__(self, count):
        self.targets = torch.arange(count) % 3
        self.images = torch.randn(count, 1, 28, 28)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


class ManuscriptMethodTests(unittest.TestCase):
    def test_disjoint_split_and_all_client_allocations(self):
        refinement, scoring, pool = split_auxiliary(ToyDataset(180), 2, .1,
                                                      np.random.default_rng(11))
        self.assertEqual((len(refinement), len(scoring), len(pool)), (6, 18, 156))
        self.assertEqual(len(set(refinement.indices + scoring.indices + pool.indices)), 180)
        for method in ('iid', 'noniid_one', 'noniid_two', 'dirichlet'):
            clients = partition_clients(pool, 3, method, np.random.default_rng(11))
            self.assertEqual(sorted(i for indices in clients.values() for i in indices),
                             list(range(len(pool))))
            if method.startswith('noniid_'):
                expected = 1 if method == 'noniid_one' else 2
                self.assertTrue(all(len(set(get_labels(pool)[v])) == expected
                                    for v in clients.values()))

    def test_cosine_selection_guidance_ties_and_history_weights(self):
        history = {0: {'w': torch.tensor([1., 0.])},
                   1: {'w': torch.tensor([.9, .1])},
                   2: {'w': torch.tensor([-1., 0.])}}
        self.assertEqual(select_neighbors({}, 0, 2), [])
        self.assertEqual(select_neighbors(history, 0, 1), [1])
        aggregate, chosen = top_m_aggregate(history, {0: .5, 1: .5, 2: .1}, 2)
        self.assertEqual(chosen, [0, 1])
        torch.testing.assert_close(aggregate['w'], torch.tensor([.95, .05]))
        torch.testing.assert_close(guided_start(history[0], history[0],
                                                 {'w': torch.zeros(2)}, .9)['w'],
                                   history[0]['w'])
        self.assertAlmostEqual(history_weights(3, .8).sum().item(), 1., places=6)
        p = torch.nn.Parameter(torch.tensor([1.]))
        optimizer = HybridCaputoSGD([p], lr=.1, alpha=.8, hist_size=5, beta=.1)
        for value in (2., 1.):
            p.grad = torch.tensor([value])
            optimizer.step()
        torch.testing.assert_close(p, torch.tensor([.71]))

    def test_two_round_training_uses_official_test(self):
        torch.set_num_threads(1)
        args = args_parser(['--num_users', '3', '--neighbors', '1', '--top_m', '2',
                            '--sampling', 'noniid_two', '--model', 'mlp',
                            '--classwise', '2', '--local_ep', '1', '--server_ep', '1',
                            '--rounds', '2', '--bs', '8', '--local_bs', '16',
                            '--server_bs', '4', '--gpu', '-1'])
        records, sizes = run_experiment(ToyDataset(180), ToyDataset(30), args)
        self.assertEqual(len(records), 2)
        self.assertEqual(sizes['official_test'], 30)
        self.assertEqual([row['round'] for row in records], [1, 2])
        self.assertTrue(all(0 <= row['test_accuracy'] <= 100 for row in records))


if __name__ == '__main__':
    unittest.main()
