import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'methods'))
from less_selection import (adam_direction, checkpoint_score, checkpoint_weights,
    linear_schedule_factor, load_checkpoint, normalize_projected, per_example_gradient,
    split_dataset, stable_topk, warmup_model)


class LessMathTests(unittest.TestCase):
    def test_adam_author_direction_uses_frozen_moments(self):
        gradient = torch.tensor([2., -4.])
        first = torch.tensor([1., -2.])
        second = torch.tensor([4., 9.])
        original = [value.clone() for value in (gradient, first, second)]
        actual = adam_direction(gradient, first, second, [.5, .75], .125)
        expected = torch.tensor([1.5 / math.sqrt(4.125), -3 / math.sqrt(10.875)])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(adam_direction(gradient, first, second, [.5, .75], .125), expected)
        for value, saved in zip((gradient, first, second), original):
            self.assertTrue(torch.equal(value, saved))
        for invalid in (torch.tensor([float('nan'), 1.]), torch.tensor([float('inf'), 1.])):
            with self.assertRaises(ValueError):
                adam_direction(invalid, first, second, [.5, .75], .125)
        with self.assertRaises(ValueError):
            adam_direction(gradient, first, -second, [.5, .75], .125)

    def test_projection_normalization_rejects_zero_and_nonfinite(self):
        torch.testing.assert_close(normalize_projected(torch.tensor([[3., 4.]], dtype=torch.float16)),
                                   torch.tensor([[.6, .8]]))
        for bad in (torch.zeros(1, 2), torch.tensor([[float('nan'), 1.]]),
                    torch.tensor([[float('inf'), 1.]])):
            with self.assertRaises(ValueError):
                normalize_projected(bad)

    def test_checkpoint_weighted_mean_cosine(self):
        first = checkpoint_score(np.array([[1., 0.], [0., 1.]]), np.array([[1., 0.], [0., 1.]]))
        second = checkpoint_score(np.array([[0., 1.], [-1., 0.]]), np.array([[1., 0.], [1., 0.]]))
        weights = checkpoint_weights([1., 3.])
        np.testing.assert_allclose(weights, [.25, .75])
        np.testing.assert_allclose(weights[0] * first + weights[1] * second, [.125, -.625])
        self.assertAlmostEqual(first[0], .5)  # Renormalizing the reference mean gives sqrt(.5).
        np.testing.assert_allclose(checkpoint_weights([0., 3.]), [0., 1.])
        for rates in ([], [0., 0.], [-1., 2.], [float('nan')]):
            with self.assertRaises(ValueError):
                checkpoint_weights(rates)

    def test_global_topk_is_stable_by_train_id(self):
        self.assertEqual(stable_topk([8, 3, 12, 1], [1., 1., 1., 1.], 2), [1, 3])
        self.assertEqual(stable_topk([8, 3, 12, 1], [-3., 0., 2., 0.], 3), [12, 1, 3])
        for ids, scores, budget in (([1, 1], [1., 2.], 1), ([1], [float('nan')], 1), ([1], [1.], 2)):
            with self.assertRaises(ValueError):
                stable_topk(ids, scores, budget)

    def test_linear_schedule_matches_warmup_then_decay(self):
        self.assertEqual([linear_schedule_factor(i, 2, 6) for i in range(7)],
                         [0., .5, 1., .75, .5, .25, 0.])


class SplitTests(unittest.TestCase):
    def test_full_budget_disjoint_balanced_and_seeded(self):
        ids = np.arange(67349) + 90000
        labels = np.arange(len(ids)) % 2
        selection = dict(reference_per_class=16, warmup_fraction=.05)
        actual = split_dataset(ids, labels, 42, selection, .1, 2)
        self.assertEqual(actual, split_dataset(ids, labels, 42, selection, .1, 2))
        self.assertNotEqual(actual['reference'], split_dataset(ids, labels, 43, selection, .1, 2)['reference'])
        self.assertEqual(actual['budget'], 6734)
        self.assertEqual(len(actual['reference']), 32)
        self.assertEqual(len(actual['candidates']), 67317)
        self.assertEqual(len(actual['warmup']), 3365)
        self.assertEqual(np.bincount(labels[actual['reference']]).tolist(), [16, 16])
        self.assertFalse(set(actual['reference']) & set(actual['candidates']))
        self.assertFalse(set(actual['reference']) & set(actual['warmup']))
        self.assertTrue(set(actual['warmup']).issubset(actual['candidates']))
        self.assertEqual(len(set(actual['warmup'])), len(actual['warmup']))

    def test_tiny_and_pilot_budget_are_based_on_population(self):
        pilot = split_dataset(list(range(1029)), np.arange(1029) % 2, 42,
                              dict(reference_per_class=16, warmup_fraction=.05), .1, 2)
        self.assertEqual(pilot['budget'], 102)
        self.assertEqual(len(pilot['warmup']), 49)
        tiny = split_dataset([20, 30, 40, 50, 60, 70], [0, 1, 0, 1, 0, 1], 9,
                             dict(reference_per_class=1, warmup_fraction=.5), .5, 2)
        self.assertEqual(tiny['budget'], 3)
        self.assertEqual(len(tiny['candidates']), 4)
        self.assertEqual(len(tiny['warmup']), 2)
        with self.assertRaises(ValueError):
            split_dataset([1, 1], [0, 1], 1, dict(reference_per_class=1, warmup_fraction=.5), .1, 2)
        with self.assertRaises(ValueError):
            split_dataset([1, 2], [0, 1], 1, dict(reference_per_class=2, warmup_fraction=.5), .1, 2)


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.eye(2), requires_grad=False)
        self.a = torch.nn.Parameter(torch.tensor([[.2, .4]]))
        self.b = torch.nn.Parameter(torch.tensor([[.3], [-.1]]))
        self.head_scale = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, input_ids, labels=None, attention_mask=None):
        logits = input_ids.float() @ (self.base + self.b @ self.a).T * self.head_scale
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits, labels)
        return types.SimpleNamespace(logits=logits, loss=loss)


class AutogradTests(unittest.TestCase):
    def test_actual_single_example_ce_lora_gradient(self):
        model = TinyClassifier().eval()
        batch = dict(input_ids=torch.tensor([[1., 2.]]), attention_mask=torch.ones(1, 2), labels=torch.tensor([1]))
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        actual = per_example_gradient(model, batch, [('a', model.a), ('b', model.b)])
        probability = 1 / (1 + math.exp(.6))
        expected = torch.tensor([.4 * probability, .8 * probability, probability, -probability])
        torch.testing.assert_close(actual, expected)
        self.assertTrue(all(value.grad is None for value in model.parameters()))
        self.assertTrue(all(torch.equal(value, before[name]) for name, value in model.named_parameters()))
        model.train()
        with self.assertRaises(ValueError):
            per_example_gradient(model, batch, [('a', model.a), ('b', model.b)])

    def test_checkpoint_restores_all_trainables_and_ordered_moments(self):
        model = TinyClassifier()
        lora = [('a', model.a), ('b', model.b)]
        selection = dict(gradient_accumulation_steps=2, warmup_epochs=2, warmup_ratio=0.,
            learning_rate=.01, weight_decay=0., adam_betas=[.9, .999], adam_eps=1e-8, max_grad_norm=100.)
        loader = [dict(input_ids=torch.tensor([[1., 2.]]), labels=torch.tensor([1])),
                  dict(input_ids=torch.tensor([[2., 1.]]), labels=torch.tensor([0]))]
        frozen = model.base.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summaries = warmup_model(model, lora, loader, selection, root, {'fixture': True})
            saved = torch.load(root / 'epoch-1.pt', map_location='cpu', weights_only=True)
            self.assertEqual(summaries[-1]['steps'], 2)
            self.assertEqual(list(saved['trainable_state']), ['a', 'b', 'head_scale'])
            self.assertEqual(saved['lora_names'], ['a', 'b'])
            self.assertTrue(all(not value.is_cuda for value in saved['trainable_state'].values()))
            with torch.no_grad():
                model.a.add_(10)
                model.head_scale.add_(10)
            checkpoint = load_checkpoint(model, lora, root / 'epoch-1.pt', {'fixture': True})
            for name, value in model.named_parameters():
                if value.requires_grad:
                    self.assertTrue(torch.equal(value, checkpoint['trainable_state'][name]))
            self.assertTrue(torch.equal(model.base, frozen))
            with self.assertRaisesRegex(ValueError, 'ordering'):
                load_checkpoint(model, list(reversed(lora)), root / 'epoch-1.pt', {'fixture': True})
            with self.assertRaisesRegex(ValueError, 'provenance'):
                load_checkpoint(model, lora, root / 'epoch-1.pt', {'fixture': False})

    def test_last_partial_accumulation_uses_actual_examples(self):
        class Regression(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.))
            def forward(self, input_ids, labels):
                return types.SimpleNamespace(loss=((self.weight * input_ids - labels) ** 2).mean())
        model = Regression()
        loader = [dict(input_ids=torch.tensor([1.]), labels=torch.tensor([value])) for value in (1., 3., 5.)]
        selection = dict(gradient_accumulation_steps=2, warmup_epochs=1, warmup_ratio=0.,
            learning_rate=.1, weight_decay=0., adam_betas=[0., 0.], adam_eps=1., max_grad_norm=100.)
        with tempfile.TemporaryDirectory() as directory:
            summaries = warmup_model(model, [('weight', model.weight)], loader, selection, Path(directory), {})
            # First mean gradient is -4, giving w=.08. The final singleton gradient
            # is -9.84 and its scheduled LR is .05 (Adam puts epsilon outside sqrt).
            expected = .08 + .05 * 9.84 / 10.84
            self.assertAlmostEqual(model.weight.item(), expected, places=6)
            self.assertAlmostEqual(summaries[0]['mean_learning_rate'], .075)
            saved = torch.load(Path(directory) / 'epoch-1.pt', weights_only=True)
            self.assertAlmostEqual(saved['moments']['weight']['exp_avg'].item(), -9.84, places=5)
            self.assertEqual(summaries[0]['steps'], 2)
            self.assertEqual(summaries[0]['examples'], 3)


if __name__ == '__main__':
    unittest.main()
