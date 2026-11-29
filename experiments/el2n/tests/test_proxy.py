from importlib.util import find_spec
from tempfile import TemporaryDirectory
import unittest

from experiments.el2n.run import select
from experiments.el2n.scoring import score_train


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "transformers", "datasets")),
                     "CPU training check needs the ML dependencies")
class ProxyTest(unittest.TestCase):
    def test_tiny_checkpoint_scores_every_id_after_training(self):
        from datasets import Dataset
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import (ModernBertConfig, ModernBertForSequenceClassification,
                                  PreTrainedTokenizerFast)

        with TemporaryDirectory() as tmp:
            vocab = {"[PAD]": 0, "[UNK]": 1, "good": 2, "bad": 3, "[CLS]": 4, "[SEP]": 5}
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
                pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
            )
            tokenizer.save_pretrained(tmp)
            model_config = ModernBertConfig(
                vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                num_hidden_layers=2, num_attention_heads=2, pad_token_id=0,
                bos_token_id=4, cls_token_id=4, eos_token_id=5, sep_token_id=5,
            )
            ModernBertForSequenceClassification(model_config).save_pretrained(tmp)
            config = {"model": tmp, "revision": "local", "epochs": 1, "batch_size": 2,
                      "max_length": 8, "learning_rate": 2e-5, "weight_decay": 0.01}
            ids = [91, 8, 32]
            train = Dataset.from_dict({"idx": ids, "sentence": ["good", "bad", "good"],
                                       "label": [1, 0, 0]})
            timings = {}
            scores = score_train(train, config, seed=42, device="cpu", timings=timings)
            self.assertEqual(set(scores), set(ids))
            self.assertEqual(set(timings), {"model_load_s", "proxy_train_s", "inference_s"})
            self.assertTrue(all(duration >= 0 for duration in timings.values()))
            # Same input with opposite gold labels gives complementary binary errors.
            self.assertAlmostEqual(scores[91] + scores[32], 2**0.5, places=5)
            ensemble = {"fraction": 0.5, "el2n": config | {"proxy_seeds": [42, 43]}}
            report = select(train, "el2n", ensemble, 99, device="cpu")
            self.assertEqual([run["seed"] for run in report["proxy_runs"]], [42, 43])
            self.assertEqual(len(report["selected_ids"]), 1)
            self.assertIn(report["selected_ids"][0], ids)
