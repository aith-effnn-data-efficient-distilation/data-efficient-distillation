import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from methods.facility_proxy import load_proxy, schedule
from scripts.build_facility_proxy_notebook import DESTINATION, ROOT, build_facility_proxy


class FacilityProxyTests(unittest.TestCase):
    def test_proxy_loads_pretrained_prefix(self):
        from transformers import ModernBertConfig, ModernBertModel

        full = ModernBertModel(ModernBertConfig(vocab_size=12, hidden_size=24, intermediate_size=48,
                              num_attention_heads=3, num_hidden_layers=7, max_position_embeddings=128,
                              pad_token_id=0, cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3))
        with TemporaryDirectory() as tmp:
            full.save_pretrained(Path(tmp))
            proxy = load_proxy(tmp, 6)
            self.assertEqual(proxy.config.num_hidden_layers, 6)
            self.assertEqual(proxy.config.layer_types, full.config.layer_types[:6])
            full_weights = full.state_dict()
            for name, weight in proxy.state_dict().items():
                torch.testing.assert_close(weight, full_weights[name], atol=0, rtol=0)

    def test_packaged_notebook_keeps_the_facility_protocol(self):
        book = json.loads(DESTINATION.read_text(encoding="utf-8"))
        payload = ast.literal_eval(ast.parse("".join(book["cells"][1]["source"])).body[2].value)
        report = json.loads((ROOT / "results/facility-proxy/full/run.json").read_text())
        self.assertEqual(hashlib.sha256(payload["selection_followup.py"].encode()).hexdigest(),
                         report["training_runner_sha256"])
        book = build_facility_proxy()
        config, runtime = [ast.parse("".join(cell["source"])) for cell in book["cells"]]
        cfg = ast.literal_eval(config.body[0].value)
        old = json.loads((ROOT / "results/facility-location/full/run.json").read_text())["config"]
        self.assertEqual({k: v for k, v in cfg.items() if k != "proxy_layers"}, old)
        self.assertEqual(cfg["proxy_layers"], 6)
        self.assertEqual(schedule(cfg), [
            ("smoke", 42, ["random", "facility", "facility-proxy"]),
            ("full", 42, ["random", "facility", "facility-proxy"]),
            ("full", 43, ["facility", "facility-proxy", "random"]),
            ("full", 44, ["facility-proxy", "random", "facility"]),
        ])
        embedded = ast.literal_eval(runtime.body[2].value)
        self.assertIn("facility_location.py", embedded)
