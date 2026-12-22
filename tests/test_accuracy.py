"""Acceptance and evidence tests: no torch, network or model needed."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy


def pair():
    return [dict(step=i, loss=100.0, weights_sha256=str(i) * 64,
                 input_sha256="a" * 64, labels_sha256="b" * 64) for i in (0, 1)]


class AccuracyTests(unittest.TestCase):
    def test_threshold_inclusive_both_directions(self):
        npu = pair()
        npu[0]["loss"], npu[1]["loss"] = 99.0, 101.0
        report = accuracy.compare(pair(), npu)
        self.assertTrue(report["passed"])
        self.assertEqual([r["relative_error"] for r in report["checks"]], [0.01, 0.01])
        for step in (0, 1):
            npu = pair()
            npu[step]["loss"] = 101.001
            self.assertFalse(accuracy.compare(pair(), npu)["passed"])

    def test_mismatched_but_valid_digests_fail(self):
        for key in accuracy.DIGESTS:
            npu = pair()
            npu[0][key] = "c" * 64
            if key != "weights_sha256":
                npu[1][key] = npu[0][key]
            result = accuracy.compare(pair(), npu)
            self.assertFalse(result["passed"])
            self.assertEqual(result["checks"][0]["digest_mismatches"], [key])

    def test_malformed_digests_and_changed_probe_rejected(self):
        for key in accuracy.DIGESTS:
            for invalid in ["", None, "z" * 64, "a" * 63, "a" * 65, "A" * 64, "a" * 64 + "\n"]:
                npu = pair()
                npu[0][key] = invalid
                with self.assertRaises(ValueError):
                    accuracy.compare(pair(), npu)
            npu = pair()
            npu[1][key] = npu[0][key] if key == "weights_sha256" else "e" * 64
            with self.assertRaises(ValueError):
                accuracy.compare(pair(), npu)

    def test_reject_invalid_or_missing_values(self):
        for key, value in [("step", False), ("step", 1), ("loss", True), ("loss", "100"),
                           ("loss", float("nan")), ("loss", float("inf")), ("loss", 0), ("loss", -1)]:
            invalid = pair()
            invalid[0][key] = value
            for left, right in [(invalid, pair()), (pair(), invalid)]:
                with self.assertRaises(ValueError):
                    accuracy.compare(left, right)
        for invalid in [[], pair()[:1], pair()[::-1], pair() + pair(), [{}, {}]]:
            with self.assertRaises(ValueError):
                accuracy.compare(pair(), invalid)
        with self.assertRaises(ValueError):
            json.loads('{"loss":1, "loss":2}', object_pairs_hook=accuracy._unique_keys)

    def test_only_legacy_rotary_buffers_can_be_unused(self):
        legacy = [f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(34)]
        accuracy._check_loading_info({"unexpected_keys": legacy})
        accuracy._check_loading_info({"unexpected_keys": []})
        for field in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys"):
            with self.assertRaises(ValueError):
                accuracy._check_loading_info({field: ["model.layers.0.self_attn.q_proj.weight"]})
        with self.assertRaises(ValueError):
            accuracy._check_loading_info({"unexpected_keys": ["model.layers.34.self_attn.rotary_emb.inv_freq"]})

    def test_model_pins_and_tampering(self):
        self.assertEqual(len(accuracy.OFFICIAL), 8)
        for digest in accuracy.OFFICIAL.values():
            self.assertRegex(digest, r"^[a-f0-9]{64}$")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b"reference"
            path = root / "config.json"
            with patch.object(accuracy, "OFFICIAL", {path.name: hashlib.sha256(data).hexdigest()}):
                path.write_bytes(data)
                accuracy._verify_model(root)
                path.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    accuracy._verify_model(root)

    def test_cpu_blocks_torch_npu_without_importing_torch(self):
        with patch.dict(sys.modules), patch.dict(os.environ):
            for name in ("torch", "transformers", "torch_npu"):
                sys.modules.pop(name, None)
            accuracy._cpu_only("cache")
            self.assertEqual(os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"], "0")
            with self.assertRaises(ImportError):
                __import__("torch_npu")
            with self.assertRaises(ImportError):
                __import__("torch_npu.contrib.transfer_to_npu")
            with self.assertRaises(RuntimeError):
                accuracy._cpu_only("cache")

    def test_cli_saves_same_report_and_returns_failure_status(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(accuracy, "_cpu_only"), \
                patch.object(accuracy, "_cpu_records", return_value=pair()):
            src, dst = Path(tmp) / "npu.json", Path(tmp) / "out.json"
            for loss, expected in [(100.5, 0), (102.0, 1), (None, 1)]:
                npu = pair()
                npu[1]["loss"] = loss
                src.write_text(json.dumps(npu), encoding="utf-8")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = accuracy.main(["--npu", str(src), "--output", str(dst), "--updated", "step1.pt"])
                saved = json.loads(dst.read_text(encoding="utf-8"))
                self.assertEqual(json.loads(out.getvalue()), saved)
                self.assertEqual(code, expected)
                self.assertEqual(saved["passed"], expected == 0)
                if loss is not None:
                    self.assertEqual(saved["checks"][1]["npu"]["loss"], loss)


if __name__ == "__main__":
    unittest.main()
