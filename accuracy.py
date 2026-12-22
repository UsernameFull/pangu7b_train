"""Compare the held-out 4K block at initialization and after one optimizer step.

Only npu_record() is called by the trainer. Run the CPU CLI in a fresh process:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python accuracy.py --npu npu.json \
    --updated step1.pt --output accuracy.json
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

LENGTH = 4096
VOCAB = 153376
LIMIT = 0.01
DIGESTS = ("weights_sha256", "input_sha256", "labels_sha256")

# ModelScope FreedomIntelligence/openPangu-Embedded-7B, revision cbe90ea6.
# Check the local implementation *before* allowing Transformers to import it.
OFFICIAL = {
    "config.json": "8e300541888d68a6148d18720fa6b2df48f71e2e1606026d55b30af6dcb2ba37",
    "configuration_openpangu_dense.py": "7694a0e7b59d7ec2eeebc2fd058f02fe4dc4464b27f82839fc9f425a88555a3a",
    "modeling_openpangu_dense.py": "d7b6250c93838a8017ac6a55e18cf1dc8ea0d187fff026255bd43c3e468b1b2d",
    "model.safetensors.index.json": "9bf645e8399be6d99000eae64bd172b5c457d6d2c44d2257b47eb97a3c41aeda",
    "model-00001-of-00004.safetensors": "2aae256964b995a9416935d2aeb32cb9028f413a8e9bc2030dbe00e02b38ffec",
    "model-00002-of-00004.safetensors": "6b0c4bcd085187fc8a1e1aeeec59afac21c876ba9b47e275e87b8ce56e058fec",
    "model-00003-of-00004.safetensors": "511d39bdc8d619627aa701820c141afa1c3a1139450e2d2d6892004bc7b61721",
    "model-00004-of-00004.safetensors": "52ae62d754a63d2fcd8d1f40be1332dd161a2105ff7c43622328ef3800d4d891",
}


def _verify_model(path: Path) -> None:
    if (path / "model.safetensors").exists():
        raise ValueError("Unexpected single-file checkpoint shadows the audited shards")
    for name, expected in OFFICIAL.items():
        with (path / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Official model SHA256 mismatch: {name}")


def _weight_digest(state_dict, *, fp32_reference=False) -> str:
    """Hash logical names, shapes and exact BF16 bits, not torch.save metadata."""
    import torch

    if not state_dict or sys.byteorder != "little":
        raise ValueError("Need a complete state dict on a little-endian host")
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name].detach().cpu().contiguous()
        if fp32_reference:
            bf16 = value.bfloat16()
            if value.dtype != torch.float32 or not torch.equal(value, bf16.float()):
                raise ValueError(f"CPU parameter is not an exact BF16 expansion: {name}")
            value = bf16
        if value.dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 compute weights: {name}")
        digest.update(json.dumps([name, list(value.shape), "bf16"]).encode() + b"\n")
        digest.update(memoryview(value.view(torch.uint8).numpy()))
    return digest.hexdigest()


def _tokens_digest(tensor) -> str:
    import torch

    if tuple(tensor.shape) not in ((LENGTH,), (1, LENGTH)) or tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one 4096-token integer vector")
    ids = tensor.detach().cpu().long().reshape(-1).contiguous()
    if ids.min().item() < 0 or ids.max().item() >= VOCAB:
        raise ValueError("Invalid token ID")
    return hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def npu_record(step, loss, input_ids, labels, state_dict) -> dict:
    """Rank zero: call with actual probe tensors and full BF16 HF state, outside timing."""
    record = {
        "step": step,
        "loss": loss.item() if hasattr(loss, "item") else loss,
        "input_sha256": _tokens_digest(input_ids),
        "labels_sha256": _tokens_digest(labels),
        "weights_sha256": _weight_digest(state_dict),
    }
    _validate_record(record, step)
    return record


def _validate_record(record: dict, step: int) -> None:
    if not isinstance(record, dict) or set(record) != {"step", "loss", *DIGESTS}:
        raise ValueError("Missing or unexpected probe fields")
    if type(record["step"]) is not int or record["step"] not in (0, 1) or record["step"] != step:
        raise ValueError("Expected probes in order: step 0, step 1")
    value = record["loss"]
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Loss must be finite and positive at step {step}: {value!r}")
    for key in DIGESTS:
        if not isinstance(record[key], str) or not re.fullmatch("[0-9a-f]{64}", record[key]):
            raise ValueError(f"Invalid {key} at step {step}")


def _validate_pair(records: list[dict]) -> None:
    if not isinstance(records, list) or len(records) != 2:
        raise ValueError("Exactly two probes required")
    for step, row in enumerate(records):
        _validate_record(row, step)
    if records[0]["weights_sha256"] == records[1]["weights_sha256"]:
        raise ValueError("Step 1 has unchanged BF16 weights")
    for key in ("input_sha256", "labels_sha256"):
        if records[0][key] != records[1][key]:
            raise ValueError(f"Changed held-out block: {key}")


def compare(cpu: list[dict], npu: list[dict]) -> dict:
    _validate_pair(cpu)
    _validate_pair(npu)
    checks = []
    for ref, actual in zip(cpu, npu, strict=True):
        mismatches = [k for k in DIGESTS if ref[k] != actual[k]]
        error = abs(actual["loss"] - ref["loss"]) / abs(ref["loss"])
        checks.append({"step": ref["step"], "cpu": ref, "npu": actual,
                       "digest_mismatches": mismatches, "relative_error": error,
                       "passed": not mismatches and error <= LIMIT})
    return {"passed": all(row["passed"] for row in checks), "checks": checks,
            "relative_error_limit": LIMIT, "valid_tokens_per_probe": LENGTH,
            "vocab_size": VOCAB, "reference": "CPU FP32 eager, full-vocabulary mean CE"}


def _cpu_only(module_cache: str) -> None:
    # The official model imports transfer_to_npu inside a try/except ImportError.
    # Disable backend autoload AND the direct import. Never run this in the trainer.
    if "torch" in sys.modules or "transformers" in sys.modules or "torch_npu" in sys.modules:
        raise RuntimeError("CPU reference requires a fresh Python interpreter")
    os.environ.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", HF_HUB_OFFLINE="1",
                      HF_MODULES_CACHE=module_cache, CUDA_VISIBLE_DEVICES="")
    sys.modules["torch_npu"] = None


def _check_loading_info(info: dict) -> None:
    # The audited shards include old per-layer RoPE buffers. The official model
    # derives a single nonpersistent FP32 buffer from its config instead.
    legacy = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(34)}
    if (set(info.get("unexpected_keys", [])) - legacy or
            any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs"))):
        raise ValueError(f"Incomplete original checkpoint: {info}")


def _cpu_records(model_path: Path, tokens_path: Path, updated: Path) -> list[dict]:
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    if transformers.__version__ != "4.53.2":
        raise RuntimeError(f"Expected transformers 4.53.2, got {transformers.__version__}")
    tokens = np.load(tokens_path, mmap_mode="r", allow_pickle=False)
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu" or len(tokens) < LENGTH + 1:
        raise ValueError("Need a flat integer stream of at least 4097 tokens")
    block = torch.tensor(tokens[:LENGTH + 1].astype(np.int64), device="cpu")
    x, y = block[:-1].unsqueeze(0), block[1:].unsqueeze(0)
    inputs = {"input_sha256": _tokens_digest(x), "labels_sha256": _tokens_digest(y)}
    _verify_model(model_path)
    model, info = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=True,
        use_safetensors=True, torch_dtype=torch.float32, attn_implementation="eager",
        output_loading_info=True,
    )
    _check_loading_info(info)
    if len(model.state_dict()) != 445:
        raise ValueError("Expected the 445 official computation weights")
    if (model.config._attn_implementation != "eager" or len(model.model.layers) != 34
            or any(p.device.type != "cpu" for p in model.parameters())):
        raise RuntimeError("Expected all 34 layers on CPU, eager attention")
    model.eval()
    records = []
    with torch.inference_mode():
        for step in (0, 1):
            if step:
                state = torch.load(updated, map_location="cpu", weights_only=True, mmap=True)
                if not isinstance(state, dict) or any(t.dtype != torch.bfloat16 for t in state.values()):
                    raise ValueError("Step 1 must be a flat BF16 HF state dict")
                model.load_state_dict(state, strict=True)
                del state
            digest = _weight_digest(model.state_dict(), fp32_reference=True)
            # Already next-token labels: passing labels= to HF would shift twice.
            logits = model(input_ids=x, use_cache=False, return_dict=True).logits
            if logits.shape != (1, LENGTH, VOCAB) or logits.dtype != torch.float32 or logits.device.type != "cpu":
                raise ValueError("Expected full-vocabulary CPU FP32 logits")
            loss = torch.nn.functional.cross_entropy(logits[0], y[0], reduction="mean").item()
            del logits
            records.append({"step": step, "loss": loss, "weights_sha256": digest, **inputs})
            _validate_record(records[-1], step)
    return records


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key in NPU evidence")
    return obj


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/work/model"))
    parser.add_argument("--tokens", type=Path, default=Path("/work/data/tokens.npy"))
    for field in ("npu", "updated", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve() in {p.resolve() for p in (args.npu, args.updated, args.tokens)}:
        parser.error("Output must not overwrite input evidence")
    try:
        npu = json.loads(args.npu.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        _validate_pair(npu)
        with tempfile.TemporaryDirectory(prefix="pangu-cpu-") as cache:
            _cpu_only(cache)
            cpu = _cpu_records(args.model, args.tokens, args.updated)
        report = compare(cpu, npu)
        report.update(transformers="4.53.2", model_files_sha256=OFFICIAL)
    except (ValueError, OSError, ImportError, RuntimeError, TypeError, AttributeError, OverflowError) as exc:
        report = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    print(text, flush=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
