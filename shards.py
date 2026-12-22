"""Single-host rank-local AdamW restart at update 2. PyTorch only needed at runtime."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from torch.optim import AdamW

STEP = 2
CONSUMED = 128
RESERVE = 30 << 30


def _json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _header(world: int, identity: dict) -> dict:
    if not isinstance(identity, dict) or not identity:
        raise ValueError("checkpoint identity must be a nonempty JSON object")
    return dict(version=1, world_size=world, step=STEP, consumed_samples=CONSUMED,
                identity_sha256=hashlib.sha256(_json(identity)).hexdigest())


def _name(rank: int) -> str:
    return f"rank-{rank:05d}.pt"


def _validate_manifest(manifest: dict, expected: dict) -> None:
    records = manifest.get("shards")
    if _json(manifest) != _json({**expected, "shards": records}):
        raise ValueError("checkpoint identity, step, data cursor, version or world size mismatch")
    if not isinstance(records, list) or len(records) != expected["world_size"]:
        raise ValueError("missing or extra checkpoint shards")
    for rank, row in enumerate(records):
        if (not isinstance(row, dict) or row.get("file") != _name(rank)
                or type(row.get("rank")) is not int or row["rank"] != rank
                or type(row.get("bytes")) is not int or row["bytes"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256")))):
            raise ValueError(f"invalid shard metadata for rank {rank}")


def _phase(dist, label, action) -> list:
    """Gather only metadata and errors; never let a local exception skip the collective."""
    try:
        item = (None, action())
    except Exception as exc:
        item = (f"{type(exc).__name__}: {exc}"[:1024], None)
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, item)
    failures = [f"rank {i}: {err}" for i, (err, _) in enumerate(rows) if err]
    if failures:
        raise RuntimeError(f"checkpoint {label} failed: " + "; ".join(failures))
    return [value for _, value in rows]


def _write_once(path: Path, writer) -> None:
    # Atomically publish a flushed inode without replacing an existing checkpoint.
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            writer(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _fsync_dir(root: Path) -> None:
    if os.name == "posix":
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _record(path: Path, rank: int) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(rank=rank, file=path.name, bytes=path.stat().st_size, sha256=digest)


def _read_verified(root: Path, record: dict, reader):
    path = root / _name(record["rank"])
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or unsafe checkpoint shard {path.name}")
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size != record["bytes"]:
            raise ValueError(f"size mismatch for {path.name}")
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"SHA256 mismatch for {path.name}")
        stream.seek(0)
        return reader(stream)


def _reserve(root: Path, estimates: list[int]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name in ["manifest.json", *map(_name, range(len(estimates)))]:
        if os.path.lexists(root / name):
            raise FileExistsError(f"refusing to overwrite {root / name}; use a fresh job directory")
    required = sum(estimates) + RESERVE
    free = shutil.disk_usage(root).free
    if free < required:
        raise OSError(f"need {required} bytes including 30 GiB reserve; only {free} free")


def _layout(master, optimizer) -> dict:
    import torch

    params = [p for group in optimizer.param_groups for p in group["params"]]
    if (not master or len(master) != len(params) or len(set(map(id, master))) != len(master)
            or any(p is not m for p, m in zip(params, master))):
        raise ValueError("master list must match AdamW parameter order without duplicates")
    if any(m.dtype != torch.float32 for m in master):
        raise ValueError("expected FP32 master shards")
    return optimizer.state_dict()


def _check_steps(state: dict, count: int) -> None:
    if set(state) != set(range(count)):
        raise ValueError("missing or extra AdamW parameter state")
    for index, entry in state.items():
        step = entry["step"]
        value = step.item() if hasattr(step, "item") else step
        if value != STEP:
            raise ValueError(f"AdamW parameter {index}: step must be {STEP}, got {value}")


def _validate_payload(payload, header, rank, master, current) -> None:
    import torch

    if _json(payload["header"]) != _json({**header, "rank": rank}):
        raise ValueError("shard header mismatch")
    saved = payload["optimizer"]
    if _json(saved["param_groups"]) != _json(current["param_groups"]):
        raise ValueError("AdamW parameter groups or settings differ")
    if len(payload["master"]) != len(master):
        raise ValueError("master parameter count mismatch")
    _check_steps(saved["state"], len(master))
    for group in saved["param_groups"]:
        keys = ["exp_avg", "exp_avg_sq"]
        if group.get("amsgrad"):
            keys.append("max_exp_avg_sq")
        for i in group["params"]:
            state = saved["state"][i]
            tensors = {"master": payload["master"][i], **{k: state[k] for k in keys}}
            for key, tensor in tensors.items():
                if tensor.dtype != torch.float32 or tensor.shape != master[i].shape:
                    raise ValueError(f"{key}[{i}] FP32 shape/dtype mismatch")
                # Bound the temporary needed to inspect multi-GiB CPU buffers.
                for part in tensor.view(-1).split(8 << 20):
                    if not torch.isfinite(part).all().item():
                        raise ValueError(f"non-finite {key}[{i}]")
    random.Random(0).setstate(payload["python_rng"])
    torch.Generator(device="cpu").set_state(payload["cpu_rng"])
    npu_state = payload["npu_rng"]
    if npu_state.dtype != torch.uint8 or npu_state.shape != torch.npu.get_rng_state().shape:
        raise ValueError("invalid NPU RNG state")


def save(root: Path, master: list[Tensor], optimizer: AdamW, identity: dict) -> None:
    """Publish the manifest last. All ranks use a shared path and JSON identity."""
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()

    def estimate():
        current = _layout(master, optimizer)
        _check_steps(current["state"], len(master))
        total = sum(m.nbytes for m in master)
        total += sum(v.nbytes for state in current["state"].values()
                     for v in state.values() if torch.is_tensor(v))
        return _header(world, identity), total + (16 << 20) + 4096 * len(master)

    estimates = _phase(dist, "preflight", estimate)
    header = estimates[0][0]
    if any(h != header for h, _ in estimates):
        raise ValueError("inconsistent checkpoint identity across ranks")
    _phase(dist, "space", lambda: _reserve(root, [size for _, size in estimates]) if rank == 0 else None)

    def write_local():
        def cpu(v):
            # Compact views so torch.save never serializes another shard's backing storage.
            return v.detach().to("cpu", copy=True).contiguous() if torch.is_tensor(v) else v

        current = optimizer.state_dict()
        states = {i: {k: cpu(v) for k, v in state.items()} for i, state in current["state"].items()}
        payload = dict(header={**header, "rank": rank}, master=[cpu(m) for m in master],
                       optimizer={**current, "state": states}, python_rng=random.getstate(),
                       cpu_rng=torch.get_rng_state(), npu_rng=torch.npu.get_rng_state().cpu())
        _validate_payload(payload, header, rank, master, current)
        path = root / _name(rank)
        _write_once(path, lambda stream: torch.save(payload, stream))
        return _record(path, rank)

    records = _phase(dist, "save shard", write_local)

    def publish():
        if rank == 0:
            manifest = {**header, "shards": records}
            _validate_manifest(manifest, header)
            _fsync_dir(root)
            _write_once(root / "manifest.json", lambda stream: stream.write(_json(manifest)))
            _fsync_dir(root)

    _phase(dist, "publish manifest", publish)


def restore(root: Path, master: list[Tensor], optimizer: AdamW, identity: dict) -> int:
    """Validate all ranks before any mutation. Caller must refresh BF16 replicas."""
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(), dist.get_world_size()
    payload = None

    def read_local():
        nonlocal payload
        header = _header(world, identity)
        manifest = json.loads((root / "manifest.json").read_bytes())
        _validate_manifest(manifest, header)
        payload = _read_verified(root, manifest["shards"][rank], lambda stream: torch.load(
            stream, weights_only=True, map_location="cpu"))
        _validate_payload(payload, header, rank, master, _layout(master, optimizer))
        return hashlib.sha256(_json(manifest)).hexdigest()

    digests = _phase(dist, "verify shard", read_local)
    if len(set(digests)) != 1:
        raise ValueError("ranks read different checkpoint manifests")

    def apply_local():
        with torch.no_grad():
            for target, value in zip(master, payload["master"], strict=True):
                target.copy_(value)
        optimizer.load_state_dict(payload["optimizer"])
        _check_steps(optimizer.state_dict()["state"], len(master))
        random.setstate(payload["python_rng"])
        torch.set_rng_state(payload["cpu_rng"])
        torch.npu.set_rng_state(payload["npu_rng"])
        torch.npu.synchronize()

    _phase(dist, "apply shard", apply_local)
    return STEP
