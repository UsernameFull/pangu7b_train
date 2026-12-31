"""Storage-stable, sharded AdamW with bounded direct communication.

FP32 master shards and optimizer.state_dict() keep the original per-parameter
rank layout. Full matrices are gathered into existing parameters after backward.
Optional early gathers target owned gradient slices only after their final
reduce-scatter has completed. Never allocate a second set of model weights.
"""
from collections import deque
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import nn


class ShardedAdamW:
    def __init__(self, model, cfg, *, group=None):
        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.parameters = list(model.parameters())
        self.micro_sync = cfg.get("sync", "step") == "micro"
        self.fp32_reduce = cfg.get("reduce", "bf16") == "fp32"
        self.depth = int(cfg.get("depth", 5))
        self.small_limit = int(cfg.get("pack_small_numel", 65536))
        self.early_limit = int(cfg.get("micro_reduce_numel", 0))
        self.bucket = int(float(cfg.get("update_mib", 192)) * (1 << 20))
        self.overlap = bool(cfg.get("overlap_updates", True))
        self.prefetch_limit = int(float(cfg.get("prefetch_mib", 0)) * (1 << 20))
        self.rs_limit = int(float(cfg.get("rs_inflight_mib", 2048)) * (1 << 20))
        self.ag_limit = int(float(cfg.get("ag_inflight_mib", 384)) * (1 << 20))
        if min(self.rs_limit, self.ag_limit) <= 0 or self.prefetch_limit < 0:
            raise ValueError("Invalid communication byte budget")
        if self.prefetch_limit and (not self.overlap or self.micro_sync):
            raise ValueError("Gradient reuse requires sync=step and overlap_updates=true")
        if self.depth < 1 or self.bucket <= 0 or min(self.small_limit, self.early_limit) < 0:
            raise ValueError("Invalid depth, update_mib or communication threshold")
        if self.early_limit and self.early_limit <= self.small_limit:
            raise ValueError("micro_reduce_numel must exceed pack_small_numel")
        if not self.parameters:
            raise ValueError("Empty model")
        device, dtype = self.parameters[0].device, self.parameters[0].dtype
        self.handles, self.master, self.small = [], [], []
        self.big, self.early = [], set()
        self.pending, self.gathers = deque(), deque()
        self.ready = []
        self.rs_bytes = self.ag_bytes = 0
        self.grads = self.completed = self.ready_bytes = 0
        self.active = self._open = self._last = False
        self._stream = None
        self.acc_stream = torch.npu.Stream(device=device)
        self.acc = {}
        if self.micro_sync or self.early_limit:
            raise ValueError("Side stream accumulation needs step sync")
        if self.overlap and device.type == "npu" and cfg.get("update_stream", False):
            self._stream = torch.npu.Stream(device=device)
        for i, p in enumerate(self.parameters):
            if (not p.requires_grad or not p.is_contiguous() or p.numel() % self.world
                    or not p.numel() or (p.device, p.dtype) != (device, dtype)):
                raise ValueError(f"Unshardable parameter {p.shape}")
            shard = p.detach().view(self.world, -1)[self.rank]
            self.master.append(nn.Parameter(shard.to(torch.float32, copy=True)))
            if p.numel() <= self.small_limit:
                self.small.append(i)
            else:
                self.big.append(i)
                early = bool(self.early_limit and p.numel() >= self.early_limit)
                if early:
                    self.early.add(i)

                def hook(param, i=i, early=early):
                    if self._open and not self.active:
                        grad = param.grad
                        param.grad = None
                        if self._micro == 0:
                            self.acc[i] = grad
                        else:
                            self.acc_stream.wait_stream(torch.npu.current_stream())
                            with torch.npu.stream(self.acc_stream):
                                self.acc[i].add_(grad)
                                grad.record_stream(self.acc_stream)
                        return
                    if self._open and (self.active or early):
                        if i in self._seen:
                            raise RuntimeError("Duplicate gradient in one backward")
                        self._seen.add(i)
                        self._enqueue((i,), param.grad.contiguous().view(-1))

                self.handles.append(p.register_post_accumulate_grad_hook(hook))
        self.small_sizes = [self.master[i].numel() for i in self.small]
        # Explicitly own these accumulation buffers instead of overwriting an
        # arbitrary autograd gradient, which could alias another live tensor.
        sizes, total = {}, 0
        for i in reversed(self.big):
            n = self.parameters[i].numel()
            if i not in self.early and (total + n) * self.parameters[i].element_size() <= self.prefetch_limit:
                sizes[i] = n
                total += n
        self.pool = self.parameters[0].new_empty(total) if total else None
        self.slots = (dict(zip(sizes, self.pool.split(list(sizes.values()))))
                      if self.pool is not None else {})
        self.optim = torch.optim.AdamW(self.master, lr=1e-5, betas=(0.9, 0.999),
                                       weight_decay=0.1, eps=1e-8, fused=device.type == "npu")

    def _updates(self):
        return torch.npu.stream(self._stream) if self._stream is not None else nullcontext()

    def begin(self):
        if self._open or self.pending or self.gathers or self.ready or self.ag_bytes or self.rs_bytes:
            raise RuntimeError("Previous update did not finish")
        if any(p.grad is not None for p in self.parameters):
            raise RuntimeError("Stale model gradients")
        self.optim.zero_grad(set_to_none=True)
        self.grads = self._micro = 0
        self._done = set()
        self._prefetched = set()
        self._versions = [p._version for p in self.parameters]
        if self.pool is not None:
            self.pool.zero_()
            for i, slot in self.slots.items():
                self.parameters[i].grad = slot.view_as(self.parameters[i])
        self._last = False
        self._open = True
        if self._stream is not None:
            self._stream.wait_stream(torch.npu.current_stream())

    def backward(self, loss, last):
        if not self._open or self._last:
            raise RuntimeError("Expected begin() or step()")
        self._last = bool(last)
        if self._last and self._micro:
            # Rejoin before the last backward, so RS sees the exact ordered sum.
            torch.npu.current_stream().wait_stream(self.acc_stream)
            for i in self.big:
                self.parameters[i].grad = self.acc.pop(i)
        self.active = self.micro_sync or self._last
        self._seen = set()
        try:
            loss.backward()
            if len(self._seen) != (len(self.big) if self.active else len(self.early)):
                raise RuntimeError("Missing matrix gradient")
            if self.active and self.small:
                # Rank-major packing preserves each vector's contiguous local shard.
                if any(self.parameters[i].grad is None for i in self.small):
                    raise RuntimeError("Missing packed gradient")
                pieces = [self.parameters[i].grad.reshape(self.world, -1) for i in self.small]
                self._enqueue(self.small, torch.cat(pieces, dim=1).view(-1))
            with self._updates():
                while self.pending:
                    self._consume()
            self._micro += 1
        finally:
            self.active = False

    @torch.no_grad()
    def _enqueue(self, indices, full):
        element_size = 4 if self.fp32_reduce else full.element_size()
        size = (full.numel() + full.numel() // self.world) * element_size
        if self.pending and (len(self.pending) >= self.depth or self.rs_bytes + size > self.rs_limit):
            with self._updates():
                while self.pending and (len(self.pending) >= self.depth or self.rs_bytes + size > self.rs_limit):
                    self._consume()
        if self.fp32_reduce:
            full = full.float()
        reduced = full.new_empty(full.numel() // self.world)
        work = dist.reduce_scatter_tensor(reduced, full, group=self.group, async_op=True)
        for i in indices:
            self.parameters[i].grad = None
        self.grads += len(indices)
        self.rs_bytes += size
        self.pending.append((work, full, reduced, indices, size))

    @torch.no_grad()
    def _consume(self):
        work, full, reduced, indices, size = self.pending.popleft()
        work.wait()
        self.rs_bytes -= size
        if self._stream is not None:
            full.record_stream(self._stream)
            reduced.record_stream(self._stream)
        packed = indices is self.small
        pieces = reduced.float().split(self.small_sizes) if packed else (reduced,)
        for i, part in zip(indices, pieces):
            dest = self.master[i]
            if dest.grad is None:
                dest.grad = part.float()
            else:
                dest.grad.add_(part)
        if self.overlap and self._last and not packed:
            i = indices[0]
            self.ready.append(i)
            self.ready_bytes += full.numel() * self.parameters[i].element_size()
            if self.ready_bytes >= self.bucket:
                self._update_ready()

    @torch.no_grad()
    def _adam(self, indices):
        if not indices:
            return
        params = [self.master[i] for i in indices]
        if any(i in self._done or p.grad is None for i, p in zip(indices, params)):
            raise RuntimeError("Missing or repeated parameter update")
        torch._foreach_mul_([p.grad for p in params], 1.0 / self.world)
        # Preserve a single optimizer and its original parameter order between
        # calls so existing rank-local checkpoints keep exactly the same keys.
        pg = self.optim.param_groups[0]
        original = pg["params"]
        try:
            pg["params"] = params
            self.optim.step()
            self.optim.zero_grad(set_to_none=True)
        finally:
            pg["params"] = original
        self._done.update(indices)

    def _gather(self, indices, *, stage=False):
        packed = indices is self.small
        p = self.parameters[indices[0]]
        n = sum(self.small_sizes) if packed else self.master[indices[0]].numel()
        size = n * p.element_size()
        while self.gathers and (len(self.gathers) >= self.depth or self.ag_bytes + size > self.ag_limit):
            self._finish_gather()
        if packed:
            local = torch.cat([self.master[i].detach() for i in indices]).to(p.dtype)
            out = p.new_empty(self.world * local.numel())
        else:
            # Inputs always live in distinct local storage. HCCL never sees
            # overlapping all-gather inputs/outputs or a strided destination.
            local = self.master[indices[0]].detach().to(p.dtype, copy=True)
            out = self.slots[indices[0]] if stage else p.detach().view(-1)
        op = dist.all_gather_into_tensor(out, local, group=self.group, async_op=True)
        self.ag_bytes += size
        self.gathers.append((op, local, out, packed, size))

    def _finish_gather(self):
        op, local, out, packed, size = self.gathers.popleft()
        op.wait()
        self.ag_bytes -= size
        if packed:
            pieces = out.view(self.world, -1).split(self.small_sizes, dim=1)
            dst = [self.parameters[i].view(self.world, -1) for i in self.small]
            torch._foreach_copy_(dst, list(pieces))

    def _update_ready(self):
        self._adam(self.ready)
        for i in self.ready:
            if i in self.slots:
                # _consume already waited for the last RS reading this slot.
                self._gather((i,), stage=True)
                self._prefetched.add(i)
        self.ready.clear()
        self.ready_bytes = 0

    def _tail(self):
        # Launch direct all-gathers first so the unfinished update buckets can
        # execute in parallel with their predecessors' HCCL traffic.
        for i in self.big:
            if i in self._done and i not in self._prefetched:
                self._gather((i,))
        if self.small:
            self._adam(self.small)
            self._gather(self.small)
        bucket, size = [], 0
        for i in self.big:
            if i in self._done:
                continue
            bucket.append(i)
            size += self.parameters[i].numel() * self.parameters[i].element_size()
            if size >= self.bucket:
                self._adam(bucket)
                for j in bucket:
                    self._gather((j,))
                bucket, size = [], 0
        if bucket:
            self._adam(bucket)
            for i in bucket:
                self._gather((i,))
        while self.gathers:
            self._finish_gather()
        for i in self._prefetched:
            self.parameters[i].copy_(self.slots[i].view_as(self.parameters[i]))

    @torch.no_grad()
    def step(self, accumulation):
        n = len(self.master)
        per_micro = n if self.micro_sync else len(self.early)
        expected = n + (accumulation - 1) * per_micro
        if (not self._open or not self._last or self._micro != accumulation
                or self.pending or self.grads != expected):
            raise RuntimeError(f"Invalid accumulation or gradient count {self.grads} != {expected}")
        if any(p._version != v for p, v in zip(self.parameters, self._versions)):
            raise RuntimeError("Weights modified before completion of backward")
        self.ready.clear()
        self.ready_bytes = 0
        if self._stream is not None:
            # The caller has closed the weight cache and enqueued all backward
            # reads on the compute stream. Direct writes must follow those reads.
            self._stream.wait_stream(torch.npu.current_stream())
        with self._updates():
            self._tail()
        if self._stream is not None:
            torch.npu.current_stream().wait_stream(self._stream)
        if len(self._done) != n:
            raise RuntimeError("Incomplete optimizer step")
        # Some process groups write the detached output outside the dispatcher.
        # Existing aliases and version-keyed precision caches must see the update.
        for p, v in zip(self.parameters, self._versions):
            if p._version == v:
                torch.autograd.graph.increment_version(p)
        self.completed += 1
        self._open = False

    def audit(self):
        if self._open:
            raise RuntimeError("Cannot audit a partial step")
        states = [self.optim.state[p] for p in self.master]
        steps = [int(s["step"]) for s in states]
        if max(steps) != min(steps) or min(steps) != self.completed:
            raise RuntimeError("Incomplete AdamW update")
        return dict(updates=min(steps), max_updates=max(steps), parameters=len(self.parameters),
                    elements=sum(p.numel() for p in self.parameters),
                    optimizer_elements=sum(s["exp_avg"].numel() for s in states))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
