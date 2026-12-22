"""Replicated BF16 training model; FP32 AdamW shard per rank, no custom ops."""
import torch
import torch.distributed as dist
import schedule
from contract import ACCUM, MICRO, SEQ


class Partition:
    def __init__(self, model, bucket_mb: int):
        self.world = dist.get_world_size()
        self.rank = dist.get_rank()
        self.groups = []
        self.master = []
        self.replicas = {}
        params, size = [], 0
        for param in model.parameters():
            if not param.requires_grad or param.dtype != torch.bfloat16 or param.numel() % self.world:
                raise ValueError('expected full-model BF16 parameters divisible by world size')
            if params and (size + param.numel()) * 2 > bucket_mb * 2**20:
                self._add(params)
                params, size = [], 0
            params.append(param)
            size += param.numel()
        self._add(params)
        self.optimizer = torch.optim.AdamW(self.master, lr=1e-5, weight_decay=.01, foreach=False)
        self.pending = {}
        self.stream = None
        self.pipeline = False
        if getattr(schedule, 'GRAD_STREAM', 0) and self.master[0].device.type == 'npu':
            self.stream = torch.npu.Stream()
            self.pipeline = schedule.GRAD_STREAM == 2
            self.head = model.lm_head.weight
            for p in model.parameters():
                if self.pipeline or p.numel() >= 32 * 2**20:
                    p.register_post_accumulate_grad_hook(self._accumulate)

    def begin_micro(self, micro, audit):
        if self.pipeline:
            self.last = micro == ACCUM - 1
            if self.last:
                self.audit = audit
                self.squares = []
                self.ready = set()
                self.next_bucket = len(self.groups) - 1
                self.head_parts = (MICRO * SEQ + schedule.LOSS_CHUNK - 1) // schedule.LOSS_CHUNK

    @torch.no_grad()
    def _accumulate(self, param):
        # Autograd has already produced a dense BF16 gradient. Keep the first buffer
        # and queue further additions in the same order, off the matmul stream.
        incoming, param.grad = param.grad, None
        if param not in self.pending:
            self.pending[param] = incoming
            return
        if self.pipeline and param.numel() < 2**20:
            self.pending[param].add_(incoming)
            if self.last:
                self.stream.wait_stream(torch.npu.current_stream())
        else:
            self.stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(self.stream):
                incoming.record_stream(self.stream)
                self.pending[param].add_(incoming)
        if not self.pipeline or not self.last:
            return
        if param is self.head:
            self.head_parts -= 1
            if self.head_parts:
                return
        self.ready.add(param)
        while self.next_bucket >= 0:
            params = self.groups[self.next_bucket]
            if not self.ready.issuperset(params):
                break
            self._finish(params, self.master[self.next_bucket])
            self.next_bucket -= 1

    def _finish(self, params, master):
        # Each shard receives one gradient per update. No clipping, global
        # normalization, or tied parameters: independent AdamW steps commute.
        self.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.stream):
            parts = [self.pending.pop(p) for p in params]
            for part in parts:
                part.record_stream(self.stream)
            grad = parts[0].view(-1) if len(parts) == 1 else torch.cat([p.view(-1) for p in parts])
            shard = torch.empty_like(master, dtype=grad.dtype)
            dist.reduce_scatter_tensor(shard, grad)
            master.grad = shard.float().div_(self.world)
            if self.audit:
                previous = master.detach().clone()
                norm = master.grad.norm().square()
            self.optimizer.step()
            master.grad = None
            if self.audit:
                self.squares.append(torch.stack([norm, (master - previous).norm().square()]))
            self._gather(params, master)

    @torch.no_grad()
    def _add(self, params):
        self.groups.append(params)
        if len(params) == 1:
            flat = params[0].detach().view(-1)
        else:
            flat = torch.cat([p.view(-1) for p in params])
            # Bind disjoint slices once, before the first forward or gradient hook.
            for p, view in zip(params, flat.split([p.numel() for p in params]), strict=True):
                p.set_(view.view_as(p))
        master = torch.nn.Parameter(flat.chunk(self.world)[self.rank].float())
        self.master.append(master)
        self.replicas[master] = flat

    @torch.no_grad()
    def synchronize(self):
        for params, master in zip(self.groups, self.master, strict=True):
            self._gather(params, master)

    def _gather(self, params, master):
        dist.all_gather_into_tensor(self.replicas[master], master.bfloat16())

    @torch.no_grad()
    def update(self, audit: bool):
        if self.stream is not None:
            torch.npu.current_stream().wait_stream(self.stream)
            if self.pipeline:
                if self.pending or self.next_bucket != -1 or self.head_parts or self.audit != audit:
                    raise RuntimeError('Missing gradient or optimizer bucket')
                if audit:
                    totals = torch.stack(self.squares).sum(0)
                    dist.all_reduce(totals)
                    steps = {int(self.optimizer.state[m]['step'].item()) for m in self.master}
                    if len(steps) != 1:
                        raise RuntimeError('inconsistent optimizer counters')
                    return *totals.sqrt().tolist(), steps.pop()
                return
            for param, total in self.pending.items():
                param.grad = total
            self.pending.clear()
        # Loss is divided by accumulation count before backward. Sum over DP once.
        for params, master in zip(self.groups, self.master, strict=True):
            grad = torch.cat([p.grad.view(-1) for p in params])
            for p in params:
                p.grad = None
            shard = torch.empty_like(master, dtype=grad.dtype)
            dist.reduce_scatter_tensor(shard, grad)
            master.grad = shard.float().div_(self.world)
        if audit:
            previous = [m.detach().clone() for m in self.master]
            grad_sq = torch.stack([m.grad.norm() for m in self.master]).square().sum()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.synchronize()
        if audit:
            delta_sq = torch.stack([(m - old).norm() for m, old in zip(self.master, previous)]).square().sum()
            totals = torch.stack([grad_sq, delta_sq])
            dist.all_reduce(totals)
            steps = {int(self.optimizer.state[m]['step'].item()) for m in self.master}
            if len(steps) != 1:
                raise RuntimeError('inconsistent optimizer counters')
            return *totals.sqrt().tolist(), steps.pop()
