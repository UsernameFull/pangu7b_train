"""Replicated openPangu decoder. The caller owns the head loss and sharded optimizer."""

from collections import defaultdict
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from precision import linear


def _rotary_tables(length, dim, theta, device, dtype):
    # Compute phases once in FP32. Pair i with i + dim/2, as in GPT-NeoX.
    freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    phase = torch.outer(torch.arange(length, dtype=torch.float32), freq)
    phase = torch.cat((phase, phase), dim=-1)[None, :, None, :]
    return (phase.cos().to(device=device, dtype=dtype),
            phase.sin().to(device=device, dtype=dtype))


def _rotate(x, cos, sin, ops):
    if ops is not None:
        return ops.npu_rotary_mul(x.contiguous(), cos, sin)
    lo, hi = x.chunk(2, -1)
    return x * cos + torch.cat((-hi, lo), dim=-1) * sin


class _FixedRotary(torch.autograd.Function):
    """The transpose of half-split RoPE uses the same kernel with negated sine."""
    @staticmethod
    def forward(ctx, x, cos, sin, minus_sin, ops):
        # The phases are model buffers, not learnable. Do not retain x for dcos/dsin.
        ctx.save_for_backward(cos, minus_sin)
        ctx.ops = ops
        return _rotate(x, cos, sin, ops)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        cos, minus_sin = ctx.saved_tensors
        return _rotate(dy, cos, minus_sin, ctx.ops), None, None, None, None


def _rms_vjp(dy, x, gamma, rstd):
    """Reference derivative for CPU tests. x and rstd already come from forward."""
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    z = x.to(acc) * rstd
    dz = (dy * gamma).to(acc)
    dx = (dz - z * (dz * z).mean(-1, keepdim=True)) * rstd
    dgamma = (dy * z.to(dy.dtype)).sum(tuple(range(x.ndim - 1)), dtype=acc)
    return dx.to(x.dtype), dgamma.to(gamma.dtype)


class _AddRMS(torch.autograd.Function):
    """Fused AddRMS forward, explicit input and skip-path gradients."""
    @staticmethod
    def forward(ctx, residual, branch, gamma, eps, ops):
        ctx.set_materialize_grads(False)
        ctx.ops = ops
        if ops is None:
            x = residual + branch
            z = x.double() if x.dtype == torch.float64 else x.float()
            rstd = torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
            y = (z * rstd).to(x.dtype) * gamma
        else:
            y, rstd, x = ops.npu_add_rms_norm(residual, branch, gamma, epsilon=eps)
            if x.shape != residual.shape or rstd.numel() != x.numel() // x.size(-1):
                raise RuntimeError("Expected AddRMSNorm outputs (normalized, inverse_rms, sum)")
        # No need to retain both large pre-add inputs. Only the sum enters RMS.
        ctx.save_for_backward(x, gamma, rstd)
        return y, x

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dskip):
        x, gamma, rstd = ctx.saved_tensors
        if dy is None:
            return dskip, dskip, None, None, None
        backward = getattr(ctx.ops, "npu_rms_norm_backward", None)
        if backward is None and x.device.type == "cpu":
            dx, dgamma = _rms_vjp(dy, x, gamma, rstd)
        else:
            if backward is None:
                backward = torch.ops.npu.npu_rms_norm_backward.default
            dx, dgamma = backward(dy.contiguous(), x, gamma, rstd.view(*x.shape[:-1], 1))
        if dskip is not None:
            dx.add_(dskip)
        return dx, dx, dgamma, None, None


class RMS(nn.Module):
    def __init__(self, size, eps, ops, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps
        self.ops = ops
        self.fused = cfg.get("fuse_add_norm", True)
        self.manual = cfg.get("manual_add_norm", True)

    def forward(self, residual, branch):
        # Keep the residual as an autograd output, including across layer boundaries.
        if self.fused and residual is not None:
            if self.manual:
                return _AddRMS.apply(residual, branch, self.weight, self.eps, self.ops)
            if self.ops is not None:
                y, _, x = self.ops.npu_add_rms_norm(residual, branch, self.weight, epsilon=self.eps)
                return y, x
        x = branch if residual is None else residual + branch
        if self.ops is not None:
            return self.ops.npu_rms_norm(x, self.weight, epsilon=self.eps)[0], x
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight, x


class Block(nn.Module):
    def __init__(self, spec, cfg, ops):
        super().__init__()
        self.cfg = cfg
        self.ops = ops
        self.h = h = spec["hidden_size"]
        self.q = spec["num_attention_heads"]
        self.k = spec["num_key_value_heads"]
        self.d = h // self.q
        self.layout = cfg.get("attn_layout", "BSND")
        self.joint_rope = cfg.get("joint_rope", False)
        if self.layout not in ("BSND", "BSH", "BNSD"):
            raise ValueError(f"Unsupported attention layout {self.layout}")
        m = spec["intermediate_size"]
        eps = spec["rms_norm_eps"]
        self.input_layernorm = RMS(h, eps, ops, cfg)
        self.qkv = nn.Linear(h, (self.q + 2 * self.k) * self.d, bias=True)
        self.o = nn.Linear(h, h, bias=True)
        self.post_attention_layernorm = RMS(h, eps, ops, cfg)
        self.gate_up = nn.Linear(h, 2 * m, bias=False)
        self.down = nn.Linear(m, h, bias=False)

    def _rotary(self, t, cos, sin, minus_sin):
        if minus_sin is not None:
            return _FixedRotary.apply(t, cos, sin, minus_sin, self.ops)
        return _rotate(t, cos, sin, self.ops)

    def _attention(self, x, cos, sin, mask, minus_sin=None):
        b, s = x.shape[:2]
        y = linear(x, self.qkv.weight, self.qkv.bias, "qkv", self.cfg)
        y = y.view(b, s, self.q + 2 * self.k, self.d)
        if self.joint_rope:
            qk, v = y.split((self.q + self.k, self.k), dim=2)
            q, k = self._rotary(qk, cos, sin, minus_sin).split((self.q, self.k), dim=2)
        else:
            q, k, v = y.split((self.q, self.k, self.k), dim=2)
            q = self._rotary(q, cos, sin, minus_sin)
            k = self._rotary(k, cos, sin, minus_sin)
        if self.ops is None:
            # The CPU reference expands KV only for compatibility with older PyTorch.
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            k, v = (t.repeat_interleave(self.q // self.k, dim=1) for t in (k, v))
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return z.transpose(1, 2).reshape(b, s, self.h)
        if self.layout == "BNSD":
            q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        elif self.layout == "BSH":
            q, k, v = (t.reshape(b, s, -1).contiguous() for t in (q, k, v))
        else:
            q, k, v = (t.contiguous() for t in (q, k, v))
        z = self.ops.npu_fusion_attention(
            q, k, v, self.q, input_layout=self.layout,
            atten_mask=mask, scale=self.d ** -0.5, keep_prob=1.0,
            pre_tockens=2147483647, next_tockens=0, sparse_mode=2,
        )[0]
        if self.layout == "BNSD":
            z = z.transpose(1, 2)
        return z.reshape(b, s, self.h)

    def forward(self, residual, branch, cos, sin, mask, minus_sin=None):
        x, residual = self.input_layernorm(residual, branch)
        attn = self._attention(x, cos, sin, mask, minus_sin)
        out = linear(attn, self.o.weight, self.o.bias, "o", self.cfg)
        x, residual = self.post_attention_layernorm(residual, out)
        if self.cfg.get("mx_fused_mlp"):
            from precision import can_fuse_mlp, mlp
            if can_fuse_mlp(self.cfg):
                return residual, mlp(x, self.gate_up.weight, self.down.weight, self.cfg)
        pair = linear(x, self.gate_up.weight, None, "gate_up", self.cfg)
        if self.ops is None:
            gate, up = pair.chunk(2, dim=-1)
            x = F.silu(gate) * up
        else:
            x = self.ops.npu_swiglu(pair, dim=-1)
        return residual, linear(x, self.down.weight, None, "down", self.cfg)


class Pangu(nn.Module):
    def __init__(self, spec, cfg, device, dtype=torch.bfloat16):
        super().__init__()
        self.spec = spec
        h, vocab = spec["hidden_size"], spec["vocab_size"]
        q, k = spec["num_attention_heads"], spec["num_key_value_heads"]
        if h % q or q % k or (h // q) % 2:
            raise ValueError("Invalid head sizes for half-split RoPE or grouped-query attention")
        if (spec["model_type"] != "PanguEmbedded" or spec["hidden_act"] != "silu"
                or spec["tie_word_embeddings"] or not spec["bias"] or spec["attention_dropout"]
                or spec.get("rope_scaling") or spec.get("head_dim", h // q) != h // q):
            raise ValueError("Expected openPangu-Embedded with unscaled RoPE and untied weights")
        ops = None
        if device.type == "npu":
            import torch_npu as ops
        elif device.type != "cpu":
            raise ValueError(f"Expected NPU or CPU, got {device}")
        # Never materialize a full CPU model or initialize 8B random parameters.
        with torch.device("meta"):
            self.embed_tokens = nn.Embedding(vocab, h, padding_idx=spec["pad_token_id"])
            self.layers = nn.ModuleList(
                Block(spec, dict(cfg, layer_idx=i), ops) for i in range(spec["num_hidden_layers"])
            )
            self.norm = RMS(h, spec["rms_norm_eps"], ops, cfg)
            self.lm_head = nn.Linear(h, vocab, bias=False)
        self.to(dtype=dtype).to_empty(device=device)
        c, s = _rotary_tables(spec["max_position_embeddings"], h // q, spec["rope_theta"], device, dtype)
        self.register_buffer("cos", c, persistent=False)
        self.register_buffer("sin", s, persistent=False)
        self.register_buffer("minus_sin", -s if cfg.get("inverse_rope", True) else None, persistent=False)
        # Ascend sparse_mode=2 uses a fixed upper-triangle template even for S > 2048.
        mask = None if ops is None else torch.ones((2048, 2048), dtype=torch.bool).triu_(1).to(device)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, input_ids):
        seq = input_ids.size(1)
        if seq == 0 or seq > self.cos.size(1):
            raise ValueError(f"Out-of-range sequence length {seq}")
        cos, sin = self.cos[:, :seq], self.sin[:, :seq]
        minus_sin = self.minus_sin[:, :seq] if self.minus_sin is not None else None
        residual, branch = None, self.embed_tokens(input_ids)
        for block in self.layers:
            residual, branch = block(residual, branch, cos, sin, self.mask, minus_sin)
        return self.norm(residual, branch)[0]

    def hf_tensors(self, *, grads=False):
        """Yield detached, zero-copy parameter/gradient views in the official layout."""
        def value(p):
            v = p.grad if grads else p
            if v is None:
                raise ValueError("Missing gradient while unpacking model")
            return v.detach()

        yield "model.embed_tokens.weight", value(self.embed_tokens.weight)
        for i, block in enumerate(self.layers):
            prefix = f"model.layers.{i}."
            attn = prefix + "self_attn."
            yield prefix + "input_layernorm.weight", value(block.input_layernorm.weight)
            sizes = (block.h, block.k * block.d, block.k * block.d)
            for kind in ("weight", "bias"):
                chunks = value(getattr(block.qkv, kind)).split(sizes, dim=0)
                for proj, chunk in zip("qkv", chunks):
                    yield attn + proj + "_proj." + kind, chunk
                yield attn + "o_proj." + kind, value(getattr(block.o, kind))
            yield prefix + "post_attention_layernorm.weight", value(block.post_attention_layernorm.weight)
            gate, up = value(block.gate_up.weight).chunk(2, dim=0)
            yield prefix + "mlp.gate_proj.weight", gate
            yield prefix + "mlp.up_proj.weight", up
            yield prefix + "mlp.down_proj.weight", value(block.down.weight)
        yield "model.norm.weight", value(self.norm.weight)
        yield "lm_head.weight", value(self.lm_head.weight)


@torch.no_grad()
def build_model(path: str, device: torch.device, cfg: dict) -> nn.Module:
    """Validate all indexed keys, shapes and dtypes before returning an initialized model."""
    from safetensors import safe_open

    root = Path(path)
    spec = json.loads((root / "config.json").read_text(encoding="utf8"))
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf8"))
    model = Pangu(spec, cfg, torch.device(device))
    slots = dict(model.hf_tensors())
    extras = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(len(model.layers))}
    keys = set(index["weight_map"])
    if not slots.keys() <= keys or keys - slots.keys() not in (set(), extras):
        raise ValueError(f"Checkpoint key mismatch: missing {slots.keys() - keys}, extra {keys - slots.keys()}")
    shards = defaultdict(set)
    for name, shard in index["weight_map"].items():
        if not shard or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid shard path {shard!r}")
        shards[shard].add(name)
    total_size = 0
    for filename, names in sorted(shards.items()):
        with safe_open(str(root / filename), framework="pt", device="cpu") as shard:
            if set(shard.keys()) != names:
                raise ValueError(f"Shard and index disagree for {filename}")
            for name in shard.offset_keys() if hasattr(shard, "offset_keys") else sorted(names):
                src = shard.get_tensor(name)
                total_size += src.numel() * src.element_size()
                if name in extras:
                    # The official model rebuilds the global table from theta.
                    d = spec["hidden_size"] // spec["num_attention_heads"]
                    if src.shape != (d // 2,) or src.dtype != torch.float32:
                        raise ValueError(f"Invalid legacy RoPE cache {name}")
                    continue
                dst = slots[name]
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise ValueError(f"{name}: expected {dst.shape} {dst.dtype}, got {src.shape} {src.dtype}")
                dst.copy_(src)
    if total_size != index["metadata"]["total_size"]:
        raise ValueError("Checkpoint byte count differs from index")
    model.load_report = {
        "hf_parameter_count": len(slots), "numel": sum(v.numel() for v in slots.values()),
        "fused_parameter_count": len(list(model.parameters())), "legacy_buffers": len(keys) - len(slots),
        "bytes": total_size, "shards": len(shards),
    }
    return model
