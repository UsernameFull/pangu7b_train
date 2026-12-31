"""Trainable dense projections for Ascend 950. No implicit dtype fallbacks.

`cfg["precision"]` maps a projection role to one mode or [forward, dx, dw].
Modes: bf16, mxfp8, mxfp4, fp8, hif8, int8. A '*' entry applies to transformer
projections. The vocabulary head must be selected explicitly. Example:

    {"precision": {"*": "mxfp8", "head": "mxfp8",
                   "down": ["mxfp8", "mxfp4", "mxfp8"]},
     "mx4_layers": [10, 11, 12], "mx4_scale_alg": 2}

MXFP4 uses packed E2M1 data and E8M0 scales per 32 values. Optional mx4_layers
selects the layers where the requested MXFP4 phases replace MXFP8. The default
selects all layers. Explicit bf16_layers take priority. These scopes do not
apply to the vocabulary head.
Forward and dX use NT. For dW, mx4_dw_layout="nt" packs transposed inputs,
while "tn" uses axis -2 directly and can exploit dual-axis MXFP4 quantization.

The caller sets layer_idx (zero-based). All three products return BF16.
The optimizer and the full BF16 parameter views belong to the caller.

For a fully MXFP8 vocabulary head, head_layout selects the large GEMM path:
  tiles   -- per-tile weight and output-gradient quantization
  weight  -- one dual-axis weight pack with zero-copy slices
  full_dw -- one weight pack, one dY pack, one dW GEMM, tiled dX
  native  -- no tiles at all (requires wide-N and wide-K GEMM support)
The native head also accepts ["mxfp8", dx, dw] with MXFP4 on either or both
backward contractions. head4_sparse separates the target element of dScores
and restores its outer product in BF16. head4_align defaults to 64 so the
last scale pair is complete; 32 requests a native unmatched last block.
head4_tile optionally bounds the vocabulary extent of each FP4 GEMM.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import NamedTuple

import torch
from torch.nn import functional as F


_BF16 = ("bf16",) * 3
_MX = ("mxfp8",) * 3
_MODES = frozenset(("bf16", "mxfp8", "mxfp4", "fp8", "hif8", "int8"))
_CACHE = ContextVar("pangu_quant_weight_cache", default=None)


class _Options(NamedTuple):
    dual: bool
    alg: int
    alg4: int
    max4: float
    dw_layout: str
    fused4: bool


def _options(cfg):
    opts = _Options(cfg.get("mx_dual", True), cfg.get("mx_scale_alg", 1),
                    cfg.get("mx4_scale_alg", 2), cfg.get("mx4_dst_type_max", 0.0),
                    cfg.get("mx4_dw_layout", "nt"), cfg.get("mx4_fused_swiglu", False))
    if opts.alg4 not in (0, 2):
        raise ValueError("mx4_scale_alg must be 0 or 2")
    if opts.max4 != 0.0 and (opts.alg4 != 2 or not 6.0 <= opts.max4 <= 12.0):
        raise ValueError("Nonzero mx4_dst_type_max requires alg=2 and a value in [6, 12]")
    if opts.dw_layout not in ("nt", "tn"):
        raise ValueError("mx4_dw_layout must be 'nt' or 'tn'")
    if opts.fused4 and (opts.dw_layout != "tn" or not opts.dual):
        raise ValueError("MXFP4 fused SwiGLU requires TN dW and mx_dual=True")
    return opts


@contextmanager
def weight_cache():
    """Optional. Enclose only microbatches sharing one immutable weight state.

    Exit *before* optimizer/all-gather writes, including writes via flat buffers
    that PyTorch's version counter cannot see. Nothing survives this scope.
    """
    cache = {}
    token = _CACHE.set(cache)
    try:
        yield
    finally:
        cache.clear()
        _CACHE.reset(token)


def _recipe(role, cfg):
    policy = cfg.get("precision")
    if policy is None:
        return _BF16
    if role != "head" and cfg.get("layer_idx") in cfg.get("bf16_layers", ()):
        return _BF16
    if isinstance(policy, dict):
        spec = policy.get(role, "bf16" if role == "head" else policy.get("*", "bf16"))
    else:
        spec = "bf16" if role == "head" else policy
    if isinstance(spec, str):
        spec = (spec,) * 3
    if not isinstance(spec, (tuple, list)) or len(spec) != 3 or any(x not in _MODES for x in spec):
        raise ValueError(f"Invalid precision for {role!r}: {spec!r}")
    if "mxfp4" in spec:
        if role == "head":
            if spec[0] != "mxfp8" or not all(m in ("mxfp4", "mxfp8") for m in spec[1:]):
                raise ValueError("MXFP4 head requires an MXFP8 forward and MXFP4/MXFP8 backward")
            if cfg.get("head_layout") != "native":
                raise ValueError("An MXFP4 head requires head_layout='native'")
            return tuple(spec)
        selected = cfg.get("mx4_layers")
        if selected is not None:
            if "layer_idx" not in cfg:
                raise ValueError("mx4_layers requires layer_idx")
            if cfg["layer_idx"] not in selected:
                return tuple("mxfp8" if mode == "mxfp4" else mode for mode in spec)
    return tuple(spec)


def _backend(x):
    if x.device.type != "npu":
        raise ValueError("Quantized projections require torch_npu on an Ascend device")
    import torch_npu
    return torch_npu


def _transpose(pair):
    data, scale = pair
    # The last 2 E8M0 bytes are the interleaved K blocks, not a matrix axis.
    if scale is not None and scale.ndim == 3:
        scale = scale.transpose(0, 1)
    return data.t(), scale


def _fp4_kwargs(npu, opts):
    args = dict(dst_type=npu.float4_e2m1fn_x2, scale_alg=opts.alg4)
    if opts.max4:
        args["dst_type_max"] = float(opts.max4)
    return args


def _one(npu, t, mode, axis, opts):
    if mode == "bf16":
        return t, None
    if mode == "mxfp8":
        return npu.npu_dynamic_mx_quant(
            t, axis=axis, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=opts[1]
        )
    if mode == "mxfp4":
        if t.shape[-1] % 2:
            raise ValueError("MXFP4 requires an even physical row width")
        return npu.npu_dynamic_mx_quant(t, axis=axis, block_size=32, **_fp4_kwargs(npu, opts))
    dtype = (torch.float8_e4m3fn if mode == "fp8" else
             torch.int8 if mode == "int8" else npu.hifloat8)
    # Per-row quantization only. Quantize the transpose to contract on rows.
    data, scale = npu.npu_dynamic_quant(t if axis == -1 else t.t().contiguous(), dst_type=dtype)
    return (data if axis == -1 else data.t()), scale.reshape(-1)


@lru_cache(None)
def _rotation(device):
    # Signed Walsh-Hadamard matrix. D H D is symmetric and orthogonal.
    signs = [(-1 if (i & (i >> 1)).bit_count() % 2 else 1) for i in range(128)]
    rows = [[(-1 if (i & j).bit_count() % 2 else 1) * s * r / (128 ** 0.5)
             for j, r in enumerate(signs)] for i, s in enumerate(signs)]
    return torch.tensor(rows, dtype=torch.bfloat16, device='cpu').to(device)


def _rotate_gate(npu, x, opts):
    return npu.npu_rotate_quant(x, _rotation(x.device), axis=-1,
        dst_dtype=npu.float4_e2m1fn_x2, scale_alg=opts.alg4, dst_type_max=float(opts.max4))


def _both(npu, t, last, first, options, *, weight=False):
    """Pack separately for contractions over the last and first axes of t."""
    dual, alg = options[:2]
    if dual and last == first == "mxfp8":
        qk, sk, qm, sm = npu.npu_dynamic_mx_quant_with_dual_axis(
            t, dst_type=torch.float8_e4m3fn, scale_alg=alg
        )
        return (qk, sk), (qm, sm)
    if first == "mxfp4":
        # Even for axis=-2 the hardware packs *adjacent columns* in one byte.
        # The RHS of dX must form an NT product. Pack W.T along its rows once
        # per immutable weight state, then transpose both the data and scales.
        # The NT variant of dW applies the same transform to both X and dY.
        if weight or options.dw_layout == "nt":
            row = _one(npu, t, last, -1, options)
            wt = t.t().contiguous()
            col_t = (_rotate_gate(npu, wt, options) if weight and t.size(0) > 2*t.size(1)
                     else _one(npu, wt, first, -1, options))
            return row, _transpose(col_t)
        if dual and last == "mxfp4":
            if t.shape[-1] % 2:
                raise ValueError("MXFP4 requires an even physical row width")
            qk, sk, qm, sm = npu.npu_dynamic_mx_quant_with_dual_axis(
                t, **_fp4_kwargs(npu, options)
            )
            return (qk, sk), (qm, sm)
    return _one(npu, t, last, -1, options), _one(npu, t, first, -2, options)


def _weights(npu, w, fwd, dx, options, rows=None, *, head_pad=0):
    # Cache by the original parameter. A fresh slice object is created on every
    # microbatch, and using its id would retain duplicate quantized weights.
    cache = _CACHE.get()
    if cache is not None and (fwd != "bf16" or dx != "bf16"):
        key = (id(w), fwd, dx, options, rows, head_pad)
        version = w._version
        entry = cache.get(key)
        if entry is not None and entry[0] is w and entry[1] == version:
            return entry[2]
    else:
        cache = None
    packed = _both(npu, w if rows is None else w[slice(*rows)], fwd, dx, options, weight=True)
    if head_pad:
        # Only dX contracts along V. Fill the unused half of the final scale
        # pair with zero codes once per weight version. The E8M0 scale tensor
        # already stores an even number of groups. Never pad the forward pack.
        wf, (wdx, sw) = packed
        packed = wf, (F.pad(wdx.t(), (0, head_pad // 2)).t(), sw)
    if cache is not None:
        cache[key] = (w, version, packed)
    return packed


def _product(npu, a, b, mode):
    left, left_scale = a
    right, right_scale = b
    if mode == "bf16":
        return torch.mm(left, right)
    kwargs = {}
    if mode in ("mxfp8", "mxfp4"):
        kwargs = dict(scale_dtype=npu.float8_e8m0fnu, pertoken_scale_dtype=npu.float8_e8m0fnu,
                      group_sizes=[1, 1, 32])
        if mode == "mxfp4":
            kwargs.update(x1_dtype=npu.float4_e2m1fn_x2, x2_dtype=npu.float4_e2m1fn_x2)
    elif mode == "hif8":
        kwargs = dict(x1_dtype=npu.hifloat8, x2_dtype=npu.hifloat8)
    return npu.npu_quant_matmul(
        left, right, right_scale, pertoken_scale=left_scale, output_dtype=torch.bfloat16, **kwargs
    )


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, recipe, options):
        npu = _backend(x)
        fwd, dx, dw = recipe
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if fwd == "mxfp8" and dw == "mxfp4":
            y, x_dw, w_dx = _fwd_pack(npu, flat, w, fwd, dx, dw, options)
            if bias is not None:
                y.add_(bias)
        else:
            xf, x_dw = _both(npu, flat, fwd, dw, options)
            wf, w_dx = _weights(npu, w, fwd, dx, options)
            y = F.linear(flat, w, bias) if fwd == "bf16" else _product(npu, xf, _transpose(wf), fwd)
            if fwd != "bf16" and bias is not None:
                y.add_(bias)
        # Store only the two packs needed for backward. Quantized activation
        # packs replace the saved BF16 inputs when the dW phase is low precision.
        ctx.save_for_backward(*x_dw, *w_dx)
        ctx.meta = (npu, x.shape, dx, dw, options)
        return y.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        npu, shape, dx, dw, options = ctx.meta
        x, sx, w, sw = ctx.saved_tensors
        dy = grad.reshape(-1, grad.shape[-1]).contiguous()
        g_dx, g_dw = _both(npu, dy, dx, dw, options)
        # Each gradient uses its own reduction dimension: N for dX, M for dW.
        gx = _product(npu, g_dx, (w, sw), dx).view(shape) if ctx.needs_input_grad[0] else None
        gw = _product(npu, _transpose(g_dw), (x, sx), dw) if ctx.needs_input_grad[1] else None
        gb = dy.sum(dim=0) if ctx.needs_input_grad[2] else None
        return gx, gw, gb, None, None


class _HeadPlan(NamedTuple):
    pad: int
    tile: int
    sparse: bool


def _head_plan(x, w, labels, recipe, cfg, options):
    _, dx, dw = recipe
    vocab, hidden = w.shape
    if not hidden or not vocab or not x.numel():
        raise ValueError("MXFP4 head needs nonempty matrices")
    tokens = x.numel() // hidden
    if vocab % 32 or hidden % 64 or (dw == "mxfp4" and tokens % 64):
        raise ValueError("MXFP4 head needs V%32=0, H%64=0 and for dW T%64=0")
    if dw == "mxfp4" and options.dw_layout != "tn":
        raise ValueError("MXFP4 head dW requires mx4_dw_layout='tn'")
    align, tile = cfg.get("head4_align", 64), cfg.get("head4_tile", 0)
    if type(align) is not int or align not in (32, 64):
        raise ValueError("head4_align must be 32 or 64")
    if type(tile) is not int or tile < 0 or tile % 64 or tile > 65535:
        raise ValueError("head4_tile must be zero or a multiple of 64 below 65536")
    sparse = cfg.get("head4_sparse", False)
    if type(sparse) is not bool:
        raise ValueError("head4_sparse must be boolean")
    if sparse and (labels is None or labels.device != x.device or labels.numel() != tokens
                   or labels.dtype not in (torch.int32, torch.int64)):
        raise ValueError("head4_sparse needs one integer target per token on the input device")
    return _HeadPlan((-vocab) % align, tile, sparse)


def _head_grad_packs(npu, dy, labels, dx, dw, options, plan):
    # The caller owns dy. Never scatter into it, even if already contiguous.
    target = None
    if plan.pad:
        work = F.pad(dy, (0, plan.pad))
    elif plan.sparse:
        work = dy.clone(memory_format=torch.contiguous_format)
    else:
        work = dy
    if plan.sparse:
        column = labels.view(-1, 1)
        target = dy.gather(1, column)
        work.scatter_(1, column, 0.)
    if dx == dw:
        # One dual-axis pack for both backward GEMMs in the default recipe.
        g_dx, g_dw = _both(npu, work, dx, dw, options)
    else:
        # The MXFP8 leg always sees the original, unpadded score derivative.
        g_dx = _one(npu, work if dx == "mxfp4" else dy, dx, -1, options)
        g_dw = _one(npu, work if dw == "mxfp4" else dy, dw, -2, options)
    return g_dx, g_dw, target


def _head_dx(npu, g_dx, w_dx, mode, plan):
    if mode != "mxfp4" or not plan.tile:
        return _product(npu, g_dx, w_dx, mode)
    # Optional bounds for devices whose native K limit is below the vocabulary.
    # Both operands are physically [rows, V/2] with interleaved 32-block scales.
    data, scale = g_dx
    weights, scales = _transpose(w_dx)
    result = None
    for start in range(0, 2 * data.size(1), plan.tile):
        values = slice(start // 2, (start + plan.tile) // 2)
        groups = slice(start // 64, (start + plan.tile) // 64)
        left = data[:, values].contiguous(), scale[:, groups].contiguous()
        right = weights[:, values].contiguous(), scales[:, groups].contiguous()
        partial = _product(npu, left, _transpose(right), mode)
        if result is None:
            result = partial
        else:
            result.add_(partial)
    return result


def _head_dw(npu, g_dw, x_dw, mode, plan, vocab):
    if mode != "mxfp4" or not plan.tile:
        return _product(npu, _transpose(g_dw), x_dw, mode)[:vocab]
    # TN packs adjacent vocabulary columns, but scales run along tokens.
    data, scale = g_dw
    result = None
    for start in range(0, vocab, plan.tile):
        end = start + plan.tile
        part = (data[:, start // 2:end // 2].contiguous(), scale[:, start:end].contiguous())
        rows = _product(npu, _transpose(part), x_dw, mode)
        if result is None:
            result = rows.new_empty(vocab, rows.size(1))
        result[start:end].copy_(rows[:vocab-start])
    return result


class _Head4(torch.autograd.Function):
    """Full-vocabulary MXFP8 logits with independent, optional MXFP4 gradients."""
    @staticmethod
    def forward(ctx, x, w, bias, labels, recipe, options, plan):
        npu, (fwd, dx, dw) = _backend(x), recipe
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        xf, x_dw = _both(npu, flat, fwd, dw, options)
        wf, w_dx = _weights(npu, w, fwd, dx, options, head_pad=plan.pad if dx == "mxfp4" else 0)
        y = _product(npu, xf, _transpose(wf), fwd)
        if bias is not None:
            y.add_(bias)
        labels = labels.reshape(-1).long().contiguous() if plan.sparse else None
        ctx.save_for_backward(*x_dw, *w_dx, labels,
                              flat if plan.sparse and dw == "mxfp4" else None,
                              w if plan.sparse and dx == "mxfp4" else None)
        ctx.meta = (npu, x.shape, w.shape[0], dx, dw, options, plan)
        return y.view(*x.shape[:-1], w.shape[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        npu, shape, vocab, dx, dw, options, plan = ctx.meta
        x, sx, w, sw, labels, features, weight = ctx.saved_tensors
        dy = grad.reshape(-1, vocab).contiguous()
        overlap = dx == "mxfp8" and dw == "mxfp4" and not plan.sparse
        if overlap:
            current = torch.npu.current_stream()
            side = _pack_stream(dy.device)
            work = F.pad(dy, (0, plan.pad)) if plan.pad else dy
            g_dx = _one(npu, dy, dx, -1, options)
            side.wait_stream(current)
            with torch.npu.stream(side):
                g_dw = _one(npu, work, dw, -2, options)
        else:
            g_dx, g_dw, target = _head_grad_packs(npu, dy, labels, dx, dw, options, plan)
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx = _head_dx(npu, g_dx, (w, sw), dx, plan)
            if weight is not None:
                gx.addcmul_(weight.index_select(0, labels), target)
            gx = gx.view(shape)
        del g_dx
        if overlap:
            current.wait_stream(side)
            for buf in g_dw:
                buf.record_stream(current)
            del work
        if ctx.needs_input_grad[1]:
            gw = _head_dw(npu, g_dw, (x, sx), dw, plan, vocab)
            if features is not None:
                # Repeated labels contribute to the same row. This is a sum,
                # not a scatter overwrite. All non-target rows keep their GEMM.
                gw.index_add_(0, labels, features * target)
        gb = dy.sum(0) if ctx.needs_input_grad[2] else None
        return gx, gw, gb, None, None, None, None


class _VocabProjection(torch.autograd.Function):
    """Tile the vocabulary internally. One grad allocation covers all rows."""
    @staticmethod
    def forward(ctx, x, w, bias, recipe, options, tile, layout):
        npu, (fwd, dx, dw) = _backend(x), recipe
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        xf, x_dw = _both(npu, flat, fwd, dw, options)
        saved = [*x_dw]
        output = []
        if layout != "tiles":
            # [V,H] is contiguous in both packs. The K scale has one row per
            # output channel; the V scale has one row per pair of 32-row groups.
            (qf, sf), (qb, sb) = _weights(npu, w, fwd, dx, options)
        for begin in range(0, w.shape[0], tile):
            end = min(begin + tile, w.shape[0])
            if layout == "tiles":
                wf, w_dx = _weights(npu, w, fwd, dx, options, (begin, end))
            else:
                wf = qf[begin:end], sf[begin:end]
                w_dx = qb[begin:end], sb[begin // 64:(end + 63) // 64]
            b = None if bias is None else bias[begin:end]
            if fwd == "bf16":
                scores = F.linear(flat, wf[0], b)
            else:
                scores = _product(npu, xf, _transpose(wf), fwd)
                if b is not None:
                    scores.add_(b)
            saved.extend(w_dx)
            output.append(scores)
            del wf
        if layout != "tiles":
            del qf, sf
        ctx.save_for_backward(*saved)
        ctx.meta = (npu, x.shape, w.shape, dx, dw, options, tile, layout)
        return torch.cat(output, -1).view(*x.shape[:-1], w.shape[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        npu, shape, w_shape, dx, dw, options, tile, layout = ctx.meta
        x, sx, *packs = ctx.saved_tensors
        dy = grad.reshape(-1, grad.shape[-1])
        gx = None
        gw = None
        if layout == "full_dw":
            # Contract dW over the full M axis. Only V is wide, and it is the
            # leading dimension of dW. No per-slice BF16 copy or dW copy-out.
            (dyq, dys), g_dw = _both(npu, dy.contiguous(), dx, dw, options)
        elif ctx.needs_input_grad[1]:
            gw = grad.new_empty(w_shape)
        gb = dy.sum(dim=0) if ctx.needs_input_grad[2] else None
        # Match the reverse traversal of the previous autograd branches.
        # Each block owns disjoint dW rows; no full-vocabulary zero padding.
        for i in reversed(range(len(packs) // 2)):
            start = i * tile
            stop = min(start + tile, w_shape[0])
            if layout == "full_dw":
                # Only make the compact 8-bit left GEMM operand contiguous.
                # The packed scale's trailing pair must never be transposed.
                g_dx = (dyq[:, start:stop].contiguous(),
                        dys[:, start // 64:(stop + 63) // 64].contiguous())
            else:
                g_dx, g_dw = _both(npu, dy[:, start:stop].contiguous(), dx, dw, options)
            if ctx.needs_input_grad[0]:
                partial = _product(npu, g_dx, packs[2*i:2*i+2], dx)
                if gx is None:
                    gx = partial
                else:
                    gx.add_(partial)
                del partial
            if gw is not None:
                gw[start:stop].copy_(_product(npu, _transpose(g_dw), (x, sx), dw))
            del g_dx
            if layout != "full_dw":
                del g_dw
        if layout == "full_dw":
            del dyq, dys
            if ctx.needs_input_grad[1]:
                gw = _product(npu, _transpose(g_dw), (x, sx), dw)
        return (None if gx is None else gx.view(shape)), gw, gb, None, None, None, None


def linear(x, weight, bias, role, cfg, *, target_rows=None):
    """Apply a projection to the last dimension, preserving leading dimensions."""
    recipe = _recipe(role, cfg)
    if recipe == _BF16:
        return F.linear(x, weight, bias)
    if (x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or
            (bias is not None and bias.dtype != torch.bfloat16)):
        raise TypeError("Low-precision linear expects BF16 inputs, parameters and bias")
    if not weight.is_contiguous() or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        raise ValueError("Expected a contiguous [out, in] parameter matching the input")
    options = _options(cfg)
    if role == "head" and "mxfp4" in recipe:
        if "head4_dst_type_max" in cfg:
            options = _options(dict(cfg, mx4_dst_type_max=cfg["head4_dst_type_max"]))
        plan = _head_plan(x, weight, target_rows, recipe, cfg, options)
        return _Head4.apply(x, weight, bias, target_rows, recipe, options, plan)
    if weight.shape[0] <= 65535:
        return _Linear.apply(x, weight, bias, recipe, options)
    if "mxfp4" in recipe:
        raise ValueError("Wide projections do not support MXFP4")
    layout = cfg.get("head_layout", "tiles")
    if layout not in ("tiles", "weight", "full_dw", "native"):
        raise ValueError(f"Unknown head_layout {layout!r}")
    if layout != "tiles" and (recipe != _MX or not options[0]):
        raise ValueError("Packed head requires all three MXFP8 phases and mx_dual=True")
    if layout == "native":
        return _Linear.apply(x, weight, bias, recipe, options)
    tile = cfg.get("head_tile", 32768)
    if type(tile) is not int or not 64 <= tile <= 65535 or tile % 64:
        raise ValueError("head_tile must be a multiple of 64 between 64 and 65535")
    return _VocabProjection.apply(x, weight, bias, recipe, options, tile, layout)


def can_fuse_mlp(cfg):
    """Keep the dual-axis kernel on each compatible side of SwiGLU."""
    _, gate_dx, gate_dw = _recipe("gate_up", cfg)
    down_fwd, _, down_dw = _recipe("down", cfg)
    linked = gate_dx, gate_dw, down_fwd, down_dw
    return cfg.get("mx_dual", True) and all(m in ("mxfp8", "mxfp4") for m in linked)


def _swiglu_packs(npu, gate_up, grad, last, first, options):
    # npu_swiglu_mx_quant_with_dual_axis contracts across both features and
    # flattened tokens. Keeping [batch, sequence, feature] here would quantize
    # the wrong axis for dW. activate_left matches concatenation [gate, up].
    if last == first == "mxfp8":
        opts = dict(activate_left=True, scale_alg=options.alg, dst_type=torch.float8_e4m3fn)
    elif last == first == "mxfp4" and options.fused4:
        opts = dict(activate_left=True, **_fp4_kwargs(npu, options))
    else:
        # With one MXFP4 and one MXFP8 contraction the two packs must be
        # computed independently from the same unquantized activation.
        if grad is None:
            activation = npu.npu_swiglu(gate_up, dim=-1)
        else:
            activation = torch.ops.npu.npu_swiglu_backward(grad, gate_up, -1)
            if last == "mxfp4":
                return _rotate_gate(npu, activation, options), _one(npu, activation, first, -2, options)
        return _both(npu, activation, last, first, options)
    m, n = gate_up.shape
    if grad is None:
        tensors = npu.npu_swiglu_mx_quant_with_dual_axis(gate_up, **opts)
        n //= 2
    else:
        tensors = npu._npu_swiglu_backward_mx_quant_with_dual_axis(gate_up, grad, **opts)
    # CANN wrappers may return [q1, s1, q2, s2] or [q1, q2, s1, s2].
    a, b = (t for t in tensors if t.ndim == 2)
    sa, sb = (t for t in tensors if t.ndim == 3)
    width = n // 2 if last == "mxfp4" else n
    if (a.shape != (m, width) or b.shape != (m, width) or sa.shape != (m, (n + 63) // 64, 2)
            or sb.shape != ((m + 63) // 64, n, 2)):
        raise RuntimeError(f"Unexpected SwiGLU MX pack shapes: {[tuple(t.shape) for t in tensors]}")
    return (a, sa), (b, sb)


@lru_cache(None)
def _pack_stream(device):
    return torch.npu.Stream(device=device)


def _fwd_pack(npu, x, w, fwd, dx, dw, opts):
    current = torch.npu.current_stream()
    side = _pack_stream(x.device)
    xf = _one(npu, x, fwd, -1, opts)
    wf, w_dx = _weights(npu, w, fwd, dx, opts)
    side.wait_stream(current)
    with torch.npu.stream(side):
        x_dw = _one(npu, x, dw, -2, opts)
    y = _product(npu, xf, _transpose(wf), fwd)
    current.wait_stream(side)
    for buf in x_dw:
        buf.record_stream(current)
    return y, x_dw, w_dx


class _MxMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, down, gate_recipe, down_recipe, opts):
        npu = _backend(x)
        gate_fwd, gate_dx, gate_dw = gate_recipe
        down_fwd, down_dx, down_dw = down_recipe
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        pre, x_dw, g_dx = _fwd_pack(npu, flat, gate, gate_fwd, gate_dx, gate_dw, opts)
        h = npu.npu_swiglu(pre, dim=-1)
        y, h_dw, d_dx = _fwd_pack(npu, h, down, down_fwd, down_dx, down_dw, opts)
        ctx.save_for_backward(pre, *x_dw, *g_dx, *h_dw, *d_dx)
        ctx.meta = (npu, opts, x.shape, gate_dx, gate_dw, down_dx, down_dw)
        return y.view(*x.shape[:-1], down.shape[0])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        npu, opts, shape, gate_dx, gate_dw, down_dx, down_dw = ctx.meta
        pre, x, sx, gate, sg, h, sh, down, sd = ctx.saved_tensors
        dy = grad.reshape(-1, grad.shape[-1]).contiguous()
        dy_dh, dy_dw = _both(npu, dy, down_dx, down_dw, opts)
        dh = _product(npu, dy_dh, (down, sd), down_dx)
        del dy_dh
        current = torch.npu.current_stream()
        side = _pack_stream(dy.device)
        side.wait_stream(current)
        with torch.npu.stream(side):
            ddown = _product(npu, _transpose(dy_dw), (h, sh), down_dw)
        dpre = torch.ops.npu.npu_swiglu_backward(dh, pre, -1)
        dpre_dx = _rotate_gate(npu, dpre, opts)
        del dh
        side.wait_stream(current)
        with torch.npu.stream(side):
            dpre_dw = _one(npu, dpre, gate_dw, -2, opts)
        dx = _product(npu, dpre_dx, (gate, sg), gate_dx).view(shape)
        current.wait_stream(side)
        ddown.record_stream(current)
        for buf in dpre_dw:
            buf.record_stream(current)
        del dpre, dy_dw
        del dpre_dx
        dgate = _product(npu, _transpose(dpre_dw), (x, sx), gate_dw)
        return dx, dgate, ddown, None, None, None


def mlp(x, gate_up_weight, down_weight, cfg):
    """Fused training path. The caller must check can_fuse_mlp(cfg) first."""
    if not can_fuse_mlp(cfg):
        raise ValueError("Fused SwiGLU needs MXFP8 or MXFP4 gate_up dx/dw and down forward/dw")
    if any(t.dtype != torch.bfloat16 for t in (x, gate_up_weight, down_weight)):
        raise TypeError("Fused SwiGLU expects BF16 inputs and parameters")
    if gate_up_weight.shape != (2 * down_weight.shape[1], x.shape[-1]):
        raise ValueError("Expected [gate, up] rows in the leading dimension")
    return _MxMLP.apply(x, gate_up_weight, down_weight, _recipe("gate_up", cfg),
                        _recipe("down", cfg), _options(cfg))
