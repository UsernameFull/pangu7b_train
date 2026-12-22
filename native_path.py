"""Select existing torch_npu training APIs. No kernel definitions or custom backward."""
from functools import partial

import torch
import torch_npu
import schedule
from torch.utils.checkpoint import checkpoint


def _packed(module, names, dest):
    layers = [getattr(module, name) for name in names]
    widths = [layer.out_features for layer in layers]
    use_bias = layers[0].bias is not None
    with torch.device('meta'):
        linear = torch.nn.Linear(layers[0].in_features, sum(widths), bias=use_bias)
    fields = ('weight', 'bias') if use_bias else ('weight',)
    for key in fields:
        full = torch.cat([getattr(layer, key).detach() for layer in layers])
        setattr(linear, key, torch.nn.Parameter(full))
    for name in names:
        delattr(module, name)
    setattr(module, dest, linear)

    def export_hf(owner, state, prefix, metadata):
        for key in fields:
            packed = state.pop(prefix + dest + '.' + key)
            for name, value in zip(names, packed.split(widths), strict=True):
                state[prefix + name + '.' + key] = value

    module.register_state_dict_post_hook(export_hf)


def _input_major(linear):
    # Physical [in, out] storage for native mm. Restore HF [out, in] on export,
    # before the containing module splits packed projections.
    if linear.bias is not None:
        raise ValueError('expected bias-free projection')
    linear.weight = torch.nn.Parameter(linear.weight.detach().t().contiguous())

    def export(module, state, prefix, metadata):
        state[prefix + 'weight'] = state[prefix + 'weight'].t()

    linear.register_state_dict_post_hook(export)


def project(linear, x):
    if getattr(schedule, 'IO_LAYOUT', 0):
        return torch.matmul(x, linear.weight)
    return linear(x)


@torch.no_grad()
def prepare(model):
    for layer in model.model.layers:
        _packed(layer.self_attn, ('q_proj', 'k_proj', 'v_proj'), 'qkv')
        _packed(layer.mlp, ('gate_proj', 'up_proj'), 'gate_up')
        if getattr(schedule, 'IO_LAYOUT', 0):
            _input_major(layer.mlp.gate_up)
            _input_major(layer.mlp.down_proj)
    if getattr(schedule, 'IO_LAYOUT', 0):
        _input_major(model.lm_head)
    if len(model.state_dict()) != 445 or sum(p.numel() for p in model.parameters()) != 8030887936:
        raise ValueError('incomplete parameter mapping')
    # Native compressed causal mask, shared by all decoder layers (sparse mode 2).
    mask = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
    model.register_buffer('causal_tile', mask.to(model.device), persistent=False)


def block(layer, x, cos, sin, mask):
    b, s, h = x.shape
    a, mlp = layer.self_attn, layer.mlp
    pre, post = layer.input_layernorm, layer.post_attention_layernorm
    normed = torch_npu.npu_rms_norm(x, pre.weight, pre.variance_epsilon)[0]
    q, k, v = a.qkv(normed).split((4096, 1024, 1024), dim=-1)
    q = torch_npu.npu_rotary_mul(q.reshape(b, s, 32, 128).contiguous(), cos, sin)
    k = torch_npu.npu_rotary_mul(k.reshape(b, s, 8, 128).contiguous(), cos, sin)
    attended = torch_npu.npu_fusion_attention(
        q, k, v.reshape(b, s, 8, 128).contiguous(), 32, 'BSND', atten_mask=mask,
        scale=a.scaling, keep_prob=1., sparse_mode=2, next_tockens=0)[0]
    out = a.o_proj(attended.reshape(b, s, h))
    residual = x + out
    features = torch_npu.npu_rms_norm(residual, post.weight, post.variance_epsilon)[0]
    return residual + project(mlp.down_proj, torch_npu.npu_swiglu(project(mlp.gate_up, features), dim=-1))


def decoder(model, ids, every):
    body = model.model
    x = body.embed_tokens(ids)
    pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
    cos, sin = (t.unsqueeze(2).contiguous() for t in body.rotary_emb(x, pos))
    for index, layer in enumerate(body.layers):
        forward = partial(block, layer, cos=cos, sin=sin, mask=model.causal_tile)
        if every and index % every == 0 and torch.is_grad_enabled():
            x = checkpoint(forward, x, use_reentrant=False, preserve_rng_state=False)
        else:
            x = forward(x)
    return torch_npu.npu_rms_norm(x, body.norm.weight, body.norm.variance_epsilon)[0]
