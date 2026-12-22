"""Immutable workload and acceptance rules. No accelerator imports."""
import json
import math
from pathlib import Path

WORLD, MICRO, ACCUM, SEQ = 8, 2, 4, 4096
GBS = WORLD * MICRO * ACCUM
TOKENS = GBS * SEQ
WARM, WINDOW = 10, 30


def block_ids(step: int, micro: int, rank: int, blocks: int) -> list[int]:
    if not (step >= 0 and 0 <= micro < ACCUM and 0 <= rank < WORLD and blocks > 0):
        raise ValueError('invalid data cursor')
    start = step * GBS + (micro * WORLD + rank) * MICRO
    return [1 + (start + j) % blocks for j in range(MICRO)]


def model_flops(config) -> dict[str, int]:
    h = config.hidden_size
    d = h // config.num_attention_heads
    k = d * config.num_key_value_heads
    i = config.intermediate_size
    v = config.vocab_size
    layers = config.num_hidden_layers
    if (h, d, k, i, v, layers, config.rope_theta) != (4096, 128, 1024, 12800, 153376, 34, 16e6):
        raise ValueError('wrong model configuration')
    pairs = GBS * SEQ * (SEQ + 1) // 2
    components = dict(qkvo=6 * TOKENS * layers * 2 * h * (h + k),
                      mlp=6 * TOKENS * layers * 3 * h * i,
                      lm_head=6 * TOKENS * h * v,
                      causal_attention=12 * h * pairs * layers)
    return dict(**components, total=sum(components.values()),
                optional_fa_score_recovery=2 * h * pairs * layers)


def benchmark(config, elapsed: list[float], cube_cores: list[int]) -> dict:
    if len(elapsed) != WORLD or not all(math.isfinite(t) and t > 0 for t in elapsed):
        raise ValueError('incomplete timing window')
    flops = model_flops(config)
    seconds = max(elapsed) / WINDOW
    achieved = flops['total'] / seconds / WORLD / 1e12
    return dict(window_seconds_by_rank=elapsed, step_seconds=seconds, warmup=WARM, steps=WINDOW,
                tokens_per_second=TOKENS / seconds, model_flops=flops, tflops_per_device=achieved,
                cube_core_counts=cube_cores, mfu=achieved / 432 if cube_cores == [32] * WORLD else None)


def validate_replay(before: list[dict], resumed: list[dict]) -> None:
    if [row['step'] for row in before] != [1, 2, 3, 4] or len(resumed) != 2:
        raise ValueError('incomplete recovery evidence')
    for a, b in zip(before[2:], resumed, strict=True):
        if any(a[key] != b[key] for key in ('step', 'blocks', 'optimizer_step')):
            raise ValueError('replay position mismatch')
        for field, tolerance in [('loss', .01), ('grad_l2', .05), ('update_l2', .05)]:
            x, y = a[field], b[field]
            if not (0 < x < math.inf and 0 < y < math.inf and abs(y - x) <= tolerance * x):
                raise ValueError(f'replay drift in {field}: {x}, {y}')


def publish(path: Path, value) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)
