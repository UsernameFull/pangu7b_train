"""RSI rank entry point. Model math belongs to the pinned upstream implementation."""
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu

import accuracy
import schedule
import shards
from contract import (ACCUM, GBS, SEQ, WARM, WINDOW, WORLD, benchmark, block_ids,
                      model_flops, publish, validate_replay)
from partition import Partition

MODEL = Path('/work/model')
DATA = Path('/work/data')


def load_model(device, rank):
    from transformers import AutoModelForCausalLM
    if rank == 0:
        accuracy._verify_model(MODEL)
    dist.barrier()
    # Disable the optional process-wide CUDA compatibility shim; native NPU only.
    sys.modules['torch_npu.contrib.transfer_to_npu'] = None
    model, info = AutoModelForCausalLM.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=True, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2', output_loading_info=True)
    accuracy._check_loading_info(info)
    model_flops(model.config)
    if len(model.state_dict()) != 445 or sum(p.numel() for p in model.parameters()) != 8030887936:
        raise ValueError('partial or incompatible model')
    if model.model.rotary_emb.inv_freq.dtype != torch.float32:
        raise ValueError('RoPE frequency buffer must stay FP32')
    model.config.use_cache = False
    model.train().to(device)
    if getattr(schedule, 'NATIVE_DECODER', 0):
        import native_path
        native_path.prepare(model)
    elif schedule.CHECKPOINT_EVERY:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        for index, layer in enumerate(model.model.layers):
            layer.gradient_checkpointing = index % schedule.CHECKPOINT_EVERY == 0
    return model


def load_data(device):
    path = DATA / 'tokens.npy'
    manifest = json.loads((DATA / 'manifest.json').read_text())
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (digest != manifest['tokens_sha256'] or manifest['num_documents'] != 1600
            or digest != '90c759d8d60241eab71a86c01161c00333f1cfd78bb97d8ee973db1a025dce04'):
        raise ValueError('token file changed')
    data = np.load(path, allow_pickle=False)
    blocks = (len(data) - 1) // SEQ
    if (data.ndim != 1 or data.dtype.kind not in 'iu' or data.min() < 0 or data.max() >= 153376
            or blocks < 2 or blocks - 1 != manifest['train_blocks']):
        raise ValueError('invalid token stream')
    # Preload resident dataset, but actual indexing and batching occur within timing.
    return torch.from_numpy(data.astype('int64')).unfold(0, SEQ + 1, SEQ).contiguous().to(device), digest


def language_loss(model, batch, backward):
    x, y = batch[:, :-1].contiguous(), batch[:, 1:].contiguous()
    if getattr(schedule, 'NATIVE_DECODER', 0):
        import native_path
        hidden = native_path.decoder(model, x, schedule.CHECKPOINT_EVERY)
    else:
        hidden = model.model(input_ids=x, use_cache=False, return_dict=True).last_hidden_state
    flat = hidden.reshape(-1, hidden.size(-1))
    # Run native head + CE in token chunks, then backpropagate into the trunk once.
    leaf = flat.detach().requires_grad_(backward)
    total = torch.zeros((), device=x.device, dtype=torch.float32)
    for features, labels in zip(leaf.split(schedule.LOSS_CHUNK), y.flatten().split(schedule.LOSS_CHUNK), strict=True):
        logits = (native_path.project(model.lm_head, features) if getattr(schedule, 'NATIVE_DECODER', 0)
                  else model.lm_head(features))
        if getattr(schedule, 'FUSED_CE', 0):
            ce = torch_npu.npu_cross_entropy_loss(logits.float(), labels, reduction='sum')[0].reshape(()) / y.numel()
        else:
            ce = torch.nn.functional.cross_entropy(logits.float(), labels, reduction='sum') / y.numel()
        del logits  # Release the BF16 projection before the FP32 loss backward.
        if backward:
            (ce / ACCUM).backward()
        total.add_(ce.detach())
        del ce
    if backward:
        flat.backward(leaf.grad)
    return total


def iteration(step, model, partition, data, audit):
    rank = dist.get_rank()
    loss = torch.zeros((), device=data.device)
    positions = []
    for micro in range(ACCUM):
        ids = block_ids(step, micro, rank, len(data) - 1)
        batch = torch.index_select(data, 0, torch.tensor(ids, device=data.device))
        partition.begin_micro(micro, audit)
        loss.add_(language_loss(model, batch, True) / ACCUM)
        positions.extend(ids)
    dist.all_reduce(loss)
    norms = partition.update(audit)
    loss.div_(WORLD)
    if not audit:
        return loss
    grad, update, counter = norms
    row = dict(step=step + 1, optimizer_step=counter, loss=loss.item(), grad_l2=grad,
               update_l2=update, blocks=positions, sample_offset=step * GBS)
    if counter != step + 1 or not all(0 < v < math.inf for v in (grad, update, row['loss'])):
        raise ValueError(f'invalid training state {row}')
    print(json.dumps(row), flush=True)
    return row


@torch.no_grad()
def probe(step, model, data, root, records):
    batch = data[:1]
    loss = language_loss(model, batch, False)
    scores = [torch.empty_like(loss.reshape(1)) for _ in range(WORLD)]
    dist.all_gather(scores, loss.reshape(1))
    if not torch.isfinite(loss).item() or not torch.allclose(torch.cat(scores), loss.expand(WORLD), rtol=1e-5, atol=1e-6):
        raise ValueError('probe mismatch between ranks')
    if dist.get_rank() == 0:
        state = {name: param.cpu() for name, param in model.state_dict().items()}
        records.append(accuracy.npu_record(step, loss, batch[:, :-1], batch[:, 1:], state))
        if step == 1:
            torch.save(state, root / 'checkpoint' / 'step1.pt')
            publish(root / 'npu.json', records)
    dist.barrier()


def compare_cpu(root):
    if dist.get_rank() == 0:
        cmd = [sys.executable, str(Path(accuracy.__file__).resolve()), '--npu', str(root / 'npu.json'),
               '--updated', str(root / 'checkpoint' / 'step1.pt'), '--output', str(root / 'accuracy.json')]
        env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD='0', OMP_NUM_THREADS='80', OPENBLAS_NUM_THREADS='1')
        with (root / 'cpu.log').open('w') as log:
            proc = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=1800)
        if proc.returncode:
            print('CPU verification failed:', (root / 'cpu.log').read_text()[-2500:], flush=True)
    dist.barrier()
    report = json.loads((root / 'accuracy.json').read_text())
    if not report['passed']:
        raise ValueError(f'CPU gate failed: {report}')
    return [entry['relative_error'] for entry in report['checks']]


def validate(phase, root, model, partition, data, identity):
    stage = root / 'checkpoint'
    stage.mkdir(exist_ok=True)
    rank = dist.get_rank()
    metrics, records, trace = {}, [], []
    if phase == 'resume':
        start = shards.restore(stage, partition.master, partition.optimizer, identity)
        if start != 2:
            raise ValueError('incorrect resume position')
        partition.synchronize()
    else:
        start = 0
        probe(0, model, data, root, records)
    for step in range(start, 4):
        trace.append(iteration(step, model, partition, data, True))
        if step == 0:
            probe(1, model, data, root, records)
        if step == 1:
            shards.save(stage, partition.master, partition.optimizer, identity)
    publish(root / f'{phase}.{rank}.json', trace)
    if phase == 'resume':
        validate_replay(json.loads((root / f'train.{rank}.json').read_text()), trace)
    else:
        metrics['cpu_rel_error'] = compare_cpu(root)
    metrics['train_loss'] = [row['loss'] for row in trace]
    return metrics


def measure(root, model, partition, data, identity):
    rank = dist.get_rank()
    props = torch.npu.get_device_properties(rank)
    cores = getattr(props, 'cube_core_num', -1)
    losses = []
    for step in range(WARM + WINDOW):
        if step == WARM:
            torch.npu.synchronize()
            dist.barrier()
            torch.npu.synchronize()
            start = time.perf_counter()
        losses.append(iteration(step, model, partition, data, False))
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start
    summary = torch.tensor([elapsed, cores], device=data.device, dtype=torch.float32)
    timing = [torch.empty_like(summary) for _ in range(WORLD)]
    dist.all_gather(timing, summary)
    seconds, counts = torch.stack(timing).T.tolist()
    report = benchmark(model.config, seconds, counts)
    values = torch.stack(losses).tolist()
    if not all(0 < v < math.inf for v in values):
        raise ValueError('invalid benchmark loss')
    positions = [block_ids(i, m, rank, len(data) - 1) for i in range(len(values)) for m in range(ACCUM)]
    report.update(identity=identity, loss=values, rank=rank, blocks=positions,
                  peak_bytes=torch.npu.max_memory_allocated(),
                  repeated_samples=max(0, len(values) * GBS - (len(data) - 1)))
    publish(root / f'bench.{rank}.json', report)
    return {k: report[k] for k in ('step_seconds', 'tokens_per_second')}


def run(ctx: dict) -> dict:
    rank = int(os.environ['RANK'])
    if int(os.environ['WORLD_SIZE']) != WORLD or int(os.environ['LOCAL_RANK']) != rank:
        raise ValueError('expected eight local data parallel ranks')
    phase = ctx['phase']
    if phase not in {'train', 'resume', 'bench'}:
        raise ValueError(phase)
    root = Path(ctx['job_dir'])
    root.mkdir(parents=True, exist_ok=True)
    os.environ['HF_MODULES_CACHE'] = str(root / f'hf_modules.{rank}')
    os.environ['HF_HUB_OFFLINE'] = '1'
    torch.npu.set_device(rank)
    device = torch.device('npu', rank)
    random.seed(2026)
    torch.manual_seed(2026)
    dist.init_process_group('hccl', timeout=timedelta(minutes=40))
    try:
        data, digest = load_data(device)
        model = load_model(device, rank)
        partition = Partition(model, schedule.BUCKET_MB)
        identity = dict(tokens_sha256=digest, model=accuracy.OFFICIAL, world=WORLD, gbs=GBS, seq=SEQ,
                        accum=ACCUM, bucket_mb=schedule.BUCKET_MB, loss_chunk=schedule.LOSS_CHUNK,
                        checkpoint_every=schedule.CHECKPOINT_EVERY, native_decoder=getattr(schedule, 'NATIVE_DECODER', 0),
                        grad_stream=getattr(schedule, 'GRAD_STREAM', 0), io_layout=getattr(schedule, 'IO_LAYOUT', 0),
                        fused_ce=getattr(schedule, 'FUSED_CE', 0), torch=torch.__version__,
                        torch_npu=torch_npu.__version__, lr=1e-5, weight_decay=.01, seed=2026)
        if phase == 'bench':
            metrics = measure(root, model, partition, data, identity)
        else:
            metrics = validate(phase, root, model, partition, data, identity)
        dist.barrier()
        return {'metrics': metrics}
    finally:
        dist.destroy_process_group()
