"""Fetch the locked ModelScope snapshot to a dedicated model directory, or verify offline."""

import argparse
import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import subprocess
from urllib.parse import quote


REPO = 'FreedomIntelligence/openPangu-Embedded-7B'
REVISION = 'cbe90ea663014e9b6f1348ebaebf6c1be8b4831a'
# Raw response from https://www.modelscope.cn/api/v1/models/{REPO}/repo/files?Revision={REVISION}
LOCK_SHA256 = '70ea5cabf73b98ea4be68e4afa302053c1715e13330fb052236c0f2afb72b062'


def check(path, record):
    if path.stat().st_size != record['Size']:
        raise ValueError(f'Wrong length: {path}')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != record['Sha256']:
        raise ValueError(f'Wrong SHA256: {path}: {digest}')


def acquire(root, record, offline):
    name = record['Path']
    dest = root / name
    part = root / (name + '.part')
    if dest.is_symlink() or part.is_symlink():
        raise ValueError(f'Unexpected link: {name}')
    if dest.exists() or offline:
        check(dest, record)
        return
    url = f'https://www.modelscope.cn/models/{REPO}/resolve/{REVISION}/{quote(name)}'
    if not part.exists() or part.stat().st_size < record['Size']:
        subprocess.run(['curl', '-q', '-fsSL', '--proto', '=https', '--proto-redir', '=https',
                        '--connect-timeout', '15', '--speed-limit', '1024', '--speed-time', '90',
                        '--max-time', '3600', '-C', '-', '-o', str(part), url], check=True)
    check(part, record)
    part.rename(dest)


def inspect_weights(root, files):
    index = json.loads((root / 'model.safetensors.index.json').read_bytes())
    shards = {r['Path'] for r in files if r['Path'].endswith('.safetensors')}
    if len(shards) != 4 or set(index['weight_map'].values()) != shards:
        raise ValueError('Shard inventory mismatch')
    actual = {}
    rotary = {f'model.layers.{i}.self_attn.rotary_emb.inv_freq' for i in range(34)}
    parameters = 0
    total = 0
    for name in sorted(shards):
        path = root / name
        with path.open('rb') as stream:
            length = int.from_bytes(stream.read(8), 'little')
            if not 0 < length < 100_000_000:
                raise ValueError(f'Invalid header length: {name}')
            header = json.loads(stream.read(length))
        header.pop('__metadata__', None)
        offset = 0
        for key, item in sorted(header.items(), key=lambda pair: pair[1]['data_offsets']):
            start, end = item['data_offsets']
            # The publisher includes layer-local FP32 RoPE buffers in the checkpoint.
            is_rope = key in rotary
            dtype, width = ('F32', 4) if is_rope else ('BF16', 2)
            if key in actual or start != offset or item['dtype'] != dtype:
                raise ValueError(f'Unexpected tensor: {name}: {key}: {item}')
            elements = math.prod(item['shape'])
            if end - start != width * elements or (is_rope and item['shape'] != [64]):
                raise ValueError(f'Shape mismatch: {name}: {key}')
            if not is_rope:
                parameters += elements
            actual[key] = name
            offset = end
        if path.stat().st_size != length + 8 + offset:
            raise ValueError(f'Shard extent mismatch: {name}')
        total += offset
    if actual != index['weight_map'] or total != index['metadata']['total_size'] or not rotary <= actual.keys():
        raise ValueError('Checkpoint tensor index mismatch')
    return {'tensors': len(actual), 'BF16_parameters': parameters, 'FP32_rope_buffers': len(rotary),
            'tensor_bytes': total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--lock', type=Path, default=Path(__file__).with_name('repo.json'))
    args = parser.parse_args()
    raw = args.lock.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA256:
        raise ValueError('Unexpected ModelScope API snapshot')
    files = json.loads(raw)['Data']['Files']
    root = args.destination.resolve(strict=True)
    files.sort(key=lambda r: (not r['Path'].endswith('.safetensors'),
                              not r['Path'].startswith('token'), r['Path']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
        futures = {executor.submit(acquire, root, record, args.verify_only): record for record in files}
        try:
            for future in concurrent.futures.as_completed(futures):
                future.result()
                record = futures[future]
                print('verified', record['Path'], record['Size'], record['Sha256'], flush=True)
        except Exception:
            for future in futures:
                future.cancel()
            raise
    report = {'repo': REPO, 'revision': REVISION, 'api_sha256': LOCK_SHA256,
              'files': len(files), 'bytes': sum(r['Size'] for r in files),
              **inspect_weights(root, files)}
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
