"""Download only the pinned ModelScope FineWeb-Edu 10BT shard, in resumable ranges."""
import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

URL = "https://www.modelscope.cn/datasets/HuggingFaceFW/fineweb-edu/resolve/master/sample/10BT/000_00000.parquet"
SIZE = 2152819114
ETAG = '"DD8DF36E03569C8442AEA33580CEE476-400"'
SHA = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
BLOCK = 4 << 20


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(folder, threads):
    target = folder / '000_00000.parquet'
    if target.exists():
        if digest(target) != SHA:
            raise ValueError(f"Unrecognized file {target}")
        return target
    cache = folder / ('.ranges-' + SHA[:12])
    cache.mkdir(parents=True, exist_ok=True)

    def block(start):
        end = min(start + BLOCK, SIZE) - 1
        dst = cache / str(start)
        if dst.exists() and dst.stat().st_size == end - start + 1:
            return dst
        for i in range(6):
            try:
                with requests.get(URL, headers={'Range': f'bytes={start}-{end}'},
                                  timeout=(12, 50), stream=True) as r:
                    r.raise_for_status()
                    if (r.status_code != 206 or r.headers.get('ETag') != ETAG or
                            r.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}'):
                        raise ValueError(f'Unexpected source for bytes {start}-{end}')
                    buf = r.content
                    if len(buf) != end - start + 1:
                        raise IOError('Incomplete download')
                tmp = dst.with_suffix('.tmp')
                tmp.write_bytes(buf)
                tmp.replace(dst)
                return dst
            except (requests.RequestException, IOError):
                if i == 5:
                    raise
                time.sleep(2 ** i)

    tmp = target.with_suffix('.partial')
    with ThreadPoolExecutor(max_workers=threads) as pool, tmp.open('wb') as f:
        for i, path in enumerate(pool.map(block, range(0, SIZE, BLOCK))):
            f.write(path.read_bytes())
            if i % 25 == 0:
                print(f'{f.tell():,} / {SIZE:,} bytes', flush=True)
    if tmp.stat().st_size != SIZE or digest(tmp) != SHA:
        raise ValueError('Parquet SHA-256 mismatch')
    tmp.replace(target)
    for start in range(0, SIZE, BLOCK):
        (cache / str(start)).unlink()
    return target


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    print(fetch(a.folder, a.threads), SHA)
