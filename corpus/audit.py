"""Independent audit: read the original prefix and reconstruct token boundaries."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    m = json.loads((out / 'manifest.json').read_bytes())
    check(checksum(args.shard) == m['source']['first_file']['lfs']['oid'], 'file checksum')
    check(m['source'] == json.loads(Path(__file__).with_name('source.json').read_bytes()), 'revision')
    check(checksum(out / 'tokens.npy') == m['tokens_sha256'], 'tokens checksum')
    check(checksum(out / 'documents.jsonl') == m['documents_sha256'], 'document checksum')
    t = np.load(out / 'tokens.npy', mmap_mode='r', allow_pickle=False)
    check(t.ndim == 1 and t.dtype == np.dtype('<i4') and t.size == m['num_tokens'], 'array format')
    check(0 <= t.min() <= t.max() < 153376, 'vocabulary')
    docs = [json.loads(line) for line in (out / 'documents.jsonl').read_bytes().splitlines()]
    check(len(docs) == m['num_documents'] == 1600, 'unexpected sample size')
    batches = pq.ParquetFile(args.shard).iter_batches(100, columns=['id', 'text'])
    pos = 0
    for base in range(0, 1600, 100):
        batch = next(batches)
        check(len(batch) == 100, 'incomplete batch')
        for i, row in enumerate(batch.to_pylist(), base):
            d = docs[i]
            check(d['row'] == i and row['id'] == d['id'], f'wrong id at row {i}')
            check(hashlib.sha256(row['text'].encode()).hexdigest() == d['text_sha256'], f'wrong text at row {i}')
            check(d['start'] == pos and d['length'] > 0, f'noncontiguous row {i}')
            pos += d['length']
            check(t[pos] == 45892, f'bad EOS at row {i}')
            pos += 1
    check(pos == len(t), 'unexplained trailing data')
    blocks = np.lib.stride_tricks.sliding_window_view(t, 4097)[::4096]
    check(len(blocks) == m['block_count'] == m['train_blocks'] + 1, 'wrong block count')
    check(len(t) - 4096 * len(blocks) - 1 == m['discarded_tail_tokens'], 'wrong tail')
    check(np.array_equal(blocks[:-1, -1], blocks[1:, 0]), 'bad boundary stride')
    for key, v in [('input', blocks[0, :-1]), ('label', blocks[0, 1:])]:
        check(hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() == m[f'holdout_{key}_i64_sha256'], key)
    print(json.dumps(dict(status='passed', docs=len(docs), tokens=len(t), training_blocks=len(blocks)-1,
                          manifest_sha256=checksum(out / 'manifest.json'))))


if __name__ == '__main__':
    main()
