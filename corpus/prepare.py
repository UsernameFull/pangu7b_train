"""CPU only: verify the pinned shard, extract its exact prefix, pack and audit it."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from importlib.metadata import version
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

DOCS, STRIDE, EOS, VOCAB = 1600, 4096, 45892, 153376
HF_REV = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
SHARD_SHA = 'b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871'
MODEL_HASHES = {
    'tokenization_openpangu.py': 'c98602d6d1f61792a8bd3393972bbbe7409a205c0bb6299394c74287c26bd723',
    'tokenizer.model': '6b16f1558c0cd4ae6ef1a2c605713be0a514f50e1ce2d2c878979ce988c148ec',
    'tokenizer_config.json': 'acb88eac57f8765fedf34e9c10bc16d55c46f0902b0fea74fbf041daca2667ae',
    'special_tokens_map.json': 'b34cf5e7c7660889303b6e2d0a346c440356385c9db551d06f6615cf9fc600d1',
    'config.json': '8e300541888d68a6148d18720fa6b2df48f71e2e1606026d55b30af6dcb2ba37',
}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_shard(path):
    src = json.loads(Path(__file__).with_name('source.json').read_text('utf-8'))
    hf, mirror = src['first_file'], src['mirror_file']
    require(src['dataset'] == 'HuggingFaceFW/fineweb-edu' and src['revision'] == HF_REV
            and src['config'] == 'sample-10BT' and src['split'] == 'train', 'wrong dataset')
    require(hf['path'] == mirror['Path'] == 'sample/10BT/000_00000.parquet', 'wrong shard')
    require(hf['size'] == mirror['Size'] == path.stat().st_size == 2152819114, 'wrong size')
    require(hf['lfs']['oid'] == mirror['Sha256'] == SHARD_SHA == digest(path), 'wrong SHA256')
    return src


def records(path):
    file = pq.ParquetFile(path)
    require(file.metadata.num_rows >= DOCS, 'not enough records')
    i = 0
    for batch in file.iter_batches(batch_size=DOCS, columns=['id', 'text'], use_threads=False):
        for doc in batch.to_pylist():
            key, text = doc['id'], doc['text']
            require(isinstance(key, str) and key.strip(), f'missing id at row {i}')
            require(isinstance(text, str) and text.strip(), f'empty text at row {i}')
            yield i, key, text
            i += 1
            if i == DOCS:
                return
    raise ValueError('incomplete prefix')


def load_tokenizer(model):
    for name, expected in MODEL_HASHES.items():
        require(digest(model / name) == expected, f'unexpected model asset {name}')
    # Only the reviewed tokenizer module is imported, not the repository's model code.
    spec = importlib.util.spec_from_file_location('tokenization_openpangu', model / 'tokenization_openpangu.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok = module.PanguTokenizer.from_pretrained(str(model), local_files_only=True)
    require(tok.eos_token_id == EOS, 'EOS mismatch')
    return tok


def pack(docs, tok):
    stream, index = [], []
    for i, key, text in docs:
        ids = tok.encode(text, add_special_tokens=False, truncation=False)
        require(ids and min(ids) >= 0 and max(ids) < VOCAB, f'bad token ids at {i}')
        index.append(dict(row=i, id=key, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                          start=len(stream), length=len(ids)))
        stream.extend(ids)
        stream.append(EOS)
    require(len(index) == DOCS, 'wrong document count')
    return np.asarray(stream, dtype='<i4'), index


def build(shard, model, stage):
    src = verify_shard(shard)
    tok = load_tokenizer(model)
    tokens, docs = pack(records(shard), tok)
    count, tail = divmod(tokens.size - 1, STRIDE)
    require(count >= 65, 'not enough complete blocks for holdout + 1 update')
    np.save(stage / 'tokens.npy', tokens, allow_pickle=False)
    with (stage / 'documents.jsonl').open('w', encoding='utf-8', newline='\n') as f:
        for doc in docs:
            print(json.dumps(doc, separators=(',', ':')), file=f)
    manifest = dict(
        source=src, num_documents=len(docs), unique_ids=len({doc['id'] for doc in docs}),
        row_range_inclusive=[0, DOCS - 1], model='FreedomIntelligence/openPangu-Embedded-7B',
        tokenizer_class=type(tok).__name__, model_assets_sha256=MODEL_HASHES,
        packages={p: version(p) for p in ('numpy', 'pyarrow', 'sentencepiece', 'transformers')},
        add_special_tokens=False, eos_token_id=EOS, eos_policy='append one per document',
        num_tokens=tokens.size, min_id=int(tokens.min()), max_id=int(tokens.max()),
        dtype=tokens.dtype.str, block_count=count, train_blocks=count - 1,
        holdout_block=0, training_block_ids_inclusive=[1, count - 1],
        stride=STRIDE, block_window_tokens=STRIDE + 1, discarded_tail_tokens=tail,
        padding_tokens=0, tokens_sha256=digest(stage / 'tokens.npy'),
        documents_sha256=digest(stage / 'documents.jsonl'), script_sha256=digest(Path(__file__)),
        holdout_input_i64_sha256=hashlib.sha256(tokens[:STRIDE].astype('<i8').tobytes()).hexdigest(),
        holdout_label_i64_sha256=hashlib.sha256(tokens[1:STRIDE+1].astype('<i8').tobytes()).hexdigest(),
    )
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=Path, default=Path('/work/data/000_00000.parquet'))
    parser.add_argument('--model', type=Path, default=Path('/work/model'))
    parser.add_argument('--out', type=Path, default=Path('/work/data'))
    parser.add_argument('--verify', action='store_true', help='rebuild and compare, do not publish')
    args = parser.parse_args()
    names = ('tokens.npy', 'documents.jsonl', 'manifest.json')
    if not args.verify and any((args.out / name).exists() for name in names):
        raise FileExistsError('refusing to overwrite existing data; pass --verify to compare')
    with TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp)
        manifest = build(args.shard, args.model, stage)
        for name in names:  # publish manifest last, after both data artifacts are complete
            if args.verify:
                require(digest(stage / name) == digest(args.out / name), f'mismatch: {name}')
            else:
                os.link(stage / name, args.out / name)
    print('verified' if args.verify else 'published', json.dumps(manifest))


if __name__ == '__main__':
    main()
