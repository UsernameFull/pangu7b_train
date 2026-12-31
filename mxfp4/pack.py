"""Build and fingerprint the fixed Pangu CLM stream. No shuffle or deduplication."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm
from fetch import URL, SHA, SIZE, digest

TOKENIZER = "6b16f1558c0cd4ae6ef1a2c605713be0a514f50e1ce2d2c878979ce988c148ec"
# SHA-256 of the text-only JSONL projection, excluding Qwen's source metadata.
QWEN_TEXT = "a8b3636daf73bd6b6575eca2346b285df48822946f1b2047e748a3bfa7d09101"
STEPS, WORLD, ACC, SEQ = 1000, 8, 8, 4096
COUNT = STEPS * WORLD * ACC * SEQ + 1
PROBE_COUNT = 100 * WORLD * ACC * SEQ + 1


def holdout(parquet, tok, dst, start, threads):
    """The RSI local probe begins at the next complete document after train."""
    stop = count = 0
    tmp = dst / 'holdout.partial'
    with tmp.open('wb') as f:
        for group in range(parquet.num_row_groups):
            prev = stop
            stop += parquet.metadata.row_group(group).num_rows
            if stop <= start:
                continue
            texts = parquet.read_row_group(group, columns=['text']).column(0).to_pylist()
            tokens = []
            for ids in tok.encode(texts[max(0,start-prev):], out_type=int, num_threads=threads,
                                  add_bos=False, add_eos=False, enable_sampling=False):
                ids.append(45892)
                tokens.extend(ids)
            n = min(len(tokens), PROBE_COUNT-count)
            f.write(np.asarray(tokens[:n],dtype='<i4').tobytes())
            count += n
            if count == PROBE_COUNT:
                break
    if count != PROBE_COUNT:
        raise ValueError("Incomplete local probe")
    tmp.replace(dst / 'holdout.i32')
    return digest(dst / 'holdout.i32')


def describe(path):
    if path.stat().st_size != 4 * COUNT:
        raise ValueError("Incorrect packed length")
    ids = np.memmap(path, dtype="<i4", mode="r")
    if ids.min() < 0 or ids.max() >= 153376:
        raise ValueError("Token outside vocabulary")
    ranks = []
    for rank in range(WORLD):
        h = hashlib.sha256()
        for arr in (ids[:-1], ids[1:]):
            view = arr.reshape(STEPS, WORLD, ACC, SEQ)[:, rank]
            h.update(np.ascontiguousarray(view))
        ranks.append(h.hexdigest())
    return dict(train_sha256=digest(path), rank_sha256=ranks,
                prefix_100_sha256=hashlib.sha256(ids[:100*WORLD*ACC*SEQ+1]).hexdigest(),
                train_bytes=path.stat().st_size, stream_tokens=COUNT,
                steps=STEPS, world=WORLD, accumulation=ACC, micro_batch=1, sequence=SEQ)


def pack(src, tok_path, dst, threads):
    if src.stat().st_size != SIZE or digest(src) != SHA or digest(tok_path) != TOKENIZER:
        raise ValueError("Source or tokenizer SHA-256 mismatch")
    tok = spm.SentencePieceProcessor(model_file=str(tok_path))
    if tok.vocab_size() != 153376 or tok.id_to_piece(45892) != "[unused10]":
        raise ValueError("Unexpected vocabulary or EOS")
    dst.mkdir(parents=True, exist_ok=True)
    out = dst / "train.i32"
    if out.exists() or (dst / "data.json").exists() or (dst / "holdout.i32").exists():
        raise FileExistsError("Use a new output directory or --check")
    parquet = pq.ParquetFile(src)
    tmp = dst / "train.partial"
    rows = used = 0
    prefix = hashlib.sha256()
    with tmp.open("wb") as f:
        for batch in parquet.iter_batches(batch_size=1024, columns=["text"], use_threads=False):
            texts = batch.column(0).to_pylist()
            if any(not isinstance(t, str) for t in texts):
                raise ValueError(f"Null or malformed text in batch starting at row {rows+1}")
            encoded = tok.encode(texts, out_type=int, num_threads=threads,
                                 add_bos=False, add_eos=False, enable_sampling=False)
            packed = []
            for text, ids in zip(texts, encoded, strict=True):
                rows += 1
                if rows <= 61965:
                    prefix.update((json.dumps({"text": text}, ensure_ascii=False)+"\n").encode())
                ids.append(45892)
                take = min(COUNT-used, len(ids))
                packed.extend(ids[:take])
                used += take
                if used == COUNT:
                    tail = len(ids)-take
                    break
            f.write(np.asarray(packed, dtype="<i4").tobytes())
            if rows % 16384 == 0 or used == COUNT:
                print(f"rows={rows}, tokens={used}", flush=True)
            if used == COUNT:
                break
    if used != COUNT or prefix.hexdigest() != QWEN_TEXT:
        raise ValueError("Incomplete or reordered source text")
    meta = dict(url=URL, parquet_sha256=SHA, parquet_bytes=SIZE, tokenizer_sha256=TOKENIZER,
                eos=45892, first_row=1, last_row=rows, rows=rows, deduplicated=False,
                shuffle=False, last_row_tokens_used=take, last_row_tokens_discarded=tail,
                prefix_61965_jsonl_sha256=prefix.hexdigest(),
                matches_qwen_text_prefix=prefix.hexdigest()==QWEN_TEXT, **describe(tmp))
    meta['holdout_sha256'] = holdout(parquet, tok, dst, rows, threads)
    tmp.replace(out)
    (dst/"data.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--check", type=Path, help="Compare the packed stream to a frozen manifest")
    a = p.parse_args()
    if a.check:
        meta = json.loads(a.check.read_bytes())
        observed = describe(a.folder/"train.i32")
        observed['holdout_sha256'] = digest(a.folder/"holdout.i32")
        bad = [k for k, v in observed.items() if meta.get(k) != v]
        if bad:
            raise ValueError(f"Replay mismatch: {bad}")
        print("Verified stream, 100-step prefix and eight rank fingerprints")
    else:
        pack(a.folder/"000_00000.parquet", a.tokenizer or a.folder/"tokenizer.model",
             a.folder, a.threads)
