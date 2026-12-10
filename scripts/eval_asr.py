"""Transcribe a fixed FLEURS mn_mn subset with one model; write per-utterance
JSONL so that scoring (report_asr.py) is separate from slow decoding.

    python scripts/eval_asr.py --model fw:small --limit 200
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from mnnotes.asr import load_asr
from mnnotes.fleurs import load_split


def slug(spec: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "_", spec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--data-dir", default="data/fleurs_mn")
    ap.add_argument("--out-dir", default="results/asr")
    args = ap.parse_args(argv)

    utts = load_split(Path(args.data_dir), args.split, args.limit)
    print(f"{len(utts)} utterances, {sum(u.seconds for u in utts)/60:.1f} min audio",
          flush=True)
    # FLEURS clips are < 30 s (~40 words); cap runaway repetition loops
    asr = load_asr(args.model, max_new_tokens=256)
    suffix = "" if args.split == "test" else f"@{args.split}"
    out = Path(args.out_dir) / f"{slug(args.model)}{suffix}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for i, u in enumerate(utts, 1):
            t = asr.transcribe(u.path)
            fh.write(json.dumps({
                "model": args.model, "split": args.split, "uid": u.uid, "ref": u.text, "hyp": t.text,
                "lang": t.language, "lang_prob": t.language_prob,
                "decode_s": round(t.seconds, 3), "audio_s": round(u.seconds, 3),
            }, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                print(f"  {i}/{len(utts)}  last: {t.text[:80]!r}", flush=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
