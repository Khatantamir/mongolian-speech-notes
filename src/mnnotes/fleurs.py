"""Download the Mongolian (mn_mn) split of Google FLEURS without the
``datasets`` loading script: the raw TSV transcripts plus the audio tarball.

FLEURS is CC-BY-4.0. Audio is read sentences (not spontaneous meetings), so
scores here are an optimistic lower bound on error for real meeting audio.
"""
from __future__ import annotations

import csv
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/mn_mn"


@dataclass(frozen=True)
class Utterance:
    uid: str
    path: Path
    text: str          # normalised FLEURS transcription
    raw_text: str      # original casing / punctuation
    seconds: float


def _get(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    tmp.rename(dest)
    return dest


def parse_tsv(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for rec in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(rec) < 6:
                continue
            rows.append({
                "uid": rec[0], "file": rec[1], "raw": rec[2],
                "text": rec[3], "samples": int(rec[-2]),
            })
    return rows


def load_split(root: Path, split: str = "test", limit: int | None = None,
               seed: int = 13) -> list[Utterance]:
    """Download (cached) and return utterances; ``limit`` draws a fixed,
    seeded random subset so every model sees the same audio."""
    root = Path(root)
    tsv = _get(f"{BASE}/{split}.tsv", root / f"{split}.tsv")
    tgz = _get(f"{BASE}/audio/{split}.tar.gz", root / f"{split}.tar.gz")
    audio_dir = root / "audio" / split
    if not audio_dir.exists():
        audio_dir.mkdir(parents=True)
        with tarfile.open(tgz) as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".wav"):
                    m.name = Path(m.name).name  # flatten, no path traversal
                    tf.extract(m, audio_dir)
    rows = parse_tsv(tsv)
    # FLEURS repeats a sentence once per speaker; keep each recording
    utts = [Utterance(f"{r['uid']}_{Path(r['file']).stem}", audio_dir / r["file"],
                      r["text"], r["raw"], r["samples"] / 16000)
            for r in rows if (audio_dir / r["file"]).exists()]
    utts.sort(key=lambda u: u.uid)
    if limit and limit < len(utts):
        utts = random.Random(seed).sample(utts, limit)
        utts.sort(key=lambda u: u.uid)
    return utts
