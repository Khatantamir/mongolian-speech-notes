"""Action-item extraction benchmark on hand-labelled Mongolian meetings.

For every meeting we run the LLM on the clean transcript and on versions with
simulated ASR errors, with and without speaker labels, and score the
extracted action items against gold (owner + task keywords, one-to-one).

    python scripts/eval_notes.py --provider gemini --model gemini-2.5-flash
    python scripts/eval_notes.py --provider openai --base-url http://127.0.0.1:8080/v1 --model local
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from mnnotes.metrics import corpus_rate, word_counts
from mnnotes.noise import corrupt, strip_speakers
from mnnotes.notes import GeminiLLM, OpenAICompatLLM, extract_notes
from mnnotes.text import normalize

NOISE = (0.0, 0.15, 0.30)


def _stem_hit(keyword: str, text_words: list[str]) -> bool:
    """Every word of ``keyword`` (written as a stem) starts some text word, so
    Mongolian case/verb endings do not break the match."""
    kw = normalize(keyword).split()
    return all(any(w.startswith(k) for w in text_words) for k in kw)


def owner_match(pred: str | None, gold: str) -> bool:
    if not pred:
        return False
    p, g = normalize(pred), normalize(gold)
    n = min(4, len(g))
    return any(tok[:n] == g[:n] for tok in p.split())


def match_items(pred, gold) -> list[tuple[int, int]]:
    """Greedy one-to-one matching: owner must match and at least half of the
    gold keywords must appear (stem prefix) in the predicted task/evidence."""
    pairs, used = [], set()
    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if pi in used or not owner_match(p.owner, g["owner"]):
                continue
            words = normalize(f"{p.task} {p.evidence}").split()
            hits = sum(_stem_hit(k, words) for k in g["keywords"])
            if hits * 2 >= len(g["keywords"]):
                pairs.append((pi, gi)); used.add(pi)
                break
    return pairs


def score(pred, gold) -> dict:
    pairs = match_items(pred, gold)
    due_ok = sum(1 for pi, gi in pairs if pred[pi].due and
                 normalize(gold[gi]["due"]).split()[0][:4] in normalize(pred[pi].due))
    return {"tp": len(pairs), "n_pred": len(pred), "n_gold": len(gold),
            "due_ok": due_ok,
            "grounded": sum(1 for p in pred if p.grounded), }


def make_llm(args):
    timeout = int(os.environ.get("LLM_TIMEOUT", "600"))
    if args.provider == "gemini":
        return GeminiLLM(args.model, timeout=timeout)
    return OpenAICompatLLM(args.model, base_url=args.base_url,
                           api_key=os.environ.get("OPENAI_API_KEY", "none"), timeout=timeout)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["gemini", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="https://api.openai.com/v1")
    ap.add_argument("--label", default=None, help="name in the results table")
    ap.add_argument("--data", default="eval/meetings.json")
    ap.add_argument("--out-dir", default="results/notes")
    args = ap.parse_args(argv)

    llm = make_llm(args)
    meetings = json.loads(Path(args.data).read_text(encoding="utf-8"))
    rows = []
    for speakers in (True, False):
        for wer in NOISE:
            agg = {"tp": 0, "n_pred": 0, "n_gold": 0, "due_ok": 0, "grounded": 0,
                   "failures": 0, "seconds": 0.0}
            realised = []
            for k, m in enumerate(meetings):
                clean = m["transcript"] if speakers else strip_speakers(m["transcript"])
                noisy = corrupt(clean, wer, seed=k)
                realised.append(word_counts(normalize(clean), normalize(noisy)))
                t0 = time.perf_counter()
                try:
                    notes = extract_notes(noisy, llm)
                    s = score(notes.action_items, m["gold"])
                except Exception as e:  # count, don't crash the benchmark
                    print(f"  ! {m['id']}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    s = {"tp": 0, "n_pred": 0, "n_gold": len(m["gold"]), "due_ok": 0,
                         "grounded": 0}
                    agg["failures"] += 1
                agg["seconds"] += time.perf_counter() - t0
                for key in s:
                    agg[key] += s[key]
            p = agg["tp"] / agg["n_pred"] if agg["n_pred"] else 0.0
            r = agg["tp"] / agg["n_gold"]
            row = {"model": args.label or args.model, "speakers": speakers,
                   "target_wer": wer, "realised_wer": corpus_rate(realised),
                   "precision": p, "recall": r,
                   "f1": 2 * p * r / (p + r) if p + r else 0.0,
                   "due_acc": agg["due_ok"] / agg["tp"] if agg["tp"] else 0.0,
                   "grounded": agg["grounded"] / agg["n_pred"] if agg["n_pred"] else 0.0,
                   **agg}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out = Path(args.out_dir) / f"{(args.label or args.model).replace('/', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
