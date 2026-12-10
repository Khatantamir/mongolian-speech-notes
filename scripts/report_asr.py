"""Score every results/asr/*.jsonl file: WER/CER with bootstrap CIs, speed,
language-ID accuracy, script check; writes results/asr_summary.json, a
markdown table and a WER-vs-speed chart."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from mnnotes.metrics import (bootstrap_ci, char_counts, corpus_rate,
                             paired_bootstrap, word_counts)
from mnnotes.text import cyrillic_share, normalize


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]


def score(rows: list[dict]) -> dict:
    w = [word_counts(normalize(r["ref"]), normalize(r["hyp"])) for r in rows]
    c = [char_counts(normalize(r["ref"]), normalize(r["hyp"])) for r in rows]
    tot_sub = sum(x.sub for x in w); tot_del = sum(x.dele for x in w)
    tot_ins = sum(x.ins for x in w); ref = sum(x.ref_len for x in w)
    audio = sum(r["audio_s"] for r in rows); dec = sum(r["decode_s"] for r in rows)
    return {
        "model": rows[0]["model"], "n": len(rows), "audio_min": audio / 60,
        "wer": corpus_rate(w), "wer_ci": bootstrap_ci(w),
        "cer": corpus_rate(c), "cer_ci": bootstrap_ci(c),
        "sub": tot_sub / ref, "del": tot_del / ref, "ins": tot_ins / ref,
        "rtf": dec / audio,
        "lang_mn": sum(r["lang"] == "mn" for r in rows) / len(rows),
        "cyrillic": sum(cyrillic_share(r["hyp"]) for r in rows) / len(rows),
        "_w": w,
    }


def main(results="results"):
    res = Path(results)
    files = sorted(f for f in (res / "asr").glob("*.jsonl") if "@" not in f.name)
    if not files:
        print("no results"); return 1
    scored = [score(load(f)) for f in files]
    uids = [set(r["uid"] for r in load(f)) for f in files]
    assert all(u == uids[0] for u in uids), "models were run on different utterances"
    scored.sort(key=lambda s: s["wer"])
    best = scored[0]
    for s in scored:
        s["p_best_better"] = None if s is best else paired_bootstrap(best["_w"], s["_w"])
    summary = [{k: v for k, v in s.items() if not k.startswith("_")} for s in scored]
    (res / "asr_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    lines = ["| Model | WER (95% CI) | CER | Sub / Del / Ins | Output in Cyrillic | RTF (CPU) |",
             "|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(
            f"| `{s['model']}` | {s['wer']:.1%} ({s['wer_ci'][0]:.1%}–{s['wer_ci'][1]:.1%}) "
            f"| {s['cer']:.1%} | {s['sub']:.0%} / {s['del']:.0%} / {s['ins']:.0%} "
            f"| {s['cyrillic']:.0%} | {s['rtf']:.2f} |")
    (res / "asr_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8))
    short = {"bayartsogt/whisper-small-mn-12": "bayartsogt small-mn",
             "bayartsogt/whisper-medium-mn-10": "bayartsogt medium-mn",
             "bayartsogt/whisper-large-v2-mn-13": "bayartsogt large-v2-mn",
             "Blgn94/whisper-small-mn-v3": "Blgn94 small-mn ⚠",
             "Tsedee/whisper-large-v3-turbo-mn-2": "Tsedee turbo-mn ⚠"}
    offsets = {"small+autolang": (-62, 8), "small": (6, -12), "bayartsogt medium-mn": (-50, -14),
               "bayartsogt large-v2-mn": (-45, 9), "Blgn94 small-mn ⚠": (-20, 9),
               "Tsedee turbo-mn ⚠": (8, -10), "bayartsogt small-mn": (8, 3)}
    for s in summary:
        name = s["model"].split(":", 1)[1]
        stock = s["model"].startswith("fw:")
        label = short.get(name, name)
        color = "#8d99ae" if stock else ("#e07a5f" if "⚠" in label else "#2a6f97")
        ax.errorbar(s["rtf"], s["wer"] * 100,
                    yerr=[[100 * (s["wer"] - s["wer_ci"][0])], [100 * (s["wer_ci"][1] - s["wer"])]],
                    fmt="o", capsize=3, color=color)
        ax.annotate(label, (s["rtf"], s["wer"] * 100), textcoords="offset points",
                    xytext=offsets.get(label, (6, 4)), fontsize=8, color=color)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in
                       [("#8d99ae", "OpenAI stock"), ("#2a6f97", "Mongolian fine-tune"),
                        ("#e07a5f", "fine-tune, possible test contamination")]],
              fontsize=8, loc="upper right")
    ax.set_xscale("log")
    ax.set_xlabel("Real-time factor on CPU (lower = faster, log scale)")
    ax.set_ylabel("WER % on FLEURS mn_mn (lower = better)")
    ax.set_title("Mongolian ASR: accuracy vs speed")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / "asr_wer_vs_speed.png", dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
