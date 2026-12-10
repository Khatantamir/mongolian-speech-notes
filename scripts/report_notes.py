"""Aggregate results/notes/*.json into a table and an F1-vs-ASR-error chart."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(results="results"):
    res = Path(results)
    rows = [r for f in sorted((res / "notes").glob("*.json"))
            for r in json.loads(f.read_text(encoding="utf-8"))]
    for r in rows:  # older runs stored only the count
        r.setdefault("grounded_rate", r["grounded"] / r["n_pred"] if r["n_pred"] else 0.0)
    if not rows:
        print("no results"); return 1
    lines = ["| LLM | Speaker labels | Simulated ASR WER | Precision | Recall | F1 | Deadline correct | Evidence grounded | Failed calls |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['model']} | {'yes' if r['speakers'] else 'no'} | {r['realised_wer']:.0%} "
            f"| {r['precision']:.0%} | {r['recall']:.0%} | **{r['f1']:.2f}** "
            f"| {r['due_acc']:.0%} | {r['grounded_rate']:.0%} | {r['failures']} |")
    (res / "notes_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    models = list(dict.fromkeys(r["model"] for r in rows))
    for ax, spk in zip(axes, (True, False)):
        for m in models:
            pts = sorted((r["realised_wer"], r["f1"]) for r in rows
                         if r["model"] == m and r["speakers"] == spk)
            ax.plot([100 * x for x, _ in pts], [y for _, y in pts], "o-", label=m)
        ax.set_title("with speaker labels" if spk else "raw ASR text (no speaker labels)")
        ax.set_xlabel("Word error rate injected into transcript (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Action-item F1")
    axes[0].set_ylim(0, 1)
    axes[1].legend(fontsize=8)
    fig.suptitle("How transcription errors propagate into meeting notes")
    fig.tight_layout()
    fig.savefig(res / "notes_f1_vs_wer.png", dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
