# Mongolian speech → meeting notes, measured

[![CI](https://github.com/Khatantamir/mongolian-speech-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/Khatantamir/mongolian-speech-notes/actions/workflows/ci.yml)

An open, reproducible version of the pipeline I run in production: a recorded
meeting in Mongolian goes in, and structured notes come out (summary, decisions,
action items with owner and deadline). The production system handles about 30
meetings a month.

The usual way to build this is to chain Whisper and an LLM and hope for the best.
This repo measures each stage instead:

1. **Which speech model should transcribe Mongolian?** I benchmark 11 Whisper
   variants on Google FLEURS (Mongolian test set). Five are the stock OpenAI
   sizes and five are community fine-tunes from the Hugging Face Hub. All run on
   the same CPU backend and report WER/CER with bootstrap confidence intervals.
2. **How do transcription errors propagate into the notes?** I score
   action-item extraction against hand-labelled meetings while injecting
   controlled ASR noise. The LLMs are open-weight models running fully offline,
   with no API key and no data leaving the machine.

<!--RESULTS-->

## Pipeline

```mermaid
flowchart LR
    A[Meeting audio] --> B[VAD + Whisper<br/>faster-whisper int8, CPU]
    B --> C[Transcript]
    C --> D[Chunk with overlap<br/>map]
    D --> E[LLM -> JSON<br/>validated by Pydantic<br/>1 retry with the error]
    E --> F[Deterministic merge<br/>fuzzy de-dup = reduce]
    F --> G[Grounding check<br/>evidence quote must exist in transcript]
    G --> H[Markdown / JSON notes]
```

Design decisions:

| Problem | Decision |
|---|---|
| LLMs return malformed or partial JSON | A Pydantic schema is the contract. Invalid output is sent back once with the validation error, and the item is rejected if it fails again. |
| Hallucinated tasks reach people's inboxes | Every action item must quote its evidence. Quotes not found in the transcript (fuzzy match, tolerant to ASR spelling noise) are flagged ⚠️. |
| 1-hour meetings exceed the context window or get expensive | Overlapping windows are extracted independently, then merged with a deterministic fuzzy de-duplication step instead of a second LLM call. |
| Vendor lock-in and data residency | Any OpenAI-compatible endpoint works: Ollama, vLLM, llama.cpp, OpenAI. Gemini is also supported. The benchmark runs entirely on local models. |
| Whisper on a low-resource language loops and retries | Benchmarks use a single beam-search pass with a token cap. Without it, temperature fallback multiplied decode time on bad outputs. |

## Usage

```bash
pip install -e ".[asr]"

# audio -> notes (local LLM through Ollama)
ollama pull gemma3:12b
mnnotes run meeting.m4a --asr fw:large-v3 \
    --provider openai --base-url http://localhost:11434/v1 --model gemma3:12b -o notes.md

# or with Gemini
export GEMINI_API_KEY=...
mnnotes run meeting.m4a --provider gemini -o notes.md
```

A fine-tuned Mongolian checkpoint from the Hub can be used with
`--asr ct2:<repo_id>`. It is converted to CTranslate2 int8 on first use. This
requires `pip install -e ".[hf]"`.

## Reproduce

```bash
pip install -e ".[asr,dev]"
pytest -q                                              # 22 unit tests, no network
python scripts/eval_asr.py --model fw:small --limit 200 # downloads FLEURS mn_mn
python scripts/report_asr.py
python scripts/eval_notes.py --provider openai --base-url http://localhost:11434/v1 --model gemma3:12b
python scripts/report_notes.py
```

The full benchmark runs on GitHub Actions CPU runners
([`eval-asr.yml`](.github/workflows/eval-asr.yml),
[`eval-asr-finetunes.yml`](.github/workflows/eval-asr-finetunes.yml),
[`eval-notes.yml`](.github/workflows/eval-notes.yml)). Raw per-utterance outputs
are pushed to `results/*` branches, so every number can be re-scored.

## Repository map

```
src/mnnotes/
  asr.py      faster-whisper / CTranslate2 / transformers backends behind one interface
  fleurs.py   FLEURS mn_mn download, seeded subset (no datasets loading script)
  metrics.py  Levenshtein WER/CER from scratch, corpus aggregation, bootstrap + paired bootstrap
  text.py     Mongolian Cyrillic normalisation, script check
  notes.py    schema, prompts, providers, chunk/merge, grounding, Markdown
  noise.py    controlled ASR-error injection (vowel confusions, drops, merges)
  cli.py      `mnnotes run | transcribe | notes`
scripts/      eval_asr.py, report_asr.py, eval_notes.py, report_notes.py
eval/meetings.json   6 hand-labelled Mongolian meetings, 20 gold action items
tests/        metric correctness (incl. property test vs. reference Levenshtein), schema/retry, grounding, noise, scorer
```

## Limitations

- FLEURS is read speech recorded with good microphones. Real meetings have
  overlapping speakers, far-field audio and code-switching, so expect higher
  WER than shown here.
- The notes benchmark is small: 6 meetings and 20 action items, written by me
  with fictional people and organisations. It can separate models and conditions
  that differ a lot, not ones that differ by a few points. The scorer is strict
  (owner and task stems must match), so paraphrases can be under-counted.
- Simulated ASR noise approximates Whisper's error profile (mostly vowel
  substitutions), but it is not identical to real recognition errors.
- Community fine-tunes may have seen FLEURS *train* sentences. Test sentences
  are disjoint, but the speakers may overlap.

Data: [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC-BY-4.0).
Models: OpenAI Whisper (MIT), community fine-tunes under their own licences,
Gemma and Qwen open weights.
