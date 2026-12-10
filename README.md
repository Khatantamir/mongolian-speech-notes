# Mongolian speech → meeting notes, measured

[![CI](https://github.com/Khatantamir/mongolian-speech-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/Khatantamir/mongolian-speech-notes/actions/workflows/ci.yml)

An open, reproducible version of the pipeline I run in production: a recorded
meeting in Mongolian goes in, and structured notes come out (summary, decisions,
action items with owner and deadline). The production system handles about 30
meetings a month.

The usual way to build this is to chain Whisper and an LLM and hope for the best.
This repo measures each stage instead:

1. **Which speech model should transcribe Mongolian?** I benchmark 11 Whisper
   models on Google FLEURS (Mongolian test set): six stock OpenAI sizes
   and five community fine-tunes from the Hugging Face Hub. All run on
   the same CPU backend and report WER/CER with bootstrap confidence intervals.
2. **How do transcription errors propagate into the notes?** I score
   action-item extraction against hand-labelled meetings while injecting
   controlled ASR noise. The LLMs are open-weight models running fully offline,
   with no API key and no data leaving the machine.

## Results

### 1. Speech recognition: stock Whisper does not work for Mongolian, but fine-tunes do

200 utterances (36.6 min) were drawn at random, with a fixed seed, from the FLEURS
`mn_mn` test set. Every model heard exactly the same audio. Decoding ran on a
4-vCPU GitHub runner with CTranslate2 int8 and beam search 5. WER is corpus-level
with 95% bootstrap CIs over utterances. RTF is decode time ÷ audio length, so
values below 1 are faster than real time.

| Model | Params | WER (95% CI) | CER | Output in Cyrillic | RTF (CPU) |
|---|---|---|---|---|---|
| `Tsedee/whisper-large-v3-turbo-mn-2` ⚠️ | 809M | **7.6%** (5.5–9.9) | 6.1% | 100% | 0.45 |
| `Blgn94/whisper-small-mn-v3` ⚠️ | 244M | 10.5% (8.7–12.5) | 5.7% | 100% | **0.34** |
| `bayartsogt/whisper-large-v2-mn-13` | 1.55B | 20.8% (18.7–23.0) | 10.1% | 100% | 1.82 |
| `bayartsogt/whisper-medium-mn-10` | 769M | 22.7% (20.3–24.9) | 11.1% | 100% | 1.12 |
| `bayartsogt/whisper-small-mn-12` | 244M | 32.1% (29.4–34.8) | 13.7% | 100% | 0.46 |
| OpenAI `large-v3` | 1.55B | 87.5% (84.6–91.1) | 39.1% | 100% | 2.49 |
| OpenAI `large-v3-turbo` | 809M | 95.1% (92.8–98.1) | 56.2% | 97% | 1.19 |
| OpenAI `medium` | 769M | 108.3% | 75.9% | 74% | 1.10 |
| OpenAI `small` | 244M | 117.0% | 100.9% | 0% | 0.53 |
| OpenAI `base` / `tiny` | 74M / 39M | 200% / 195% | 111% / 133% | 1% | 0.14 / 0.07 |

![WER vs speed](results/asr_wer_vs_speed.png)

What this shows:

- **Stock Whisper is not usable for Mongolian.** Even `large-v3` gets 7 of 8
  words wrong. The smaller models do not produce Mongolian at all, even with
  `language="mn"` forced. `tiny` and `base` answer in Latin transliteration
  (`"Raman Tismin, keate, fig…"` for `романтизм нь гёте фихте…`), and `small`
  falls into repetition loops of non-Cyrillic characters. WER above 100% comes
  from these insertions.
- **Fine-tuning matters more than size.** The 244M-parameter
  `bayartsogt/whisper-small-mn-12` is **2.7× more accurate than OpenAI
  `large-v3`** (32% vs 87.5% WER) while decoding **5× faster**. It also needs no
  GPU: 0.46× real time on 4 CPU cores. A 1-hour meeting is transcribed in about
  30 minutes on a laptop-class machine.
- **Language ID is not the problem.** Auto-detection picked Mongolian for 193 of
  200 clips (`small`, autolang run), and forcing `mn` did not help (117% vs 116%
  WER). The bottleneck is the acoustic/language model, not language selection.

**Contamination check (⚠️).** Two fine-tunes score suspiciously well, so I also
ran three of them on 200 FLEURS *train* clips. A model that trained on FLEURS
train but never saw test should score clearly better on train:

| Model | WER on FLEURS train | WER on FLEURS test | Gap |
|---|---|---|---|
| `bayartsogt/whisper-small-mn-12` (declares FLEURS train) | 19.8% | 32.1% | **+12.3 pts**: test is held out ✅ |
| `Blgn94/whisper-small-mn-v3` | 12.1% | 10.5% | −1.6 pts |
| `Tsedee/whisper-large-v3-turbo-mn-2` (no data card) | 8.0% | 7.6% | −0.4 pts |

The two top models show no train/test gap. Blgn94's own model card also reports
21.7% WER on FLEURS in its held-out split, which is twice what I measure on the
official test set. I cannot prove the test sentences were in their training data,
but I would not trust their test numbers without a fresh evaluation set. **The
bayartsogt models are the clean, comparable result.** For production I would pick
between `bayartsogt/whisper-medium-mn-10` and `Tsedee/…-turbo-mn-2` by
evaluating on our own recorded meetings, not on FLEURS.

### 2. Notes: speaker labels matter more than transcription errors

Each LLM read 6 hand-labelled meetings (20 gold action items). I tested
transcripts with and without speaker labels (raw ASR output has no labels) and
with simulated ASR word-error rates of 0%, 15% and 28%. An item counts only if
both the owner and the task match. Everything ran on CPU through Ollama, with no
API calls.

| LLM (local, Q4) | Speaker labels | ASR WER 0% | 15% | 28% | Mean F1 | Deadline correct* | Evidence grounded |
|---|---|---|---|---|---|---|---|
| Gemma 3 4B | yes | 0.58 | 0.62 | 0.48 | **0.56** | 58% | 100% |
| Gemma 3 4B | no | 0.42 | 0.34 | 0.33 | 0.36 | 57% | 97% |
| Qwen 2.5 7B | yes | 0.55 | 0.55 | 0.30 | 0.47 | 38% | 98% |
| Qwen 2.5 7B | no | 0.23 | 0.37 | 0.24 | 0.28 | 38% | 100% |

\*of matched items. Full per-condition table: [`results/notes_table.md`](results/notes_table.md).

![F1 vs WER](results/notes_f1_vs_wer.png)

What this shows (with only 20 gold items, so differences under about 0.1 F1 are
noise):

- **Removing speaker labels costs more than 28% ASR noise.** Without labels the
  model has to infer who owns a task from forms of address ("Сараа, чи…"), and
  F1 drops by 0.20 for both models. Speaker diarisation is therefore the next
  component worth building, ahead of a better ASR model.
- **Moderate ASR noise (~15% WER) barely hurts. Heavy noise (~28%) does.** This
  matches the ASR table: a fine-tuned model in the 20–30% WER range is about where
  extraction quality starts to degrade.
- **The grounding check stays quiet when it should.** 97–100% of extracted items
  quoted text that really is in the (noisy) transcript, so the ⚠️ flag is not
  crying wolf. It exists for the cases where a model invents a task, which is
  covered by unit tests.
- **"Valid JSON" is not the same as "worked".** Gemma 3 12B under Ollama's JSON
  mode returned schema-valid but *empty* notes for all 36 calls, which a pure
  schema check accepts as "no action items". The pipeline now treats an empty
  object as a failure and retries (unit-tested), and 12B is left out of the table.
- **Small local models are usable but not yet good enough to trust unattended.**
  About half of the items match. Unattended use needs a larger model, either the
  hosted Gemini this pipeline also supports or a bigger local one, or a human
  review step. Swapping the provider is a single flag.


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
pytest -q                                              # 24 unit tests, no network
python scripts/eval_asr.py --model fw:small --limit 200 # downloads FLEURS mn_mn
python scripts/report_asr.py
python scripts/eval_notes.py --provider openai --base-url http://localhost:11434/v1 --model gemma3:12b
python scripts/report_notes.py
```

The full benchmark runs on GitHub Actions CPU runners
([`eval-asr.yml`](.github/workflows/eval-asr.yml),
[`eval-asr-finetunes.yml`](.github/workflows/eval-asr-finetunes.yml),
[`eval-notes.yml`](.github/workflows/eval-notes.yml)). Every hypothesis is committed in
[`results/asr/`](results/asr) (one JSONL per model), so any number here can be
re-scored with `python scripts/report_asr.py`.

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
