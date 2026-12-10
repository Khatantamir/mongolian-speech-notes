"""Command line entry point.

    mnnotes run meeting.m4a --asr ct2:<repo> --provider gemini -o notes.md
    mnnotes transcribe meeting.m4a --asr fw:large-v3 -o transcript.txt
    mnnotes notes transcript.txt --provider openai --base-url http://localhost:8080/v1 --model local
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_ASR = "fw:large-v3"


def _llm(args):
    from .notes import GeminiLLM, OpenAICompatLLM

    if args.provider == "gemini":
        return GeminiLLM(args.model or "gemini-2.5-flash")
    return OpenAICompatLLM(args.model or "gpt-4o-mini", base_url=args.base_url,
                           api_key=os.environ.get("OPENAI_API_KEY", "none"))


def _transcribe(path: str, spec: str) -> str:
    from .asr import load_asr

    asr = load_asr(spec, vad=True)  # VAD skips silence in long recordings
    t = asr.transcribe(path)
    print(f"[asr] {len(t.text.split())} words in {t.seconds:.0f}s", file=sys.stderr)
    return t.text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mnnotes")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def llm_args(p):
        p.add_argument("--provider", choices=["gemini", "openai"], default="gemini")
        p.add_argument("--model")
        p.add_argument("--base-url", default="https://api.openai.com/v1")
        p.add_argument("--json", action="store_true", help="write JSON instead of Markdown")

    p = sub.add_parser("transcribe"); p.add_argument("audio")
    p.add_argument("--asr", default=DEFAULT_ASR); p.add_argument("-o", "--out")
    p = sub.add_parser("notes"); p.add_argument("transcript"); llm_args(p)
    p.add_argument("-o", "--out")
    p = sub.add_parser("run"); p.add_argument("audio"); llm_args(p)
    p.add_argument("--asr", default=DEFAULT_ASR); p.add_argument("-o", "--out")
    args = ap.parse_args(argv)

    from .notes import extract_notes, to_markdown

    if args.cmd == "transcribe":
        text = _transcribe(args.audio, args.asr)
    else:
        transcript = (Path(args.transcript).read_text(encoding="utf-8")
                      if args.cmd == "notes" else _transcribe(args.audio, args.asr))
        notes = extract_notes(transcript, _llm(args))
        text = (json.dumps(notes.model_dump(), ensure_ascii=False, indent=2)
                if args.json else to_markdown(notes))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
