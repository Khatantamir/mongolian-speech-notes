"""Transcript -> structured meeting notes with an LLM.

Design choices that matter in production:

* **Schema first.** The model must return JSON matching :class:`MeetingNotes`;
  output that fails validation is sent back once with the validation error.
* **Grounding.** Every action item carries an ``evidence`` quote. Quotes that
  cannot be found in the transcript are flagged, so hallucinated tasks are
  visible instead of silently reaching people's inboxes.
* **Long meetings.** Transcripts are split into overlapping windows (map), and
  results are merged deterministically with fuzzy de-duplication (reduce),
  so cost grows linearly and no single call exceeds the context budget.
* **Provider-agnostic.** Anything implementing :class:`LLM` works; Gemini and
  OpenAI-compatible HTTP clients are included, plus a fake for tests.
"""
from __future__ import annotations

import json
import os
from difflib import SequenceMatcher
from typing import Protocol

import requests
from pydantic import BaseModel, Field, ValidationError

from .text import normalize


class ActionItem(BaseModel):
    task: str = Field(description="What has to be done, in Mongolian")
    owner: str | None = Field(None, description="Person responsible, as named in the meeting")
    due: str | None = Field(None, description="Deadline exactly as said, e.g. 'баасан гараг'")
    evidence: str = Field(description="Short verbatim quote from the transcript")
    grounded: bool | None = Field(None, description="Set by the pipeline, not the model")


class MeetingNotes(BaseModel):
    summary: list[str] = Field(default_factory=list, description="3-6 bullet points")
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


SYSTEM = """Чи хурлын тэмдэглэл хөтлөгч. Өгөгдсөн транскрипт нь автомат яриа таних
системээс гарсан тул алдаатай үг байж болно. Зөвхөн транскриптэд байгаа зүйлийг бич,
юу ч зохиож болохгүй.

Дүрэм:
- action_items: хэн нэгэн тодорхой ажил хийхээр тохирсон, эсвэл хариуцсан бол л оруул.
- owner: транскриптэд нэрлэгдсэн хүний нэр. Тодорхойгүй бол null.
- due: хугацааг яг хэлсэн хэлбэрээр нь. Хэлээгүй бол null.
- evidence: тухайн ажлыг нотлох транскриптээс шууд авсан богино ишлэл (20 үгээс бага).
- Бүх текст монгол хэлээр.
Зөвхөн JSON буцаа, дараах бүтэцтэй: {schema}"""


class LLM(Protocol):
    def complete_json(self, system: str, user: str) -> str: ...


# ---------------------------------------------------------------- providers
def _post(url: str, *, retries: int = 3, backoff: float = 2.0, **kw) -> dict:
    """POST with exponential backoff on 429 / 5xx / connection errors."""
    import time

    for attempt in range(retries + 1):
        try:
            r = requests.post(url, **kw)
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            resp = getattr(e, "response", None)
            retryable = resp is None or resp.status_code == 429 or resp.status_code >= 500
            if attempt == retries or not retryable:
                raise
            time.sleep(backoff * 2 ** attempt)
    raise AssertionError("unreachable")


class GeminiLLM:
    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None,
                 temperature: float = 0.0, timeout: int = 120):
        self.model = model
        self.key = api_key or os.environ["GEMINI_API_KEY"]
        self.temperature = temperature
        self.timeout = timeout

    def complete_json(self, system, user):
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model}:generateContent")
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.temperature,
                                 "responseMimeType": "application/json"},
        }
        data = _post(url, json=body, timeout=self.timeout,
                     headers={"x-goog-api-key": self.key})
        return data["candidates"][0]["content"]["parts"][0]["text"]


class OpenAICompatLLM:
    """Any /v1/chat/completions endpoint (OpenAI, Ollama, vLLM, OpenRouter...)."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key: str | None = None, timeout: int = 120):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

    def complete_json(self, system, user):
        data = _post(
            f"{self.base_url}/chat/completions", timeout=self.timeout,
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.model, "temperature": 0,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]})
        return data["choices"][0]["message"]["content"]


# ---------------------------------------------------------------- helpers
def _strip_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.rsplit("```", 1)[0]
    return s.strip()


def parse_notes(raw: str) -> MeetingNotes:
    return MeetingNotes.model_validate(json.loads(_strip_fences(raw)))


def is_grounded(evidence: str, transcript: str, threshold: float = 0.8) -> bool:
    """True if ``evidence`` (normalised) appears in the transcript, allowing
    small differences: best fuzzy match over same-length word windows."""
    ev, tr = normalize(evidence).split(), normalize(transcript).split()
    if not ev:
        return False
    if " ".join(ev) in " ".join(tr):
        return True
    n = len(ev)
    target = " ".join(ev)
    best = 0.0
    for i in range(max(1, len(tr) - n + 1)):
        best = max(best, SequenceMatcher(None, target, " ".join(tr[i:i + n])).ratio())
        if best >= threshold:
            return True
    return False


def chunk_text(text: str, max_words: int = 1500, overlap: int = 150) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words) - overlap, step)]


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def merge(parts: list[MeetingNotes], dup_threshold: float = 0.75) -> MeetingNotes:
    """Deterministic reduce step: concatenate and drop near-duplicates (the
    overlap between windows produces the same item twice)."""
    out = MeetingNotes()

    def add_unique(dst: list[str], items: list[str]):
        for it in items:
            if all(_similar(it, d) < dup_threshold for d in dst):
                dst.append(it)

    for p in parts:
        add_unique(out.summary, p.summary)
        add_unique(out.decisions, p.decisions)
        add_unique(out.open_questions, p.open_questions)
        for a in p.action_items:
            dup = next((b for b in out.action_items
                        if _similar(a.task, b.task) >= dup_threshold
                        and (a.owner or "") == (b.owner or "")), None)
            if dup is None:
                out.action_items.append(a)
            else:  # keep the more specific version
                dup.due = dup.due or a.due
    return out


# ---------------------------------------------------------------- pipeline
def extract_notes(transcript: str, llm: LLM, max_words: int = 1500,
                  retries: int = 1) -> MeetingNotes:
    system = SYSTEM.format(schema=json.dumps(MeetingNotes.model_json_schema(),
                                             ensure_ascii=False))
    parts = []
    for chunk in chunk_text(transcript, max_words):
        user = f"Транскрипт:\n\"\"\"\n{chunk}\n\"\"\""
        raw = llm.complete_json(system, user)
        for attempt in range(retries + 1):
            try:
                part = parse_notes(raw)
                if not (part.summary or part.decisions or part.action_items):
                    # Schema-valid but empty: JSON-constrained decoding can
                    # collapse to "{}". Treat it as a failure, not as "no tasks".
                    raise ValueError("empty notes object")
                parts.append(part)
                break
            except (json.JSONDecodeError, ValidationError, ValueError) as e:
                if attempt == retries:
                    raise
                raw = llm.complete_json(
                    system, user + f"\n\nӨмнөх хариу буруу байсан ({str(e)[:300]}). "
                                   "Зөвхөн зөв JSON буцаа.")
    notes = merge(parts)
    for a in notes.action_items:
        a.grounded = is_grounded(a.evidence, transcript)
    return notes


def to_markdown(n: MeetingNotes, title: str = "Хурлын тэмдэглэл") -> str:
    lines = [f"# {title}", "", "## Товч агуулга"]
    lines += [f"- {s}" for s in n.summary] or ["- —"]
    lines += ["", "## Шийдвэрүүд"] + ([f"- {d}" for d in n.decisions] or ["- —"])
    lines += ["", "## Хийх ажлууд", "", "| Ажил | Хариуцагч | Хугацаа | Нотолгоо |",
              "|---|---|---|---|"]
    for a in n.action_items:
        flag = "" if a.grounded is not False else " ⚠️ транскриптэд олдсонгүй"
        lines.append(f"| {a.task} | {a.owner or '—'} | {a.due or '—'} | “{a.evidence}”{flag} |")
    lines += ["", "## Нээлттэй асуултууд"] + ([f"- {q}" for q in n.open_questions] or ["- —"])
    return "\n".join(lines) + "\n"
