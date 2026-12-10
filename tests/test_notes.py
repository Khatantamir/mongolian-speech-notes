import json
import sys
from pathlib import Path

import pytest

from mnnotes.metrics import rate, word_counts
from mnnotes.noise import corrupt, strip_speakers
from mnnotes.notes import (ActionItem, MeetingNotes, chunk_text, extract_notes,
                           is_grounded, merge, parse_notes, to_markdown)
from mnnotes.text import normalize

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import eval_notes  # noqa: E402

MEETINGS = json.loads((Path(__file__).parents[1] / "eval/meetings.json").read_text("utf-8"))


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append(user)
        return self.replies.pop(0)


GOOD = json.dumps({
    "summary": ["Гаргалтыг даваа гарагт хийнэ"],
    "decisions": ["Гаргалт даваа гарагт"],
    "action_items": [{"task": "Төлбөрийн модулийн алдааг засна", "owner": "Сараа",
                      "due": "пүрэв гараг", "evidence": "тэр хоёр алдааг пүрэв гараг гэхэд засаад"},
                     {"task": "Зохиомол ажил", "owner": "Хэн нэгэн", "due": None,
                      "evidence": "энэ өгүүлбэр транскриптэд огт байхгүй"}],
    "open_questions": [],
}, ensure_ascii=False)


def test_extract_validates_and_flags_ungrounded_items():
    notes = extract_notes(MEETINGS[0]["transcript"], FakeLLM([GOOD]))
    assert [a.grounded for a in notes.action_items] == [True, False]
    md = to_markdown(notes)
    assert "Сараа" in md and "⚠️" in md


def test_invalid_json_is_retried_once_with_error():
    llm = FakeLLM(["not json", "```json\n" + GOOD + "\n```"])
    notes = extract_notes("Сараа: тэр хоёр алдааг пүрэв гараг гэхэд засаад", llm)
    assert len(llm.calls) == 2 and "буруу" in llm.calls[1]
    assert notes.action_items[0].owner == "Сараа"


def test_schema_violation_raises_after_retries():
    bad = json.dumps({"action_items": [{"owner": "Болд"}]})  # task/evidence missing
    with pytest.raises(Exception):
        extract_notes("текст", FakeLLM([bad, bad]))


def test_grounding_tolerates_asr_noise_but_not_invention():
    tr = "Би өнөөдөр багтаан серверийн ачааллын тайланг гаргаад группт илгээе"
    assert is_grounded("серверийн ачааллын тайланг гаргаад", tr)
    assert is_grounded("сервэрийн ачааллын тайланг гаргаад", tr)   # 1 vowel off
    assert not is_grounded("шинэ сервер худалдаж авна", tr)


def test_chunking_overlaps_and_merge_dedupes():
    words = [f"w{i}" for i in range(3000)]
    chunks = chunk_text(" ".join(words), max_words=1000, overlap=100)
    assert len(chunks) == 4 and chunks[1].split()[0] == "w900"
    a = ActionItem(task="Тайланг илгээх", owner="Болд", evidence="x")
    b = ActionItem(task="Тайлангаа илгээх", owner="Болд", due="баасан", evidence="y")
    c = ActionItem(task="Тайланг илгээх", owner="Сараа", evidence="z")
    merged = merge([MeetingNotes(action_items=[a]), MeetingNotes(action_items=[b, c])])
    assert len(merged.action_items) == 2 and merged.action_items[0].due == "баасан"


def test_noise_hits_target_wer_and_is_deterministic():
    text = " ".join(m["transcript"] for m in MEETINGS)
    for target in (0.15, 0.30):
        noisy = corrupt(text, target, seed=1)
        assert noisy == corrupt(text, target, seed=1)
        realised = rate(word_counts(normalize(text), normalize(noisy)))
        assert abs(realised - target) < 0.06
    assert corrupt(text, 0.0) == text
    assert "Болд:" not in strip_speakers(MEETINGS[0]["transcript"])


def test_gold_labels_are_consistent_with_transcripts():
    for m in MEETINGS:
        words = normalize(m["transcript"]).split()
        for g in m["gold"]:
            assert any(w.startswith(normalize(g["owner"])[:4]) for w in words), g
            assert all(eval_notes._stem_hit(k, words) for k in g["keywords"]), (m["id"], g)


def test_scorer_perfect_and_wrong_owner():
    gold = MEETINGS[0]["gold"]
    perfect = [ActionItem(task=" ".join(g["keywords"]), owner=g["owner"], due=g["due"],
                          evidence="") for g in gold]
    s = eval_notes.score(perfect, gold)
    assert s["tp"] == len(gold) and s["due_ok"] == len(gold)
    wrong = [ActionItem(task=p.task, owner="Болд", evidence="") for p in perfect]
    assert eval_notes.score(wrong, gold)["tp"] == 0
    # owner in a declined form still matches ("Сараад" ~ "Сараа")
    assert eval_notes.owner_match("Сараад", "Сараа")


def test_parse_notes_defaults():
    n = parse_notes('{"action_items": []}')
    assert n.summary == [] and n.decisions == []


def test_http_retry_on_5xx_then_success(monkeypatch):
    import requests

    from mnnotes import notes as N

    calls = []

    class Resp:
        def __init__(self, code):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(response=self)

        def json(self):
            return {"choices": [{"message": {"content": GOOD}}]}

    seq = [Resp(500), Resp(429), Resp(200)]
    monkeypatch.setattr(N.requests, "post", lambda *a, **k: calls.append(1) or seq.pop(0))
    monkeypatch.setattr("time.sleep", lambda s: None)
    llm = N.OpenAICompatLLM("m", base_url="http://x/v1", api_key="k")
    assert llm.complete_json("s", "u") == GOOD and len(calls) == 3
    seq[:] = [Resp(400)]
    with pytest.raises(requests.HTTPError):
        llm.complete_json("s", "u")  # client errors are not retried


def test_empty_json_object_is_retried_not_accepted():
    llm = FakeLLM(["{}", GOOD])
    notes = extract_notes(MEETINGS[0]["transcript"], llm)
    assert len(llm.calls) == 2 and notes.action_items
    with pytest.raises(ValueError):
        extract_notes("текст", FakeLLM(["{}", "{}"]))
