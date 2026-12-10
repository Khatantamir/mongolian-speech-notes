"""Speech recognition backends behind one small interface.

* ``faster-whisper`` (CTranslate2, int8 on CPU) for the OpenAI Whisper family.
* ``transformers`` for community Whisper checkpoints fine-tuned on Mongolian
  that are only published in Hugging Face format.

Model spec strings: ``fw:<name>`` (stock Whisper via faster-whisper),
``ct2:<repo_id>`` (HF fine-tune converted to CTranslate2 int8) or
``hf:<repo_id>`` (plain transformers pipeline).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class Transcript:
    text: str
    language: str | None = None
    language_prob: float | None = None
    seconds: float = 0.0          # wall-clock decoding time
    segments: list[tuple[float, float, str]] = field(default_factory=list)


class ASR(Protocol):
    name: str

    def transcribe(self, path: str | Path) -> Transcript: ...


class FasterWhisperASR:
    def __init__(self, model: str, language: str | None = "mn",
                 beam_size: int = 5, compute_type: str = "int8",
                 cpu_threads: int = 0, vad: bool = False,
                 temperature_fallback: bool = False, max_new_tokens: int | None = None):
        from faster_whisper import WhisperModel

        self.name = f"fw:{model}" + ("" if language else "+autolang")
        self.language = language
        self.beam_size = beam_size
        self.vad = vad
        # Whisper's default retries at 5 temperatures when output looks like a
        # repetition loop; on a language it handles poorly this multiplies
        # decode time. Benchmarks use a single beam-search pass.
        self.temperature = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0] if temperature_fallback else 0.0
        self.max_new_tokens = max_new_tokens
        self.model = WhisperModel(model, device="cpu", compute_type=compute_type,
                                  cpu_threads=cpu_threads)

    def transcribe(self, path):
        t0 = time.perf_counter()
        segs, info = self.model.transcribe(
            str(path), language=self.language, beam_size=self.beam_size,
            vad_filter=self.vad, condition_on_previous_text=False,
            temperature=self.temperature, max_new_tokens=self.max_new_tokens)
        segs = [(s.start, s.end, s.text.strip()) for s in segs]
        return Transcript(" ".join(s[2] for s in segs).strip(), info.language,
                          info.language_probability, time.perf_counter() - t0, segs)


class HFWhisperASR:
    def __init__(self, repo_id: str, language: str = "mongolian",
                 beam_size: int = 5):
        import torch
        from transformers import pipeline

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.name = f"hf:{repo_id}"
        self.pipe = pipeline("automatic-speech-recognition", model=repo_id,
                             device="cpu", chunk_length_s=30)
        self.kw = {"language": language, "task": "transcribe",
                   "num_beams": beam_size}

    def transcribe(self, path):
        import soundfile as sf

        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        t0 = time.perf_counter()
        out = self.pipe({"raw": audio, "sampling_rate": sr}, generate_kwargs=self.kw)
        return Transcript(out["text"].strip(), "mn", None, time.perf_counter() - t0)


def convert_to_ct2(repo_id: str, root: str | Path = "models") -> Path:
    """Convert a Hugging Face Whisper fine-tune to CTranslate2 int8 so it runs
    on the same faster-whisper backend as the base models (fair speed
    comparison, ~4x faster than PyTorch fp32 on CPU)."""
    from ctranslate2.converters import TransformersConverter
    from transformers import AutoProcessor

    out = Path(root) / repo_id.replace("/", "__")
    if (out / "model.bin").exists():
        return out
    tmp = Path(root) / (repo_id.replace("/", "__") + "_proc")
    proc = AutoProcessor.from_pretrained(repo_id)
    proc.save_pretrained(tmp)  # guarantees tokenizer.json + preprocessor_config.json
    TransformersConverter(repo_id).convert(str(out), quantization="int8", force=True)
    for f in ("tokenizer.json", "preprocessor_config.json"):
        if (tmp / f).exists():
            (out / f).write_bytes((tmp / f).read_bytes())
    # Some fine-tunes of large-v3 ship an 80-bin preprocessor config while the
    # encoder expects 128 mel bins; trust the model config.
    import json
    from transformers import AutoConfig

    pp = out / "preprocessor_config.json"
    cfg = json.loads(pp.read_text()) if pp.exists() else {}
    cfg["feature_size"] = AutoConfig.from_pretrained(repo_id).num_mel_bins
    pp.write_text(json.dumps(cfg, indent=2))
    return out


def load_asr(spec: str, **kw) -> ASR:
    kind, _, name = spec.partition(":")
    if kind == "ct2":
        asr = FasterWhisperASR(str(convert_to_ct2(name)), **kw)
        asr.name = spec
        return asr
    if kind == "fw":
        if name.endswith("+autolang"):
            return FasterWhisperASR(name.removesuffix("+autolang"), language=None, **kw)
        return FasterWhisperASR(name, **kw)
    if kind == "hf":
        return HFWhisperASR(name, **kw)
    raise ValueError(f"unknown model spec {spec!r} (use fw:<name> or hf:<repo>)")
