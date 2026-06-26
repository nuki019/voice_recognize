from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .data import Sample


@dataclass
class ASRResult:
    text: str
    confidence: float | None = None


class ASRBackend(Protocol):
    def transcribe(self, audio_path: Path, sample: Sample | None = None) -> ASRResult:
        ...


class EmptyASR:
    def transcribe(self, audio_path: Path, sample: Sample | None = None) -> ASRResult:
        return ASRResult("")


class LabelOracleASR:
    """Pipeline smoke-test backend. Never use for leaderboard submission."""

    def transcribe(self, audio_path: Path, sample: Sample | None = None) -> ASRResult:
        return ASRResult(sample.label or "" if sample else "")


class FunASRASR:
    def __init__(
        self,
        model: str = "paraformer-zh",
        device: str = "cuda",
        hotword: str | None = None,
        vad_model: str | None = None,
        punc_model: str | None = None,
        language: str | None = None,
        use_itn: bool | None = None,
        batch_size_s: int | None = None,
        merge_vad: bool | None = None,
    ) -> None:
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                "FunASR is not installed. Install dependencies from environment.yml first."
            ) from exc
        model_kwargs = {
            "model": model,
            "device": device,
            "disable_update": True,
            "disable_pbar": True,
            "log_level": "ERROR",
        }
        if "sensevoice" in model.lower():
            model_kwargs["trust_remote_code"] = True
        if vad_model:
            model_kwargs["vad_model"] = vad_model
            model_kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
        if punc_model:
            model_kwargs["punc_model"] = punc_model
        self.model = AutoModel(**model_kwargs)
        self.hotword = hotword
        self.language = language
        self.use_itn = use_itn
        self.batch_size_s = batch_size_s
        self.merge_vad = merge_vad

    def transcribe(self, audio_path: Path, sample: Sample | None = None) -> ASRResult:
        kwargs = {"disable_pbar": True}
        if self.hotword:
            kwargs["hotword"] = self.hotword
        if self.language is not None:
            kwargs["language"] = self.language
        if self.use_itn is not None:
            kwargs["use_itn"] = self.use_itn
        if self.batch_size_s is not None:
            kwargs["batch_size_s"] = self.batch_size_s
        if self.merge_vad is not None:
            kwargs["merge_vad"] = self.merge_vad
        output = self.model.generate(input=str(audio_path), **kwargs)
        text = ""
        if isinstance(output, list) and output:
            first = output[0]
            if isinstance(first, dict):
                text = first.get("text") or first.get("sentence_info", "") or ""
            else:
                text = str(first)
        elif isinstance(output, dict):
            text = output.get("text", "")
        else:
            text = str(output)
        return ASRResult(text=text)


def build_asr_backend(
    name: str,
    model: str | None = None,
    device: str = "cuda",
    hotword: str | None = None,
    vad_model: str | None = None,
    punc_model: str | None = None,
    language: str | None = None,
    use_itn: bool | None = None,
    batch_size_s: int | None = None,
    merge_vad: bool | None = None,
) -> ASRBackend:
    name = name.lower()
    if name == "empty":
        return EmptyASR()
    if name == "label_oracle":
        return LabelOracleASR()
    if name == "funasr":
        return FunASRASR(
            model=model or "paraformer-zh",
            device=device,
            hotword=hotword,
            vad_model=vad_model,
            punc_model=punc_model,
            language=language,
            use_itn=use_itn,
            batch_size_s=batch_size_s,
            merge_vad=merge_vad,
        )
    raise ValueError(f"Unknown ASR backend: {name}")
