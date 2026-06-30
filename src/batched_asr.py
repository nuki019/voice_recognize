from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Protocol

from .asr import ASRResult
from .data import Sample


@dataclass(frozen=True)
class ASRItem:
    item_id: str
    audio_path: Path
    sample: Sample | None = None


@dataclass(frozen=True)
class BatchASRResult:
    item_id: str
    text: str
    confidence: float | None
    details: dict[str, Any]


class BatchASRBackend(Protocol):
    def transcribe_many(self, items: list[ASRItem]) -> dict[str, BatchASRResult]:
        ...


class EmptyBatchASR:
    def transcribe_many(self, items: list[ASRItem]) -> dict[str, BatchASRResult]:
        return {
            item.item_id: BatchASRResult(
                item_id=item.item_id,
                text="",
                confidence=None,
                details={"backend": "empty", "batch_supported": True},
            )
            for item in items
        }


class LabelOracleBatchASR:
    """Batch version of LabelOracleASR for pipeline equivalence testing only."""

    def transcribe_many(self, items: list[ASRItem]) -> dict[str, BatchASRResult]:
        return {
            item.item_id: BatchASRResult(
                item_id=item.item_id,
                text=(item.sample.label or "") if item.sample else "",
                confidence=None,
                details={"backend": "label_oracle", "batch_supported": True},
            )
            for item in items
        }


class FunASRBatchASR:
    """Research-only FunASR batch ASR wrapper.

    It attempts `AutoModel.generate(input=[...])` first. If that path is not
    supported by the installed backend, it falls back to sequential generation
    while preserving one batch-oriented interface for delta audits.
    """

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
        batch_input: bool = True,
    ) -> None:
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError("FunASR batch ASR requires funasr.") from exc
        model_kwargs: dict[str, Any] = {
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
        self.batch_input = batch_input
        self.last_batch_details: dict[str, Any] = {}

    def _kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"disable_pbar": True}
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
        return kwargs

    @staticmethod
    def _parse_text(output: Any) -> str:
        if isinstance(output, dict):
            return output.get("text") or output.get("sentence_info", "") or ""
        if isinstance(output, list) and output:
            return FunASRBatchASR._parse_text(output[0])
        if output is None:
            return ""
        return str(output)

    def _transcribe_one(self, item: ASRItem) -> BatchASRResult:
        output = self.model.generate(input=str(item.audio_path), **self._kwargs())
        return BatchASRResult(
            item_id=item.item_id,
            text=self._parse_text(output),
            confidence=None,
            details={"backend": "funasr", "batch_supported": False, "batch_fallback": "sequential"},
        )

    def transcribe_many(self, items: list[ASRItem]) -> dict[str, BatchASRResult]:
        batch_supported = False
        batch_fallback = "sequential"
        if self.batch_input and items:
            try:
                output = self.model.generate(input=[str(item.audio_path) for item in items], **self._kwargs())
                if not isinstance(output, list) or len(output) != len(items):
                    raise RuntimeError(
                        "Batch output length mismatch: "
                        f"expected {len(items)}, got {len(output) if isinstance(output, list) else type(output)}"
                    )
                batch_supported = True
                batch_fallback = "none"
                results = {
                    item.item_id: BatchASRResult(
                        item_id=item.item_id,
                        text=self._parse_text(item_output),
                        confidence=None,
                        details={"backend": "funasr", "batch_supported": True, "batch_fallback": "none"},
                    )
                    for item, item_output in zip(items, output, strict=False)
                }
                self.last_batch_details = {
                    "backend": "funasr",
                    "batch_supported": batch_supported,
                    "batch_fallback": batch_fallback,
                    "items": len(items),
                }
                return results
            except Exception as exc:
                batch_fallback = f"sequential_after_batch_error:{type(exc).__name__}"

        results = {item.item_id: self._transcribe_one(item) for item in items}
        self.last_batch_details = {
            "backend": "funasr",
            "batch_supported": batch_supported,
            "batch_fallback": batch_fallback,
            "items": len(items),
        }
        return results


def build_batch_asr_backend(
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
) -> BatchASRBackend:
    normalized = name.lower()
    if normalized == "empty":
        return EmptyBatchASR()
    if normalized == "label_oracle":
        return LabelOracleBatchASR()
    if normalized == "funasr":
        return FunASRBatchASR(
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
    raise ValueError(f"Unknown batch ASR backend: {name}")


def to_asr_result(batch_result: BatchASRResult) -> ASRResult:
    return ASRResult(text=batch_result.text, confidence=batch_result.confidence)
