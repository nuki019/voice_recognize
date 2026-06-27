from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .asr import ASRResult
from .decision import Decision, QualitySignals
from .domain_grammar import DomainSignals
from .segment_evidence import SegmentEvidence
from .speaker import SpeakerScore


@dataclass(frozen=True)
class CalibratedDecisionModel:
    feature_names: list[str]
    mean: dict[str, float]
    std: dict[str, float]
    coefficients: dict[str, float]
    policy_mode: str
    threshold_spec: str

    @classmethod
    def from_file(cls, path: str | Path) -> "CalibratedDecisionModel":
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("calibrated_model decision policy requires PyYAML.") from exc
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_names=list(config["features"]),
            mean={key: float(value) for key, value in config["standardizer_mean"].items()},
            std={key: max(float(value), 1e-6) for key, value in config["standardizer_std"].items()},
            coefficients={key: float(value) for key, value in config["coefficients"].items()},
            policy_mode=str(config["policy_mode"]),
            threshold_spec=str(config.get("threshold_spec") or config["accept_threshold"]),
        )

    @property
    def requires_quality(self) -> bool:
        return any(name.startswith("cmd_") or name == "rms_ratio" for name in self.feature_names)

    @property
    def requires_segment_evidence(self) -> bool:
        return any(name.startswith("segment_") for name in self.feature_names)

    def _feature_dict(
        self,
        speaker_score: SpeakerScore,
        domain_signals: DomainSignals,
        quality_signals: QualitySignals | None,
        segment_evidence: SegmentEvidence | None,
    ) -> dict[str, float]:
        quality = quality_signals or QualitySignals.empty()
        evidence = segment_evidence or SegmentEvidence.empty(enabled=False)
        text = domain_signals.normalized_text
        unique_char_ratio = len(set(text)) / max(len(text), 1) if text else 0.0
        return {
            "speaker_score": speaker_score.score,
            "domain_score": domain_signals.score,
            "text_len": float(domain_signals.char_count),
            "unique_char_ratio": unique_char_ratio,
            "cmd_duration_s": quality.cmd.duration_s,
            "cmd_speech_ratio": quality.cmd.speech_ratio,
            "cmd_snr_db": quality.cmd.snr_db,
            "rms_ratio": quality.rms_ratio if quality_signals is not None else 1.0,
            "segment_max_score": evidence.max_score if evidence.max_score is not None else -1.0,
            "segment_kept_ratio": evidence.kept_ratio,
            "segment_fallback_used": 1.0 if evidence.fallback_used else 0.0,
        }

    def predict_proba(
        self,
        speaker_score: SpeakerScore,
        domain_signals: DomainSignals,
        quality_signals: QualitySignals | None,
        segment_evidence: SegmentEvidence | None,
    ) -> float:
        values = self._feature_dict(speaker_score, domain_signals, quality_signals, segment_evidence)
        logit = self.coefficients.get("intercept", 0.0)
        for name in self.feature_names:
            normalized = (values[name] - self.mean[name]) / self.std[name]
            logit += self.coefficients[name] * normalized
        return float(1.0 / (1.0 + math.exp(-float(np.clip(logit, -40.0, 40.0)))))

    def _thresholds(self) -> tuple[float | None, float | None]:
        if self.policy_mode == "refine":
            parts = dict(part.split("=") for part in self.threshold_spec.split(";"))
            return float(parts["block"]), float(parts["rescue"])
        return float(self.threshold_spec), None

    def decide(
        self,
        baseline: Decision,
        asr_result: ASRResult,
        speaker_score: SpeakerScore,
        domain_signals: DomainSignals,
        quality_signals: QualitySignals | None,
        segment_evidence: SegmentEvidence | None,
    ) -> Decision:
        probability = self.predict_proba(speaker_score, domain_signals, quality_signals, segment_evidence)
        text = asr_result.text.strip()
        threshold, rescue_threshold = self._thresholds()
        details: dict[str, str | float | bool] = {
            "calibrated_model_score": probability,
            "calibrated_model_policy": self.policy_mode,
            "calibrated_model_threshold": self.threshold_spec,
            "base_decision_reason": baseline.reason,
            "base_decision_rejected": baseline.rejected,
        }

        if self.policy_mode == "rescue_only":
            if not baseline.rejected:
                return Decision(
                    content=baseline.content,
                    rejected=False,
                    reason=f"calibrated_model_keep_{baseline.reason}",
                    details=details,
                )
            if text and probability >= float(threshold):
                return Decision(
                    content=text,
                    rejected=False,
                    reason="calibrated_model_rescue",
                    details=details,
                )
            return Decision(
                content="",
                rejected=True,
                reason=f"calibrated_model_keep_reject_{baseline.reason}",
                details=details,
            )

        if self.policy_mode == "block_only":
            if baseline.rejected:
                return Decision(
                    content="",
                    rejected=True,
                    reason=f"calibrated_model_keep_reject_{baseline.reason}",
                    details=details,
                )
            if probability < float(threshold):
                return Decision(content="", rejected=True, reason="calibrated_model_block", details=details)
            return Decision(
                content=baseline.content,
                rejected=False,
                reason=f"calibrated_model_keep_{baseline.reason}",
                details=details,
            )

        if self.policy_mode == "refine":
            block_threshold = float(threshold)
            rescue_threshold = float(rescue_threshold)
            if not baseline.rejected:
                if probability < block_threshold:
                    return Decision(content="", rejected=True, reason="calibrated_model_block", details=details)
                return Decision(
                    content=baseline.content,
                    rejected=False,
                    reason=f"calibrated_model_keep_{baseline.reason}",
                    details=details,
                )
            if text and probability >= rescue_threshold:
                return Decision(content=text, rejected=False, reason="calibrated_model_rescue", details=details)
            return Decision(
                content="",
                rejected=True,
                reason=f"calibrated_model_keep_reject_{baseline.reason}",
                details=details,
            )

        if self.policy_mode == "replace":
            if text and probability >= float(threshold):
                return Decision(content=text, rejected=False, reason="calibrated_model_accept", details=details)
            return Decision(content="", rejected=True, reason="calibrated_model_reject", details=details)

        raise ValueError(f"Unknown calibrated model policy: {self.policy_mode}")
