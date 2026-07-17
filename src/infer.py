from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

from tqdm import tqdm

from .asr import ASRResult
from .asr import build_asr_backend
from .audio import AudioQualityFeatures
from .audio import analyze_audio_quality
from .audio import duration_seconds
from .audio import read_wav_mono
from .audio import write_wav_mono
from .batched_speaker import SpeakerPair
from .batched_speaker import build_batch_speaker_scorer
from .batched_speaker import to_speaker_score
from .calibrated_model import CalibratedDecisionModel
from .command_lexicon import CommandLexicon
from .data import read_jsonl, resolve_audio_path
from .decision import Decision
from .decision import QualitySignals
from .decision import decide
from .decision import decide_calibrated_dynamic
from .decision import decide_with_gray_zone
from .domain_grammar import correct_domain_text
from .domain_grammar import score_domain_command
from .enhance import build_enhancer
from .enhance import EnhancementResult
from .frontend_denoise import apply_denoise
from .frontend_denoise import MODES as DENOISE_MODES
from .metrics import cer, cer_counts, normalize_text, rejection_correct
from .postprocess import postprocess_text
from .post_asr_block import bool_float
from .post_asr_block import normalized_len
from .post_asr_block import parse_post_asr_block_rule
from .post_asr_block import PostAsrBlockRule
from .post_asr_block import unique_char_ratio
from .runtime_guard import resolve_runtime_device
from .segment_evidence import BatchSegmentEvidenceExtractor
from .segment_evidence import SegmentEvidence
from .segment_evidence import SegmentEvidenceExtractor
from .speaker import SpeakerScore
from .speaker import build_speaker_verifier
from .submission import write_submission


def parse_optional_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def configure_deterministic_inference(seed: int) -> dict[str, object]:
    random.seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    report: dict[str, object] = {
        "enabled": True,
        "seed": seed,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_deterministic_algorithms": None,
        "cudnn_deterministic": None,
        "cudnn_benchmark": None,
    }
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        report.update(
            {
                "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
            }
        )
    except Exception as exc:
        report["configuration_error"] = type(exc).__name__
    return report


def reset_inference_rng(seed: int) -> None:
    random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def safe_duration_seconds(path: Path) -> float:
    try:
        return duration_seconds(path)
    except Exception:
        return 0.0


def cache_key(path: Path) -> str:
    return str(path)


def _cuda_device_index(device: str) -> int | None:
    normalized = (device or "").lower()
    if not normalized.startswith("cuda"):
        return None
    if ":" in normalized:
        try:
            return int(normalized.split(":", 1)[1])
        except ValueError:
            return None
    return 0


def reset_cuda_peak_memory(device: str) -> bool:
    device_index = _cuda_device_index(device)
    if device_index is None:
        return False
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        torch.cuda.set_device(device_index)
        torch.cuda.reset_peak_memory_stats(device_index)
        return True
    except Exception:
        return False


def cuda_peak_memory_report(device: str) -> dict[str, float | None]:
    device_index = _cuda_device_index(device)
    if device_index is None:
        return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}
        return {
            "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device_index) / (1024.0 * 1024.0),
            "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device_index) / (1024.0 * 1024.0),
        }
    except Exception:
        return {"cuda_peak_allocated_mb": None, "cuda_peak_reserved_mb": None}


def process_rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run XH-202615 baseline inference.")
    parser.add_argument("--data-root", required=True, help="Dataset root directory.")
    parser.add_argument("--input-jsonl", required=True, help="Input jsonl file.")
    parser.add_argument("--output", required=True, help="Output submission JSON.")
    parser.add_argument("--error-csv", default=None, help="Optional error analysis CSV.")
    parser.add_argument(
        "--metric-failure-csv",
        default=None,
        help="Optional local CER/RR failure sample CSV. Requires --with-label.",
    )
    parser.add_argument("--runtime-report", default=None, help="Optional JSON runtime/resource report.")
    parser.add_argument("--limit", type=int, default=None, help="Limit sample count for quick tests.")
    parser.add_argument(
        "--deterministic-seed",
        type=int,
        default=202623,
        help="Seed used to keep model inference invariant to manifest order and path names.",
    )
    parser.add_argument("--asr-backend", default="funasr", choices=["funasr", "empty", "label_oracle"])
    parser.add_argument("--asr-model", default="paraformer-zh")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vad-model", default=None, help="Optional FunASR VAD model, e.g. fsmn-vad.")
    parser.add_argument("--punc-model", default=None, help="Optional FunASR punctuation model.")
    parser.add_argument("--language", default=None, help="Optional FunASR language hint, e.g. zh for SenseVoice.")
    parser.add_argument("--use-itn", type=parse_optional_bool, default=None, help="Optional FunASR ITN flag.")
    parser.add_argument("--batch-size-s", type=int, default=None, help="Optional FunASR batch_size_s.")
    parser.add_argument("--merge-vad", type=parse_optional_bool, default=None, help="Optional FunASR merge_vad flag.")
    parser.add_argument("--hotword", default=None, help="Optional FunASR hotword string.")
    parser.add_argument("--hotword-file", default=None, help="Optional UTF-8 text file of hotwords.")
    parser.add_argument(
        "--speaker-backend",
        default="none",
        choices=["none", "light", "funasr_campp", "funasr_eres2netv2"],
    )
    parser.add_argument(
        "--speaker-batch-prefetch",
        type=parse_optional_bool,
        default=False,
        help=(
            "Research-only path: batch-prefetch full speaker scores and segment evidence "
            "before the row loop. Default remains false."
        ),
    )
    parser.add_argument(
        "--speaker-batch-prefetch-work-dir",
        default="work/speaker_batch_prefetch",
        help="Temporary segment audio directory for --speaker-batch-prefetch.",
    )
    parser.add_argument("--reject-threshold", type=float, default=None)
    parser.add_argument("--accept-threshold", type=float, default=None)
    parser.add_argument(
        "--decision-policy",
        default="static_threshold",
        choices=["static_threshold", "gray_zone", "calibrated_dynamic", "calibrated_model"],
        help="Reject/accept policy. calibrated_model applies an offline-calibrated model on top of V2.",
    )
    parser.add_argument(
        "--calibrated-model-config",
        default="configs/speaker_aware_v4_calibrated.yaml",
        help="YAML config produced by src.calibrate_decision for decision_policy=calibrated_model.",
    )
    parser.add_argument("--gray-zone-low", type=float, default=0.18)
    parser.add_argument("--gray-zone-high", type=float, default=0.34)
    parser.add_argument("--gray-zone-domain-threshold", type=float, default=0.45)
    parser.add_argument(
        "--gray-zone-relaxed-domain-threshold",
        type=float,
        default=None,
        help="Optional secondary threshold for balanced gray-zone acceptance.",
    )
    parser.add_argument("--dynamic-gray-domain-threshold", type=float, default=0.30)
    parser.add_argument("--dynamic-high-domain-threshold", type=float, default=None)
    parser.add_argument("--dynamic-low-domain-threshold", type=float, default=0.65)
    parser.add_argument("--dynamic-allow-low-score-rescue", type=parse_optional_bool, default=False)
    parser.add_argument("--dynamic-low-rescue-min-speaker-score", type=float, default=0.0)
    parser.add_argument("--dynamic-max-command-chars", type=int, default=40)
    parser.add_argument("--dynamic-min-unique-char-ratio", type=float, default=0.32)
    parser.add_argument("--dynamic-repetitive-min-chars", type=int, default=12)
    parser.add_argument(
        "--audio-quality-features",
        type=parse_optional_bool,
        default=False,
        help="Compute lightweight command/wake audio quality features and write them to error CSV.",
    )
    parser.add_argument("--dynamic-min-duration-s", type=float, default=None)
    parser.add_argument("--dynamic-max-duration-s", type=float, default=None)
    parser.add_argument("--dynamic-min-speech-ratio", type=float, default=None)
    parser.add_argument("--dynamic-low-score-min-speech-ratio", type=float, default=None)
    parser.add_argument("--dynamic-min-cmd-rms", type=float, default=None)
    parser.add_argument("--dynamic-min-snr-db", type=float, default=None)
    parser.add_argument("--dynamic-min-rms-ratio", type=float, default=None)
    parser.add_argument("--dynamic-max-clipped-ratio", type=float, default=None)
    parser.add_argument(
        "--segment-evidence",
        type=parse_optional_bool,
        default=False,
        help="Compute VAD/energy-aligned target-speaker segment evidence without changing ASR audio.",
    )
    parser.add_argument("--segment-evidence-work-dir", default="work/segment_evidence")
    parser.add_argument("--segment-evidence-frame-ms", type=float, default=25.0)
    parser.add_argument("--segment-evidence-hop-ms", type=float, default=10.0)
    parser.add_argument("--segment-evidence-min-rms", type=float, default=0.001)
    parser.add_argument("--segment-evidence-threshold-ratio", type=float, default=1.8)
    parser.add_argument("--segment-evidence-min-segment-s", type=float, default=0.18)
    parser.add_argument("--segment-evidence-merge-gap-s", type=float, default=0.25)
    parser.add_argument("--segment-evidence-pad-s", type=float, default=0.12)
    parser.add_argument("--segment-evidence-keep-threshold", type=float, default=0.28)
    parser.add_argument("--segment-evidence-max-segments", type=int, default=8)
    parser.add_argument(
        "--segment-evidence-fallback-full-score",
        type=parse_optional_bool,
        default=True,
        help="When no speech region is detected, reuse the already-computed full-audio speaker score as evidence.",
    )
    parser.add_argument("--dynamic-min-segment-max-score", type=float, default=None)
    parser.add_argument("--dynamic-low-min-segment-max-score", type=float, default=None)
    parser.add_argument("--dynamic-min-segment-top2-mean-score", type=float, default=None)
    parser.add_argument("--dynamic-min-segment-kept-ratio", type=float, default=None)
    parser.add_argument("--enhancer-backend", default="none", choices=["none", "segment_gate", "soft_segment_gate"])
    parser.add_argument(
        "--enhancer-apply-before-reject",
        type=parse_optional_bool,
        default=False,
        help="Run enhancer for eligible low-score samples before hard rejection.",
    )
    parser.add_argument(
        "--enhancer-min-speaker-score",
        type=float,
        default=None,
        help="Only run enhancer when the original speaker score is at least this value.",
    )
    parser.add_argument(
        "--enhancer-max-speaker-score",
        type=float,
        default=None,
        help="Only run enhancer when the original speaker score is below this value.",
    )
    parser.add_argument(
        "--enhancer-score-mode",
        default="original",
        choices=["original", "max_segment"],
        help="Speaker score used by the final decision after enhancement.",
    )
    parser.add_argument("--segment-gate-threshold", type=float, default=0.28)
    parser.add_argument("--segment-gate-window-s", type=float, default=1.2)
    parser.add_argument("--segment-gate-hop-s", type=float, default=None)
    parser.add_argument("--segment-gate-min-rms", type=float, default=0.002)
    parser.add_argument("--segment-gate-pad-s", type=float, default=0.08)
    parser.add_argument("--segment-gate-output-dir", default="outputs/segment_gate")
    parser.add_argument(
        "--soft-gate-attenuation-db",
        type=float,
        default=9.0,
        help="Attenuation applied by soft_segment_gate to low-target-similarity windows.",
    )
    parser.add_argument(
        "--segment-gate-empty-action",
        default="silent",
        choices=["silent", "reject", "original"],
        help="Action when segment gate keeps no target-speaker segments.",
    )
    parser.add_argument(
        "--segment-gate-fallback-kept-ratio",
        type=float,
        default=None,
        help="Use original audio for ASR when gated segments cover at least this ratio.",
    )
    parser.add_argument("--command-lexicon-file", default=None, help="Optional command candidate list for text correction.")
    parser.add_argument(
        "--lexicon-apply-stage",
        default="before_decision",
        choices=["before_decision", "after_decision"],
        help="Apply command lexicon before rejection decision or only after a sample is accepted.",
    )
    parser.add_argument("--lexicon-max-normalized-distance", type=float, default=0.45)
    parser.add_argument("--lexicon-max-length-ratio", type=float, default=2.4)
    parser.add_argument("--lexicon-min-input-chars", type=int, default=2)
    parser.add_argument(
        "--domain-grammar-correction",
        type=parse_optional_bool,
        default=False,
        help="Apply conservative domain grammar correction only after a sample has been accepted.",
    )
    parser.add_argument(
        "--domain-entity-file",
        default="configs/domain_entities.yaml",
        help="YAML file containing domain entities, local corrections, and blacklist terms.",
    )
    parser.add_argument(
        "--domain-grammar-stage",
        default="after_decision",
        choices=["after_decision"],
        help="Domain grammar correction stage. Only after_decision is supported to avoid rejection leakage.",
    )
    parser.add_argument(
        "--post-asr-block-rule",
        default=None,
        help=(
            "Optional after-decision block rule, e.g. "
            "'text_len>=11 AND segment_mean_score<=0.28'. "
            "Only accepted samples can be turned into rejections."
        ),
    )
    parser.add_argument(
        "--conditional-denoise-rerun",
        type=parse_optional_bool,
        default=False,
        help=(
            "Experimental non-default path: after a raw post-ASR block, denoise command audio "
            "and rerun the full scoring/ASR/decision pass when the fixed trigger matches."
        ),
    )
    parser.add_argument(
        "--conditional-denoise-rule",
        default="post_blocked_snr_le",
        choices=["post_blocked_snr_le"],
        help="Fixed online denoise trigger. Do not tune on validation/test outputs.",
    )
    parser.add_argument("--conditional-denoise-snr-threshold", type=float, default=10.0)
    parser.add_argument("--conditional-denoise-mode", choices=DENOISE_MODES, default="wiener_agc")
    parser.add_argument("--conditional-denoise-output-dir", default="outputs/conditional_denoise")
    parser.add_argument("--target-rms", type=float, default=0.045)
    parser.add_argument("--max-agc-gain", type=float, default=3.0)
    parser.add_argument("--noise-quantile", type=float, default=0.20)
    parser.add_argument("--noise-strength", type=float, default=1.0)
    parser.add_argument("--gain-floor", type=float, default=0.08)
    parser.add_argument("--with-label", action="store_true", help="Include label/cer in output for local testing.")
    parser.add_argument("--no-normalize", action="store_true", help="Disable CER text normalization.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.metric_failure_csv and not args.with_label:
        raise ValueError("--metric-failure-csv requires --with-label because failures depend on local labels.")
    if args.speaker_batch_prefetch:
        if args.speaker_backend not in {"light", "funasr_campp"}:
            raise ValueError("--speaker-batch-prefetch currently supports speaker-backend light or funasr_campp.")
        if args.enhancer_backend != "none":
            raise ValueError("--speaker-batch-prefetch is research-only and cannot be combined with enhancer-backend.")
        if args.conditional_denoise_rerun:
            raise ValueError("--speaker-batch-prefetch cannot be combined with conditional denoise rerun.")
    deterministic_report = configure_deterministic_inference(args.deterministic_seed)
    runtime_device = resolve_runtime_device(args.device)
    args.device = runtime_device.effective_device
    cuda_peak_tracking = reset_cuda_peak_memory(args.device)
    post_asr_block_rule: PostAsrBlockRule | None = parse_post_asr_block_rule(args.post_asr_block_rule)
    calibrated_model: CalibratedDecisionModel | None = None
    if args.decision_policy == "calibrated_model":
        calibrated_model = CalibratedDecisionModel.from_file(args.calibrated_model_config)
        if calibrated_model.requires_quality:
            args.audio_quality_features = True
        if calibrated_model.requires_segment_evidence:
            args.segment_evidence = True
    if args.conditional_denoise_rerun:
        args.audio_quality_features = True
    data_root = Path(args.data_root)
    samples = read_jsonl(args.input_jsonl, data_root, limit=args.limit)
    hotword = args.hotword
    if args.hotword_file:
        hotword = " ".join(
            line.strip()
            for line in Path(args.hotword_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    asr = build_asr_backend(
        args.asr_backend,
        model=args.asr_model,
        device=args.device,
        hotword=hotword,
        vad_model=args.vad_model,
        punc_model=args.punc_model,
        language=args.language,
        use_itn=args.use_itn,
        batch_size_s=args.batch_size_s,
        merge_vad=args.merge_vad,
    )
    batch_speaker_scorer = None
    if args.speaker_batch_prefetch:
        batch_speaker_scorer = build_batch_speaker_scorer(args.speaker_backend, device=args.device)
        speaker = build_speaker_verifier("none", device=args.device)
    else:
        speaker = build_speaker_verifier(args.speaker_backend, device=args.device)
    segment_evidence_extractor = None
    batch_segment_evidence_extractor = None
    if args.segment_evidence:
        if args.speaker_batch_prefetch:
            if batch_speaker_scorer is None:
                raise RuntimeError("speaker batch prefetch selected without a batch scorer.")
            batch_segment_evidence_extractor = BatchSegmentEvidenceExtractor(
                scorer=batch_speaker_scorer,
                work_dir=args.speaker_batch_prefetch_work_dir,
                frame_ms=args.segment_evidence_frame_ms,
                hop_ms=args.segment_evidence_hop_ms,
                min_rms=args.segment_evidence_min_rms,
                threshold_ratio=args.segment_evidence_threshold_ratio,
                min_segment_s=args.segment_evidence_min_segment_s,
                merge_gap_s=args.segment_evidence_merge_gap_s,
                pad_s=args.segment_evidence_pad_s,
                keep_threshold=args.segment_evidence_keep_threshold,
                max_segments=args.segment_evidence_max_segments,
                fallback_to_full_score=args.segment_evidence_fallback_full_score,
            )
        else:
            segment_evidence_extractor = SegmentEvidenceExtractor(
                speaker=speaker,
                work_dir=args.segment_evidence_work_dir,
                frame_ms=args.segment_evidence_frame_ms,
                hop_ms=args.segment_evidence_hop_ms,
                min_rms=args.segment_evidence_min_rms,
                threshold_ratio=args.segment_evidence_threshold_ratio,
                min_segment_s=args.segment_evidence_min_segment_s,
                merge_gap_s=args.segment_evidence_merge_gap_s,
                pad_s=args.segment_evidence_pad_s,
                keep_threshold=args.segment_evidence_keep_threshold,
                max_segments=args.segment_evidence_max_segments,
                fallback_to_full_score=args.segment_evidence_fallback_full_score,
            )
    enhancer = build_enhancer(
        args.enhancer_backend,
        speaker=speaker,
        output_dir=args.segment_gate_output_dir,
        threshold=args.segment_gate_threshold,
        window_s=args.segment_gate_window_s,
        hop_s=args.segment_gate_hop_s,
        min_rms=args.segment_gate_min_rms,
        pad_s=args.segment_gate_pad_s,
        attenuation_db=args.soft_gate_attenuation_db,
    )
    command_lexicon = None
    if args.command_lexicon_file:
        command_lexicon = CommandLexicon.from_file(
            args.command_lexicon_file,
            max_normalized_distance=args.lexicon_max_normalized_distance,
            max_length_ratio=args.lexicon_max_length_ratio,
            min_input_chars=args.lexicon_min_input_chars,
        )

    def should_apply_enhancer(score: float) -> bool:
        if args.enhancer_backend == "none":
            return False
        if args.enhancer_min_speaker_score is not None and score < args.enhancer_min_speaker_score:
            return False
        if args.enhancer_max_speaker_score is not None and score >= args.enhancer_max_speaker_score:
            return False
        return True

    quality_gate_enabled = any(
        value is not None
        for value in [
            args.dynamic_min_duration_s,
            args.dynamic_max_duration_s,
            args.dynamic_min_speech_ratio,
            args.dynamic_low_score_min_speech_ratio,
            args.dynamic_min_cmd_rms,
            args.dynamic_min_snr_db,
            args.dynamic_min_rms_ratio,
            args.dynamic_max_clipped_ratio,
            args.dynamic_min_segment_max_score,
            args.dynamic_low_min_segment_max_score,
            args.dynamic_min_segment_top2_mean_score,
            args.dynamic_min_segment_kept_ratio,
        ]
    )
    collect_audio_quality = args.audio_quality_features or quality_gate_enabled

    def make_decision(
        asr_result: ASRResult,
        score: SpeakerScore,
        signals,
        quality_signals: QualitySignals | None = None,
        segment_evidence: SegmentEvidence | None = None,
    ) -> Decision:
        if args.decision_policy == "gray_zone":
            return decide_with_gray_zone(
                asr_result=asr_result,
                speaker_score=score,
                domain_signals=signals,
                gray_zone_low=args.gray_zone_low,
                gray_zone_high=args.gray_zone_high,
                min_domain_score=args.gray_zone_domain_threshold,
                relaxed_domain_score=args.gray_zone_relaxed_domain_threshold,
            )
        if args.decision_policy in {"calibrated_dynamic", "calibrated_model"}:
            baseline = decide_calibrated_dynamic(
                asr_result=asr_result,
                speaker_score=score,
                domain_signals=signals,
                quality_signals=quality_signals,
                segment_evidence=segment_evidence,
                gray_zone_low=args.gray_zone_low,
                gray_zone_high=args.gray_zone_high,
                gray_domain_score=args.dynamic_gray_domain_threshold,
                high_domain_score=args.dynamic_high_domain_threshold,
                low_score_domain_score=args.dynamic_low_domain_threshold,
                allow_low_score_rescue=args.dynamic_allow_low_score_rescue,
                low_score_rescue_min_score=args.dynamic_low_rescue_min_speaker_score,
                max_command_chars=args.dynamic_max_command_chars,
                min_unique_char_ratio=args.dynamic_min_unique_char_ratio,
                repetitive_min_chars=args.dynamic_repetitive_min_chars,
                min_duration_s=args.dynamic_min_duration_s,
                max_duration_s=args.dynamic_max_duration_s,
                min_speech_ratio=args.dynamic_min_speech_ratio,
                low_score_min_speech_ratio=args.dynamic_low_score_min_speech_ratio,
                min_cmd_rms=args.dynamic_min_cmd_rms,
                min_snr_db=args.dynamic_min_snr_db,
                min_rms_ratio=args.dynamic_min_rms_ratio,
                max_clipped_ratio=args.dynamic_max_clipped_ratio,
                min_segment_max_score=args.dynamic_min_segment_max_score,
                low_min_segment_max_score=args.dynamic_low_min_segment_max_score,
                min_segment_top2_mean_score=args.dynamic_min_segment_top2_mean_score,
                min_segment_kept_ratio=args.dynamic_min_segment_kept_ratio,
            )
            if args.decision_policy == "calibrated_model":
                if calibrated_model is None:
                    raise RuntimeError("calibrated_model policy selected without a loaded model.")
                return calibrated_model.decide(
                    baseline=baseline,
                    asr_result=asr_result,
                    speaker_score=score,
                    domain_signals=signals,
                    quality_signals=quality_signals,
                    segment_evidence=segment_evidence,
                )
            return baseline
        return decide(
            asr_result=asr_result,
            speaker_score=score,
            reject_threshold=args.reject_threshold,
            accept_threshold=args.accept_threshold,
        )

    def apply_lexicon(text: str) -> tuple[str, bool, str, int | None, float | None]:
        if command_lexicon is None or not text:
            return text, False, "", None, None
        lexicon_decision = command_lexicon.correct(text)
        return (
            lexicon_decision.text,
            lexicon_decision.changed,
            lexicon_decision.candidate,
            lexicon_decision.distance,
            lexicon_decision.normalized_distance,
        )

    def apply_domain_grammar(text: str) -> tuple[str, bool, str, int, bool, float, str]:
        if not args.domain_grammar_correction or not text:
            return text, False, "", 0, False, 0.0, "disabled"
        correction = correct_domain_text(text, entity_file=args.domain_entity_file)
        return (
            correction.text,
            correction.changed,
            ";".join(correction.replacements),
            correction.blacklist_hits,
            correction.syntax_valid,
            correction.signals.score,
            correction.signals.reason,
        )

    def build_post_asr_block_features(
        *,
        final: Decision,
        raw_text: str,
        speaker_score: SpeakerScore,
        decision_speaker_score: SpeakerScore,
        domain_signals,
        domain_grammar_score: float | None,
        domain_grammar_blacklist_hits: int,
        domain_grammar_syntax_valid: bool,
        cmd_quality: AudioQualityFeatures | None,
        quality_signals: QualitySignals | None,
        segment_evidence: SegmentEvidence,
        enhancement: EnhancementResult,
    ) -> dict[str, float]:
        return {
            "speaker_score": speaker_score.score,
            "decision_speaker_score": decision_speaker_score.score,
            "calibrated_model_score": float(final.details.get("calibrated_model_score") or 0.0),
            "domain_score": domain_signals.score,
            "domain_grammar_score": float(domain_grammar_score or 0.0),
            "domain_grammar_blacklist_hits": float(domain_grammar_blacklist_hits),
            "domain_grammar_syntax_valid_num": bool_float(domain_grammar_syntax_valid),
            "cmd_duration_s": cmd_quality.duration_s if cmd_quality else 0.0,
            "cmd_rms": cmd_quality.rms if cmd_quality else 0.0,
            "cmd_peak": cmd_quality.peak if cmd_quality else 0.0,
            "cmd_speech_ratio": cmd_quality.speech_ratio if cmd_quality else 0.0,
            "cmd_clipped_ratio": cmd_quality.clipped_ratio if cmd_quality else 0.0,
            "cmd_snr_db": cmd_quality.snr_db if cmd_quality else 0.0,
            "rms_ratio": quality_signals.rms_ratio if quality_signals is not None else 0.0,
            "segment_count": float(segment_evidence.segment_count),
            "segment_scored_count": float(segment_evidence.scored_segment_count),
            "segment_speech_ratio": segment_evidence.speech_ratio,
            "segment_max_score": float(segment_evidence.max_score or 0.0),
            "segment_top2_mean_score": float(segment_evidence.top2_mean_score or 0.0),
            "segment_mean_score": float(segment_evidence.mean_score or 0.0),
            "segment_score_std": float(segment_evidence.score_std or 0.0),
            "segment_kept_ratio": segment_evidence.kept_ratio,
            "segment_kept_speech_ratio": segment_evidence.kept_speech_ratio,
            "segment_fallback_used_num": bool_float(segment_evidence.fallback_used),
            "enhancer_kept_segments": float(enhancement.kept_segments),
            "enhancer_total_segments": float(enhancement.total_segments),
            "enhancer_kept_ratio": enhancement.kept_ratio,
            "enhancer_max_segment_score": float(enhancement.max_segment_score or 0.0),
            "enhancer_mean_kept_score": float(enhancement.mean_kept_score or 0.0),
            "domain_device_hits": float(domain_signals.device_hits),
            "domain_action_hits": float(domain_signals.action_hits),
            "domain_unit_hits": float(domain_signals.unit_hits),
            "domain_scene_hits": float(domain_signals.scene_hits),
            "domain_media_hits": float(domain_signals.media_hits),
            "domain_life_hits": float(domain_signals.life_hits),
            "text_len": float(normalized_len(final.content)),
            "raw_text_len": float(normalized_len(raw_text or final.content)),
            "unique_char_ratio": unique_char_ratio(final.content),
            "raw_unique_char_ratio": unique_char_ratio(raw_text or final.content),
            "domain_reason_len": float(len(domain_signals.reason)),
        }

    def maybe_apply_post_asr_block(
        *,
        final: Decision,
        raw_text: str,
        speaker_score: SpeakerScore,
        decision_speaker_score: SpeakerScore,
        domain_signals,
        domain_grammar_score: float | None,
        domain_grammar_blacklist_hits: int,
        domain_grammar_syntax_valid: bool,
        cmd_quality: AudioQualityFeatures | None,
        quality_signals: QualitySignals | None,
        segment_evidence: SegmentEvidence,
        enhancement: EnhancementResult,
    ) -> tuple[Decision, bool]:
        if post_asr_block_rule is None or final.rejected or not final.content:
            return final, False
        block_features = build_post_asr_block_features(
            final=final,
            raw_text=raw_text,
            speaker_score=speaker_score,
            decision_speaker_score=decision_speaker_score,
            domain_signals=domain_signals,
            domain_grammar_score=domain_grammar_score,
            domain_grammar_blacklist_hits=domain_grammar_blacklist_hits,
            domain_grammar_syntax_valid=domain_grammar_syntax_valid,
            cmd_quality=cmd_quality,
            quality_signals=quality_signals,
            segment_evidence=segment_evidence,
            enhancement=enhancement,
        )
        if not post_asr_block_rule.matches(block_features):
            return final, False
        final.content = ""
        final.rejected = True
        final.reason = "post_asr_block"
        return final, True

    def conditional_denoise_triggered(post_asr_blocked: bool, cmd_quality: AudioQualityFeatures | None) -> bool:
        if not args.conditional_denoise_rerun:
            return False
        if args.conditional_denoise_rule != "post_blocked_snr_le":
            return False
        if not post_asr_blocked or cmd_quality is None:
            return False
        return cmd_quality.snr_db <= args.conditional_denoise_snr_threshold

    def build_denoised_cmd_audio(cmd_path: Path, submit_id: str) -> Path:
        safe_id = submit_id.replace("/", "_").replace("\\", "_").replace(":", "_")
        output_path = Path(args.conditional_denoise_output_dir) / safe_id / f"cmd_{args.conditional_denoise_mode}.wav"
        audio, sample_rate = read_wav_mono(cmd_path)
        processed = apply_denoise(audio, sample_rate, args.conditional_denoise_mode, args)
        write_wav_mono(output_path, processed, sample_rate)
        return output_path

    results: list[dict[str, str]] = []
    error_rows: list[dict[str, str | float | int | bool | None]] = []
    metric_failure_rows: list[dict[str, str | float | int | bool | None]] = []
    prefetch_full_scores: dict[str, SpeakerScore] = {}
    prefetch_segment_evidence: dict[str, SegmentEvidence] = {}
    prefetch_stage_seconds = {"speaker_score": 0.0, "segment_evidence": 0.0}
    prefetch_pair_count = 0
    prefetch_unique_audio_count: int | None = None
    prefetch_batch_supported: bool | None = None
    prefetch_batch_fallback: str | None = None
    processing_keys = [f"row_{index:08d}" for index in range(len(samples))]
    start = time.perf_counter()
    if args.speaker_batch_prefetch:
        if batch_speaker_scorer is None:
            raise RuntimeError("speaker batch prefetch selected without a batch scorer.")
        full_pairs = [
            SpeakerPair(
                pair_id=processing_key,
                kws_audio=resolve_audio_path(data_root, sample.kws_audio),
                cmd_audio=resolve_audio_path(data_root, sample.cmd_audio),
            )
            for sample, processing_key in zip(samples, processing_keys, strict=True)
        ]
        prefetch_start = time.perf_counter()
        full_batch_scores = batch_speaker_scorer.score_pairs(full_pairs)
        prefetch_stage_seconds["speaker_score"] = time.perf_counter() - prefetch_start
        prefetch_pair_count += len(full_pairs)
        for processing_key in processing_keys:
            prefetch_full_scores[processing_key] = to_speaker_score(full_batch_scores[processing_key])
        full_batch_details = getattr(batch_speaker_scorer, "last_batch_details", {})
        prefetch_unique_audio_count = full_batch_details.get("unique_audio_count")
        prefetch_batch_supported = full_batch_details.get("batch_supported")
        prefetch_batch_fallback = full_batch_details.get("batch_fallback")

        if batch_segment_evidence_extractor is not None:
            segment_requests = [
                (
                    processing_key,
                    resolve_audio_path(data_root, sample.kws_audio),
                    resolve_audio_path(data_root, sample.cmd_audio),
                    prefetch_full_scores[processing_key],
                )
                for sample, processing_key in zip(samples, processing_keys, strict=True)
            ]
            prefetch_start = time.perf_counter()
            prefetch_segment_evidence = batch_segment_evidence_extractor.extract_many(segment_requests)
            prefetch_stage_seconds["segment_evidence"] = time.perf_counter() - prefetch_start
            prefetch_pair_count += sum(
                evidence.scored_segment_count
                for evidence in prefetch_segment_evidence.values()
                if evidence.enabled and not evidence.fallback_used
            )
            segment_batch_details = getattr(batch_speaker_scorer, "last_batch_details", {})
            prefetch_unique_audio_count = segment_batch_details.get("unique_audio_count", prefetch_unique_audio_count)
            prefetch_batch_supported = segment_batch_details.get("batch_supported", prefetch_batch_supported)
            prefetch_batch_fallback = segment_batch_details.get("batch_fallback", prefetch_batch_fallback)
    edit_sum = 0
    ref_char_sum = 0
    pos_count = 0
    neg_count = 0
    neg_reject_count = 0
    total_cmd_audio_s = 0.0
    total_kws_audio_s = 0.0
    asr_call_count = 0
    asr_skip_count = 0
    enhancer_call_count = 0
    enhancer_kept_segments = 0
    enhancer_total_segments = 0
    segment_evidence_call_count = 0
    lexicon_changed_count = 0
    domain_grammar_changed_count = 0
    post_asr_blocked_count = 0
    conditional_denoise_triggered_count = 0
    conditional_denoise_changed_count = 0
    wake_conditioned_rows = 0
    duration_cache: dict[str, float] = {}
    audio_quality_cache: dict[str, AudioQualityFeatures] = {}
    duration_cache_hits = 0
    duration_cache_misses = 0
    audio_quality_cache_hits = 0
    audio_quality_cache_misses = 0
    stage_seconds = {
        "audio_duration_probe": 0.0,
        "speaker_score": 0.0,
        "audio_quality": 0.0,
        "segment_evidence": 0.0,
        "enhancer": 0.0,
        "conditional_denoise": 0.0,
        "asr": 0.0,
        "post_asr_processing": 0.0,
    }
    if args.speaker_batch_prefetch:
        stage_seconds["speaker_score"] += prefetch_stage_seconds["speaker_score"]
        stage_seconds["segment_evidence"] += prefetch_stage_seconds["segment_evidence"]

    def cached_duration_seconds(path: Path) -> float:
        nonlocal duration_cache_hits, duration_cache_misses
        key = cache_key(path)
        if key in duration_cache:
            duration_cache_hits += 1
            return duration_cache[key]
        duration_cache_misses += 1
        value = safe_duration_seconds(path)
        duration_cache[key] = value
        return value

    def cached_audio_quality(path: Path) -> AudioQualityFeatures:
        nonlocal audio_quality_cache_hits, audio_quality_cache_misses
        key = cache_key(path)
        if key in audio_quality_cache:
            audio_quality_cache_hits += 1
            return audio_quality_cache[key]
        audio_quality_cache_misses += 1
        value = analyze_audio_quality(path)
        audio_quality_cache[key] = value
        return value

    for sample_index, sample in enumerate(tqdm(samples, desc="infer", unit="utt")):
        processing_key = processing_keys[sample_index]
        kws_path = resolve_audio_path(data_root, sample.kws_audio)
        cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
        stage_start = time.perf_counter()
        total_cmd_audio_s += cached_duration_seconds(cmd_path)
        total_kws_audio_s += cached_duration_seconds(kws_path)
        stage_seconds["audio_duration_probe"] += time.perf_counter() - stage_start

        if args.speaker_batch_prefetch:
            speaker_score = prefetch_full_scores[processing_key]
        else:
            stage_start = time.perf_counter()
            speaker_score = speaker.score(kws_path, cmd_path)
            stage_seconds["speaker_score"] += time.perf_counter() - stage_start
        wake_conditioned_rows += 1
        kws_quality: AudioQualityFeatures | None = None
        cmd_quality: AudioQualityFeatures | None = None
        quality_signals: QualitySignals | None = None
        if collect_audio_quality:
            stage_start = time.perf_counter()
            kws_quality = cached_audio_quality(kws_path)
            cmd_quality = cached_audio_quality(cmd_path)
            quality_signals = QualitySignals(cmd=cmd_quality, kws=kws_quality)
            stage_seconds["audio_quality"] += time.perf_counter() - stage_start
        segment_evidence = SegmentEvidence.empty(enabled=args.segment_evidence)
        if args.speaker_batch_prefetch and args.segment_evidence:
            segment_evidence_call_count += 1
            segment_evidence = prefetch_segment_evidence.get(
                processing_key,
                SegmentEvidence.empty(enabled=True),
            )
        elif segment_evidence_extractor is not None:
            segment_evidence_call_count += 1
            stage_start = time.perf_counter()
            segment_evidence = segment_evidence_extractor.extract(
                kws_path,
                cmd_path,
                processing_key,
                full_score=speaker_score,
            )
            stage_seconds["segment_evidence"] += time.perf_counter() - stage_start
        lexicon_changed = False
        lexicon_candidate = ""
        lexicon_distance: int | None = None
        lexicon_normalized_distance: float | None = None
        domain_grammar_changed = False
        domain_grammar_replacements = ""
        domain_grammar_blacklist_hits = 0
        domain_grammar_syntax_valid = False
        domain_grammar_score: float | None = None
        domain_grammar_reason = ""
        post_asr_blocked = False
        post_asr_block_rule_text = post_asr_block_rule.describe() if post_asr_block_rule is not None else ""
        raw_asr_text = ""
        enhancement = EnhancementResult(
            audio_path=cmd_path,
            backend="none",
            kept_segments=0,
            total_segments=0,
            kept_ratio=1.0,
            max_segment_score=None,
            mean_kept_score=None,
        )
        domain_signals = score_domain_command("")
        decision_speaker_score = speaker_score
        asr_audio_path = cmd_path
        conditional_denoise_triggered_for_sample = False
        conditional_denoise_audio_path: Path | None = None
        use_gray_zone = args.decision_policy == "gray_zone"
        use_dynamic = args.decision_policy in {"calibrated_dynamic", "calibrated_model"}
        enhancer_requested = should_apply_enhancer(speaker_score.score)
        enhancer_can_rescue = enhancer_requested and args.enhancer_apply_before_reject
        dynamic_low_score_can_rescue = (
            use_dynamic
            and args.dynamic_allow_low_score_rescue
            and speaker_score.score >= args.dynamic_low_rescue_min_speaker_score
        )
        strong_gray_reject = (
            (use_gray_zone or use_dynamic)
            and speaker_score.score < args.gray_zone_low
            and not enhancer_can_rescue
            and not dynamic_low_score_can_rescue
        )
        static_reject = (
            args.decision_policy == "static_threshold"
            and args.reject_threshold is not None
            and speaker_score.score < args.reject_threshold
            and not enhancer_can_rescue
        )
        if strong_gray_reject or static_reject:
            asr_skip_count += 1
            asr_result = ASRResult(text="")
            stage_start = time.perf_counter()
            final = make_decision(
                asr_result,
                decision_speaker_score,
                domain_signals,
                quality_signals,
                segment_evidence,
            )
            stage_seconds["post_asr_processing"] += time.perf_counter() - stage_start
        else:
            skip_asr_reason = ""
            if enhancer_requested:
                enhancer_call_count += 1
                stage_start = time.perf_counter()
                enhancement = enhancer.enhance(kws_path, cmd_path, processing_key)
                stage_seconds["enhancer"] += time.perf_counter() - stage_start
                enhancer_kept_segments += enhancement.kept_segments
                enhancer_total_segments += enhancement.total_segments
                asr_audio_path = enhancement.audio_path
                if enhancement.max_segment_score is not None and args.enhancer_score_mode == "max_segment":
                    effective_score = max(speaker_score.score, enhancement.max_segment_score)
                    decision_speaker_score = SpeakerScore(
                        score=effective_score,
                        details={
                            "original_score": speaker_score.score,
                            "max_segment_score": enhancement.max_segment_score,
                        },
                    )
                if enhancement.kept_segments == 0:
                    if args.segment_gate_empty_action == "reject":
                        skip_asr_reason = "segment_gate_reject_no_target"
                    elif args.segment_gate_empty_action == "original":
                        asr_audio_path = cmd_path
                elif (
                    args.segment_gate_fallback_kept_ratio is not None
                    and enhancement.kept_ratio >= args.segment_gate_fallback_kept_ratio
                ):
                    asr_audio_path = cmd_path

            if skip_asr_reason:
                asr_skip_count += 1
                asr_result = ASRResult(text="")
                final = Decision(content="", rejected=True, reason=skip_asr_reason)
            else:
                asr_call_count += 1
                stage_start = time.perf_counter()
                reset_inference_rng(args.deterministic_seed)
                asr_sample = sample if args.asr_backend == "label_oracle" else None
                asr_result = asr.transcribe(asr_audio_path, sample=asr_sample)
                stage_seconds["asr"] += time.perf_counter() - stage_start
                stage_start = time.perf_counter()
                asr_result.text = postprocess_text(asr_result.text)
                raw_asr_text = asr_result.text
                if args.lexicon_apply_stage == "before_decision":
                    (
                        asr_result.text,
                        lexicon_changed,
                        lexicon_candidate,
                        lexicon_distance,
                        lexicon_normalized_distance,
                    ) = apply_lexicon(asr_result.text)
                domain_signals = score_domain_command(asr_result.text)
                final = make_decision(
                    asr_result,
                    decision_speaker_score,
                    domain_signals,
                    quality_signals,
                    segment_evidence,
                )
                if (
                    args.lexicon_apply_stage == "after_decision"
                    and not final.rejected
                    and final.content
                ):
                    (
                        corrected_text,
                        lexicon_changed,
                        lexicon_candidate,
                        lexicon_distance,
                        lexicon_normalized_distance,
                    ) = apply_lexicon(final.content)
                    final.content = corrected_text
                if (
                    args.domain_grammar_stage == "after_decision"
                    and not final.rejected
                    and final.content
                ):
                    (
                        corrected_text,
                        domain_grammar_changed,
                        domain_grammar_replacements,
                        domain_grammar_blacklist_hits,
                        domain_grammar_syntax_valid,
                        domain_grammar_score,
                        domain_grammar_reason,
                    ) = apply_domain_grammar(final.content)
                    final.content = corrected_text
                final, post_asr_blocked = maybe_apply_post_asr_block(
                    final=final,
                    raw_text=raw_asr_text,
                    speaker_score=speaker_score,
                    decision_speaker_score=decision_speaker_score,
                    domain_signals=domain_signals,
                    domain_grammar_score=domain_grammar_score,
                    domain_grammar_blacklist_hits=domain_grammar_blacklist_hits,
                    domain_grammar_syntax_valid=domain_grammar_syntax_valid,
                    cmd_quality=cmd_quality,
                    quality_signals=quality_signals,
                    segment_evidence=segment_evidence,
                    enhancement=enhancement,
                )
                stage_seconds["post_asr_processing"] += time.perf_counter() - stage_start

                raw_pass_final_content = final.content
                raw_pass_final_rejected = final.rejected
                raw_pass_post_asr_blocked = post_asr_blocked
                conditional_denoise_triggered_for_sample = conditional_denoise_triggered(
                    post_asr_blocked,
                    cmd_quality,
                )
                if conditional_denoise_triggered_for_sample:
                    conditional_denoise_triggered_count += 1
                    stage_conditional_start = time.perf_counter()
                    conditional_denoise_audio_path = build_denoised_cmd_audio(cmd_path, processing_key)
                    stage_seconds["conditional_denoise"] += time.perf_counter() - stage_conditional_start

                    stage_conditional_start = time.perf_counter()
                    speaker_score = speaker.score(kws_path, conditional_denoise_audio_path)
                    decision_speaker_score = speaker_score
                    stage_seconds["speaker_score"] += time.perf_counter() - stage_conditional_start

                    if collect_audio_quality:
                        stage_conditional_start = time.perf_counter()
                        cmd_quality = cached_audio_quality(conditional_denoise_audio_path)
                        if kws_quality is None:
                            kws_quality = cached_audio_quality(kws_path)
                        quality_signals = QualitySignals(cmd=cmd_quality, kws=kws_quality)
                        stage_seconds["audio_quality"] += time.perf_counter() - stage_conditional_start

                    segment_evidence = SegmentEvidence.empty(enabled=args.segment_evidence)
                    if segment_evidence_extractor is not None:
                        segment_evidence_call_count += 1
                        stage_conditional_start = time.perf_counter()
                        segment_evidence = segment_evidence_extractor.extract(
                            kws_path,
                            conditional_denoise_audio_path,
                            f"{processing_key}__conditional_denoise",
                            full_score=speaker_score,
                        )
                        stage_seconds["segment_evidence"] += time.perf_counter() - stage_conditional_start

                    asr_audio_path = conditional_denoise_audio_path
                    asr_call_count += 1
                    stage_conditional_start = time.perf_counter()
                    reset_inference_rng(args.deterministic_seed)
                    asr_sample = sample if args.asr_backend == "label_oracle" else None
                    asr_result = asr.transcribe(asr_audio_path, sample=asr_sample)
                    stage_seconds["asr"] += time.perf_counter() - stage_conditional_start

                    stage_conditional_start = time.perf_counter()
                    asr_result.text = postprocess_text(asr_result.text)
                    raw_asr_text = asr_result.text
                    lexicon_changed = False
                    lexicon_candidate = ""
                    lexicon_distance = None
                    lexicon_normalized_distance = None
                    domain_grammar_changed = False
                    domain_grammar_replacements = ""
                    domain_grammar_blacklist_hits = 0
                    domain_grammar_syntax_valid = False
                    domain_grammar_score = None
                    domain_grammar_reason = ""
                    if args.lexicon_apply_stage == "before_decision":
                        (
                            asr_result.text,
                            lexicon_changed,
                            lexicon_candidate,
                            lexicon_distance,
                            lexicon_normalized_distance,
                        ) = apply_lexicon(asr_result.text)
                    domain_signals = score_domain_command(asr_result.text)
                    final = make_decision(
                        asr_result,
                        decision_speaker_score,
                        domain_signals,
                        quality_signals,
                        segment_evidence,
                    )
                    if (
                        args.lexicon_apply_stage == "after_decision"
                        and not final.rejected
                        and final.content
                    ):
                        (
                            corrected_text,
                            lexicon_changed,
                            lexicon_candidate,
                            lexicon_distance,
                            lexicon_normalized_distance,
                        ) = apply_lexicon(final.content)
                        final.content = corrected_text
                    if (
                        args.domain_grammar_stage == "after_decision"
                        and not final.rejected
                        and final.content
                    ):
                        (
                            corrected_text,
                            domain_grammar_changed,
                            domain_grammar_replacements,
                            domain_grammar_blacklist_hits,
                            domain_grammar_syntax_valid,
                            domain_grammar_score,
                            domain_grammar_reason,
                        ) = apply_domain_grammar(final.content)
                        final.content = corrected_text
                    final, post_asr_blocked = maybe_apply_post_asr_block(
                        final=final,
                        raw_text=raw_asr_text,
                        speaker_score=speaker_score,
                        decision_speaker_score=decision_speaker_score,
                        domain_signals=domain_signals,
                        domain_grammar_score=domain_grammar_score,
                        domain_grammar_blacklist_hits=domain_grammar_blacklist_hits,
                        domain_grammar_syntax_valid=domain_grammar_syntax_valid,
                        cmd_quality=cmd_quality,
                        quality_signals=quality_signals,
                        segment_evidence=segment_evidence,
                        enhancement=enhancement,
                    )
                    if (
                        normalize_text(raw_pass_final_content) != normalize_text(final.content)
                        or raw_pass_final_rejected != final.rejected
                        or raw_pass_post_asr_blocked != post_asr_blocked
                    ):
                        conditional_denoise_changed_count += 1
                    stage_seconds["post_asr_processing"] += time.perf_counter() - stage_conditional_start
        if lexicon_changed:
            lexicon_changed_count += 1
        if domain_grammar_changed:
            domain_grammar_changed_count += 1
        if post_asr_blocked:
            post_asr_blocked_count += 1

        row: dict[str, str] = {"id": sample.submit_id, "content": final.content}
        sample_cer: float | None = None
        if args.with_label:
            row["label"] = sample.label or ""
            if sample.label is not None:
                sample_cer = cer(sample.label, final.content, normalize=not args.no_normalize)
                row["cer"] = f"{sample_cer:.6f}"
            else:
                row["cer"] = ""
        results.append(row)

        if sample.label is not None:
            edits, ref_chars = cer_counts(
                sample.label,
                final.content,
                normalize=not args.no_normalize,
            )
            edit_sum += edits
            ref_char_sum += ref_chars
            pos_count += 1
            metric_error_type = ""
            if edits > 0:
                if final.rejected or not normalize_text(final.content):
                    metric_error_type = "positive_false_reject"
                else:
                    metric_error_type = "positive_transcription_error"
        else:
            edits = None
            ref_chars = None
            neg_count += 1
            if rejection_correct(sample.label, final.content):
                neg_reject_count += 1
            metric_error_type = "negative_false_accept" if normalize_text(final.content) else ""

        if args.metric_failure_csv and metric_error_type:
            metric_failure_rows.append(
                {
                    "id": sample.submit_id,
                    "split": sample.split,
                    "error_type": metric_error_type,
                    "label": sample.label or "",
                    "content": final.content,
                    "raw_asr_text": raw_asr_text,
                    "rejected": final.rejected,
                    "reason": final.reason,
                    "cer": sample_cer,
                    "edits": edits,
                    "ref_chars": ref_chars,
                    "speaker_score": speaker_score.score,
                    "decision_speaker_score": decision_speaker_score.score,
                    "calibrated_model_score": final.details.get("calibrated_model_score"),
                    "domain_score": domain_signals.score,
                    "domain_grammar_score": domain_grammar_score,
                    "post_asr_blocked": post_asr_blocked,
                    "post_asr_block_rule": post_asr_block_rule_text,
                    "conditional_denoise_triggered": conditional_denoise_triggered_for_sample,
                    "conditional_denoise_audio": str(conditional_denoise_audio_path or ""),
                    "cmd_duration_s": cmd_quality.duration_s if cmd_quality else None,
                    "cmd_snr_db": cmd_quality.snr_db if cmd_quality else None,
                    "cmd_speech_ratio": cmd_quality.speech_ratio if cmd_quality else None,
                    "segment_mean_score": segment_evidence.mean_score,
                    "segment_max_score": segment_evidence.max_score,
                    "segment_top2_mean_score": segment_evidence.top2_mean_score,
                    "segment_kept_ratio": segment_evidence.kept_ratio,
                    "audio_path": str(cmd_path),
                    "kws_audio_path": str(kws_path),
                }
            )

        if args.error_csv:
            rms_ratio = quality_signals.rms_ratio if quality_signals is not None else None
            error_rows.append(
                {
                    "id": sample.submit_id,
                    "label": sample.label,
                    "raw_asr_text": raw_asr_text,
                    "content": final.content,
                    "cer": sample_cer,
                    "rejected": final.rejected,
                    "reason": final.reason,
                    "base_decision_reason": final.details.get("base_decision_reason"),
                    "base_decision_rejected": final.details.get("base_decision_rejected"),
                    "calibrated_model_score": final.details.get("calibrated_model_score"),
                    "calibrated_model_policy": final.details.get("calibrated_model_policy"),
                    "calibrated_model_threshold": final.details.get("calibrated_model_threshold"),
                    "speaker_score": speaker_score.score,
                    "decision_speaker_score": decision_speaker_score.score,
                    "enhancer_backend": enhancement.backend,
                    "enhanced_audio": str(enhancement.audio_path),
                    "asr_audio": str(asr_audio_path),
                    "enhancer_kept_segments": enhancement.kept_segments,
                    "enhancer_total_segments": enhancement.total_segments,
                    "enhancer_kept_ratio": enhancement.kept_ratio,
                    "enhancer_max_segment_score": enhancement.max_segment_score,
                    "enhancer_mean_kept_score": enhancement.mean_kept_score,
                    "conditional_denoise_triggered": conditional_denoise_triggered_for_sample,
                    "conditional_denoise_audio": str(conditional_denoise_audio_path or ""),
                    "domain_score": domain_signals.score,
                    "domain_reason": domain_signals.reason,
                    "domain_device_hits": domain_signals.device_hits,
                    "domain_action_hits": domain_signals.action_hits,
                    "domain_unit_hits": domain_signals.unit_hits,
                    "domain_scene_hits": domain_signals.scene_hits,
                    "domain_media_hits": domain_signals.media_hits,
                    "domain_life_hits": domain_signals.life_hits,
                    "lexicon_changed": lexicon_changed,
                    "lexicon_candidate": lexicon_candidate,
                    "lexicon_distance": lexicon_distance,
                    "lexicon_normalized_distance": lexicon_normalized_distance,
                    "domain_grammar_enabled": args.domain_grammar_correction,
                    "domain_grammar_changed": domain_grammar_changed,
                    "domain_grammar_replacements": domain_grammar_replacements,
                    "domain_grammar_blacklist_hits": domain_grammar_blacklist_hits,
                    "domain_grammar_syntax_valid": domain_grammar_syntax_valid,
                    "domain_grammar_score": domain_grammar_score,
                    "domain_grammar_reason": domain_grammar_reason,
                    "post_asr_blocked": post_asr_blocked,
                    "post_asr_block_rule": post_asr_block_rule_text,
                    "cmd_duration_s": cmd_quality.duration_s if cmd_quality else None,
                    "cmd_rms": cmd_quality.rms if cmd_quality else None,
                    "cmd_peak": cmd_quality.peak if cmd_quality else None,
                    "cmd_speech_ratio": cmd_quality.speech_ratio if cmd_quality else None,
                    "cmd_clipped_ratio": cmd_quality.clipped_ratio if cmd_quality else None,
                    "cmd_snr_db": cmd_quality.snr_db if cmd_quality else None,
                    "kws_duration_s": kws_quality.duration_s if kws_quality else None,
                    "kws_rms": kws_quality.rms if kws_quality else None,
                    "kws_peak": kws_quality.peak if kws_quality else None,
                    "kws_speech_ratio": kws_quality.speech_ratio if kws_quality else None,
                    "kws_clipped_ratio": kws_quality.clipped_ratio if kws_quality else None,
                    "kws_snr_db": kws_quality.snr_db if kws_quality else None,
                    "rms_ratio": rms_ratio,
                    "segment_evidence_enabled": segment_evidence.enabled,
                    "segment_count": segment_evidence.segment_count,
                    "segment_scored_count": segment_evidence.scored_segment_count,
                    "segment_speech_ratio": segment_evidence.speech_ratio,
                    "segment_max_score": segment_evidence.max_score,
                    "segment_top2_mean_score": segment_evidence.top2_mean_score,
                    "segment_mean_score": segment_evidence.mean_score,
                    "segment_score_std": segment_evidence.score_std,
                    "segment_kept_ratio": segment_evidence.kept_ratio,
                    "segment_kept_speech_ratio": segment_evidence.kept_speech_ratio,
                    "segment_fallback_used": segment_evidence.fallback_used,
                    "ref_chars": len(sample.label or ""),
                    "kws_text": sample.kws_text,
                    "split": sample.split,
                }
            )

    duration = time.perf_counter() - start
    final_cer = (edit_sum / ref_char_sum) if ref_char_sum else None
    final_rr = (neg_reject_count / neg_count) if neg_count else None
    submission_cer = final_cer if args.with_label else None
    write_submission(results, final_cer=submission_cer, duration=duration, output=args.output)

    if args.runtime_report:
        report_path = Path(args.runtime_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        average_latency_s = duration / len(samples) if samples else None
        rtf = duration / total_cmd_audio_s if total_cmd_audio_s > 0 else None
        stage_percent = {
            name: (seconds / duration if duration > 0 else None)
            for name, seconds in stage_seconds.items()
        }
        stage_total_s = sum(stage_seconds.values())
        stage_average_s = {
            "audio_duration_probe_per_row": stage_seconds["audio_duration_probe"] / len(samples) if samples else None,
            "speaker_score_per_row": stage_seconds["speaker_score"] / len(samples) if samples else None,
            "audio_quality_per_row": stage_seconds["audio_quality"] / len(samples) if samples else None,
            "segment_evidence_per_call": (
                stage_seconds["segment_evidence"] / segment_evidence_call_count
                if segment_evidence_call_count
                else None
            ),
            "enhancer_per_call": stage_seconds["enhancer"] / enhancer_call_count if enhancer_call_count else None,
            "conditional_denoise_per_call": (
                stage_seconds["conditional_denoise"] / conditional_denoise_triggered_count
                if conditional_denoise_triggered_count
                else None
            ),
            "asr_per_call": stage_seconds["asr"] / asr_call_count if asr_call_count else None,
            "post_asr_processing_per_row": stage_seconds["post_asr_processing"] / len(samples) if samples else None,
        }
        report: dict[str, object] = {
            "schema_version": 1,
            "input_jsonl": args.input_jsonl,
            "output": args.output,
            "error_csv": args.error_csv,
            "data_root": args.data_root,
            "rows": len(samples),
            "submission_schema_mode": "a_local_evaluation" if args.with_label else "b_strict_candidate",
            "outer_batch_size": 1,
            "sample_processing_mode": (
                "cross_sample_speaker_prefetch" if args.speaker_batch_prefetch else "sequential_batch_1"
            ),
            "wake_mode": "wake_all",
            "wake_conditioned_rows": wake_conditioned_rows,
            "wake_conditioned_ratio": (wake_conditioned_rows / len(samples)) if samples else None,
            "asr_sample_metadata_forwarded": args.asr_backend == "label_oracle",
            "decision_processing_key_source": "row_index",
            "deterministic_inference": deterministic_report,
            "rng_reset_per_asr_call": True,
            "positive_rows": pos_count,
            "negative_rows": neg_count,
            "final_cer": final_cer,
            "rr": final_rr,
            "duration_s": duration,
            "average_latency_s": average_latency_s,
            "total_cmd_audio_s": total_cmd_audio_s,
            "total_kws_audio_s": total_kws_audio_s,
            "rtf": rtf,
            "asr_calls": asr_call_count,
            "asr_skipped": asr_skip_count,
            "duration_cache_hits": duration_cache_hits,
            "duration_cache_misses": duration_cache_misses,
            "duration_cache_size": len(duration_cache),
            "audio_quality_cache_hits": audio_quality_cache_hits,
            "audio_quality_cache_misses": audio_quality_cache_misses,
            "audio_quality_cache_size": len(audio_quality_cache),
            "speaker_backend": args.speaker_backend,
            "speaker_batch_prefetch": args.speaker_batch_prefetch,
            "speaker_batch_prefetch_pairs": prefetch_pair_count,
            "speaker_batch_prefetch_unique_audio_count": prefetch_unique_audio_count,
            "speaker_batch_prefetch_batch_supported": prefetch_batch_supported,
            "speaker_batch_prefetch_batch_fallback": prefetch_batch_fallback,
            "speaker_batch_prefetch_stage_seconds": prefetch_stage_seconds,
            "decision_policy": args.decision_policy,
            **runtime_device.as_report(),
            "enhancer_backend": args.enhancer_backend,
            "enhancer_calls": enhancer_call_count,
            "enhancer_trigger_rate": (enhancer_call_count / len(samples)) if samples else None,
            "enhancer_kept_segments": enhancer_kept_segments,
            "enhancer_total_segments": enhancer_total_segments,
            "enhancer_kept_ratio": (enhancer_kept_segments / enhancer_total_segments) if enhancer_total_segments else None,
            "conditional_denoise_rerun": args.conditional_denoise_rerun,
            "conditional_denoise_rule": args.conditional_denoise_rule,
            "conditional_denoise_snr_threshold": args.conditional_denoise_snr_threshold,
            "conditional_denoise_mode": args.conditional_denoise_mode,
            "conditional_denoise_triggers": conditional_denoise_triggered_count,
            "conditional_denoise_trigger_rate": (
                conditional_denoise_triggered_count / len(samples) if samples else None
            ),
            "conditional_denoise_changed": conditional_denoise_changed_count,
            "segment_evidence_enabled": args.segment_evidence,
            "segment_evidence_calls": segment_evidence_call_count,
            "segment_evidence_trigger_rate": (segment_evidence_call_count / len(samples)) if samples else None,
            "lexicon_changed": lexicon_changed_count,
            "domain_grammar_changed": domain_grammar_changed_count,
            "post_asr_blocked": post_asr_blocked_count,
            "post_asr_block_rule": post_asr_block_rule.describe() if post_asr_block_rule is not None else None,
            "stage_timing_schema_version": 1,
            "stage_seconds": stage_seconds,
            "stage_percent_of_duration": stage_percent,
            "stage_average_s": stage_average_s,
            "stage_total_s": stage_total_s,
            "stage_unattributed_s": duration - stage_total_s,
            "cuda_peak_tracking_enabled": cuda_peak_tracking,
            "process_rss_mb": process_rss_mb(),
        }
        report.update(cuda_peak_memory_report(args.device))
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.error_csv:
        error_csv = Path(args.error_csv)
        error_csv.parent.mkdir(parents=True, exist_ok=True)
        with error_csv.open("w", encoding="utf-8-sig", newline="") as f:
            fieldnames = [
                "id",
                "split",
                "kws_text",
                "label",
                "raw_asr_text",
                "content",
                "cer",
                "rejected",
                "reason",
                "base_decision_reason",
                "base_decision_rejected",
                "calibrated_model_score",
                "calibrated_model_policy",
                "calibrated_model_threshold",
                "speaker_score",
                "decision_speaker_score",
                "enhancer_backend",
                "enhanced_audio",
                "asr_audio",
                "enhancer_kept_segments",
                "enhancer_total_segments",
                "enhancer_kept_ratio",
                "enhancer_max_segment_score",
                "enhancer_mean_kept_score",
                "conditional_denoise_triggered",
                "conditional_denoise_audio",
                "domain_score",
                "domain_reason",
                "domain_device_hits",
                "domain_action_hits",
                "domain_unit_hits",
                "domain_scene_hits",
                "domain_media_hits",
                "domain_life_hits",
                "lexicon_changed",
                "lexicon_candidate",
                "lexicon_distance",
                "lexicon_normalized_distance",
                "domain_grammar_enabled",
                "domain_grammar_changed",
                "domain_grammar_replacements",
                "domain_grammar_blacklist_hits",
                "domain_grammar_syntax_valid",
                "domain_grammar_score",
                "domain_grammar_reason",
                "post_asr_blocked",
                "post_asr_block_rule",
                "cmd_duration_s",
                "cmd_rms",
                "cmd_peak",
                "cmd_speech_ratio",
                "cmd_clipped_ratio",
                "cmd_snr_db",
                "kws_duration_s",
                "kws_rms",
                "kws_peak",
                "kws_speech_ratio",
                "kws_clipped_ratio",
                "kws_snr_db",
                "rms_ratio",
                "segment_evidence_enabled",
                "segment_count",
                "segment_scored_count",
                "segment_speech_ratio",
                "segment_max_score",
                "segment_top2_mean_score",
                "segment_mean_score",
                "segment_score_std",
                "segment_kept_ratio",
                "segment_kept_speech_ratio",
                "segment_fallback_used",
                "ref_chars",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(error_rows)

    if args.metric_failure_csv:
        metric_failure_csv = Path(args.metric_failure_csv)
        metric_failure_csv.parent.mkdir(parents=True, exist_ok=True)
        with metric_failure_csv.open("w", encoding="utf-8-sig", newline="") as f:
            fieldnames = [
                "id",
                "split",
                "error_type",
                "label",
                "content",
                "raw_asr_text",
                "rejected",
                "reason",
                "cer",
                "edits",
                "ref_chars",
                "speaker_score",
                "decision_speaker_score",
                "calibrated_model_score",
                "domain_score",
                "domain_grammar_score",
                "post_asr_blocked",
                "post_asr_block_rule",
                "conditional_denoise_triggered",
                "conditional_denoise_audio",
                "cmd_duration_s",
                "cmd_snr_db",
                "cmd_speech_ratio",
                "segment_mean_score",
                "segment_max_score",
                "segment_top2_mean_score",
                "segment_kept_ratio",
                "audio_path",
                "kws_audio_path",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metric_failure_rows)

    print(f"wrote: {args.output}")
    if final_cer is not None:
        print(f"final_cer: {final_cer:.6f} ({edit_sum}/{ref_char_sum} chars, {pos_count} positive samples)")
    if neg_count:
        print(f"rr: {neg_reject_count / neg_count:.6f} ({neg_reject_count}/{neg_count})")
    print(f"duration: {duration:.3f}s")
    if args.runtime_report:
        print(f"runtime_report: {args.runtime_report}")
    if args.metric_failure_csv:
        print(f"metric_failure_csv: {args.metric_failure_csv}")


if __name__ == "__main__":
    main()
