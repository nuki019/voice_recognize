from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from tqdm import tqdm

from .asr import ASRResult
from .asr import build_asr_backend
from .command_lexicon import CommandLexicon
from .data import read_jsonl, resolve_audio_path
from .decision import decide
from .decision import decide_with_gray_zone
from .domain_grammar import score_domain_command
from .enhance import build_enhancer
from .enhance import EnhancementResult
from .metrics import cer, cer_counts, rejection_correct
from .postprocess import postprocess_text
from .speaker import build_speaker_verifier
from .submission import write_submission


def parse_optional_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run XH-202615 baseline inference.")
    parser.add_argument("--data-root", required=True, help="Dataset root directory.")
    parser.add_argument("--input-jsonl", required=True, help="Input jsonl file.")
    parser.add_argument("--output", required=True, help="Output submission JSON.")
    parser.add_argument("--error-csv", default=None, help="Optional error analysis CSV.")
    parser.add_argument("--limit", type=int, default=None, help="Limit sample count for quick tests.")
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
    parser.add_argument("--reject-threshold", type=float, default=None)
    parser.add_argument("--accept-threshold", type=float, default=None)
    parser.add_argument(
        "--decision-policy",
        default="static_threshold",
        choices=["static_threshold", "gray_zone"],
        help="Reject/accept policy. gray_zone runs ASR before rejecting borderline speaker scores.",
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
    parser.add_argument("--enhancer-backend", default="none", choices=["none", "segment_gate"])
    parser.add_argument("--segment-gate-threshold", type=float, default=0.28)
    parser.add_argument("--segment-gate-window-s", type=float, default=1.2)
    parser.add_argument("--segment-gate-min-rms", type=float, default=0.002)
    parser.add_argument("--segment-gate-pad-s", type=float, default=0.08)
    parser.add_argument("--segment-gate-output-dir", default="outputs/segment_gate")
    parser.add_argument("--command-lexicon-file", default=None, help="Optional command candidate list for text correction.")
    parser.add_argument("--lexicon-max-normalized-distance", type=float, default=0.45)
    parser.add_argument("--lexicon-max-length-ratio", type=float, default=2.4)
    parser.add_argument("--lexicon-min-input-chars", type=int, default=2)
    parser.add_argument("--with-label", action="store_true", help="Include label/cer in output for local testing.")
    parser.add_argument("--no-normalize", action="store_true", help="Disable CER text normalization.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    speaker = build_speaker_verifier(args.speaker_backend, device=args.device)
    enhancer = build_enhancer(
        args.enhancer_backend,
        speaker=speaker,
        output_dir=args.segment_gate_output_dir,
        threshold=args.segment_gate_threshold,
        window_s=args.segment_gate_window_s,
        min_rms=args.segment_gate_min_rms,
        pad_s=args.segment_gate_pad_s,
    )
    command_lexicon = None
    if args.command_lexicon_file:
        command_lexicon = CommandLexicon.from_file(
            args.command_lexicon_file,
            max_normalized_distance=args.lexicon_max_normalized_distance,
            max_length_ratio=args.lexicon_max_length_ratio,
            min_input_chars=args.lexicon_min_input_chars,
        )

    results: list[dict[str, str]] = []
    error_rows: list[dict[str, str | float | int | bool | None]] = []
    edit_sum = 0
    ref_char_sum = 0
    pos_count = 0
    neg_count = 0
    neg_reject_count = 0

    start = time.perf_counter()
    for sample in tqdm(samples, desc="infer", unit="utt"):
        kws_path = resolve_audio_path(data_root, sample.kws_audio)
        cmd_path = resolve_audio_path(data_root, sample.cmd_audio)

        speaker_score = speaker.score(kws_path, cmd_path)
        lexicon_changed = False
        lexicon_candidate = ""
        lexicon_distance: int | None = None
        lexicon_normalized_distance: float | None = None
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
        use_gray_zone = args.decision_policy == "gray_zone"
        strong_gray_reject = use_gray_zone and speaker_score.score < args.gray_zone_low
        static_reject = (
            not use_gray_zone
            and args.reject_threshold is not None
            and speaker_score.score < args.reject_threshold
        )
        if strong_gray_reject or static_reject:
            asr_result = ASRResult(text="")
            if use_gray_zone:
                final = decide_with_gray_zone(
                    asr_result=asr_result,
                    speaker_score=speaker_score,
                    domain_signals=domain_signals,
                    gray_zone_low=args.gray_zone_low,
                    gray_zone_high=args.gray_zone_high,
                    min_domain_score=args.gray_zone_domain_threshold,
                    relaxed_domain_score=args.gray_zone_relaxed_domain_threshold,
                )
            else:
                final = decide(
                    asr_result=asr_result,
                    speaker_score=speaker_score,
                    reject_threshold=args.reject_threshold,
                    accept_threshold=args.accept_threshold,
                )
        else:
            enhancement = enhancer.enhance(kws_path, cmd_path, sample.submit_id)
            asr_result = asr.transcribe(enhancement.audio_path, sample=sample)
            asr_result.text = postprocess_text(asr_result.text)
            raw_asr_text = asr_result.text
            if command_lexicon is not None and asr_result.text:
                lexicon_decision = command_lexicon.correct(asr_result.text)
                asr_result.text = lexicon_decision.text
                lexicon_changed = lexicon_decision.changed
                lexicon_candidate = lexicon_decision.candidate
                lexicon_distance = lexicon_decision.distance
                lexicon_normalized_distance = lexicon_decision.normalized_distance
            domain_signals = score_domain_command(asr_result.text)
            if use_gray_zone:
                final = decide_with_gray_zone(
                    asr_result=asr_result,
                    speaker_score=speaker_score,
                    domain_signals=domain_signals,
                    gray_zone_low=args.gray_zone_low,
                    gray_zone_high=args.gray_zone_high,
                    min_domain_score=args.gray_zone_domain_threshold,
                    relaxed_domain_score=args.gray_zone_relaxed_domain_threshold,
                )
            else:
                final = decide(
                    asr_result=asr_result,
                    speaker_score=speaker_score,
                    reject_threshold=args.reject_threshold,
                    accept_threshold=args.accept_threshold,
                )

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
        else:
            neg_count += 1
            if rejection_correct(sample.label, final.content):
                neg_reject_count += 1

        if args.error_csv:
            error_rows.append(
                {
                    "id": sample.submit_id,
                    "label": sample.label,
                    "raw_asr_text": raw_asr_text,
                    "content": final.content,
                    "cer": sample_cer,
                    "rejected": final.rejected,
                    "reason": final.reason,
                    "speaker_score": speaker_score.score,
                    "enhancer_backend": enhancement.backend,
                    "enhanced_audio": str(enhancement.audio_path),
                    "enhancer_kept_segments": enhancement.kept_segments,
                    "enhancer_total_segments": enhancement.total_segments,
                    "enhancer_kept_ratio": enhancement.kept_ratio,
                    "enhancer_max_segment_score": enhancement.max_segment_score,
                    "enhancer_mean_kept_score": enhancement.mean_kept_score,
                    "domain_score": domain_signals.score,
                    "domain_reason": domain_signals.reason,
                    "domain_device_hits": domain_signals.device_hits,
                    "domain_action_hits": domain_signals.action_hits,
                    "domain_unit_hits": domain_signals.unit_hits,
                    "domain_scene_hits": domain_signals.scene_hits,
                    "lexicon_changed": lexicon_changed,
                    "lexicon_candidate": lexicon_candidate,
                    "lexicon_distance": lexicon_distance,
                    "lexicon_normalized_distance": lexicon_normalized_distance,
                    "ref_chars": len(sample.label or ""),
                    "kws_text": sample.kws_text,
                    "split": sample.split,
                }
            )

    duration = time.perf_counter() - start
    final_cer = (edit_sum / ref_char_sum) if ref_char_sum else None
    write_submission(results, final_cer=final_cer, duration=duration, output=args.output)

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
                "speaker_score",
                "enhancer_backend",
                "enhanced_audio",
                "enhancer_kept_segments",
                "enhancer_total_segments",
                "enhancer_kept_ratio",
                "enhancer_max_segment_score",
                "enhancer_mean_kept_score",
                "domain_score",
                "domain_reason",
                "domain_device_hits",
                "domain_action_hits",
                "domain_unit_hits",
                "domain_scene_hits",
                "lexicon_changed",
                "lexicon_candidate",
                "lexicon_distance",
                "lexicon_normalized_distance",
                "ref_chars",
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(error_rows)

    print(f"wrote: {args.output}")
    if final_cer is not None:
        print(f"final_cer: {final_cer:.6f} ({edit_sum}/{ref_char_sum} chars, {pos_count} positive samples)")
    if neg_count:
        print(f"rr: {neg_reject_count / neg_count:.6f} ({neg_reject_count}/{neg_count})")
    print(f"duration: {duration:.3f}s")


if __name__ == "__main__":
    main()
