"""P0n online-only candidate features and FireRed CTC alignment scoring.

The module deliberately knows nothing about references, CER, dataset roles or
speaker identities.  Offline training labels must live in a separate sidecar.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torchaudio


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_p0n_external_three_way_selector_protocol.json"
ROUTES = ("v5_clean", "firered_raw", "separated_track")
PROHIBITED_KEYS = {
    "split",
    "partition",
    "reference",
    "label",
    "cer",
    "wer",
    "pos",
    "neg",
    "target_present",
    "condition",
    "speaker_id",
    "manual_annotation",
    "oracle_winner",
}
CONTROL_TOKEN_RE = re.compile(r"<\|[^>]+\|>|<blank>|<sil>", re.IGNORECASE)
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
ALLOWED_TEXT_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9，。！？、,.!?%％：:；;（）()《》\-]")


class OnlineContractError(ValueError):
    """Raised when an online feature row contains an offline-only field."""


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _walk_keys(value: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            path = f"{prefix}.{key}" if prefix else key
            yield path, key
            yield from _walk_keys(child, path)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _walk_keys(child, f"{prefix}[{index}]")


def validate_online_record(record: Mapping[str, Any]) -> None:
    violations = [path for path, key in _walk_keys(record) if key.casefold() in PROHIBITED_KEYS]
    if violations:
        raise OnlineContractError(f"offline-only fields in online record: {violations}")


def sanitize_text(value: Any) -> str:
    text = CONTROL_TOKEN_RE.sub("", str(value or ""))
    return "".join(text.split()).strip()


def levenshtein(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char_left != char_right)))
        previous = current
    return previous[-1]


def normalized_similarity(left: str, right: str) -> float:
    denominator = max(1, len(left), len(right))
    return 1.0 - levenshtein(left, right) / denominator


def repetition_ratio(text: str) -> float:
    if len(text) < 2:
        return 0.0
    longest = 1
    run = 1
    for previous, current in zip(text, text[1:]):
        if current == previous:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    return longest / len(text)


def text_shape_features(text: str) -> dict[str, float | int]:
    text = sanitize_text(text)
    length = len(text)
    allowed = sum(bool(ALLOWED_TEXT_RE.fullmatch(char)) for char in text)
    return {
        "length": length,
        "unique_ratio": len(set(text)) / max(1, length),
        "repetition_ratio": repetition_ratio(text),
        "cjk_ratio": sum(bool(CJK_RE.fullmatch(char)) for char in text) / max(1, length),
        "illegal_ratio": (length - allowed) / max(1, length),
        "empty": int(length == 0),
    }


def candidate_text_features(candidates: Mapping[str, Any]) -> dict[str, Any]:
    missing = [route for route in ROUTES if route not in candidates]
    if missing:
        raise OnlineContractError(f"missing candidate routes: {missing}")
    texts = {route: sanitize_text(candidates[route]) for route in ROUTES}
    features: dict[str, Any] = {}
    for route, text in texts.items():
        for name, value in text_shape_features(text).items():
            features[f"{route}_{name}"] = value
    for index, left in enumerate(ROUTES):
        for right in ROUTES[index + 1 :]:
            features[f"similarity_{left}__{right}"] = normalized_similarity(texts[left], texts[right])
            features[f"length_delta_{left}__{right}"] = abs(len(texts[left]) - len(texts[right]))
    similarities = [value for key, value in features.items() if key.startswith("similarity_")]
    features["candidate_similarity_mean"] = float(np.mean(similarities))
    features["candidate_all_equal"] = int(len(set(texts.values())) == 1)
    features["candidate_nonempty_count"] = sum(bool(value) for value in texts.values())
    return features


def ctc_token_runs(alignment_ids: Sequence[int], blank_id: int = 0) -> list[tuple[int, int, int]]:
    result: list[tuple[int, int, int]] = []
    active: int | None = None
    start = 0
    for index, raw in enumerate(alignment_ids):
        token = int(raw)
        if token == blank_id:
            if active is not None:
                result.append((active, start, index))
                active = None
            continue
        if token == active:
            continue
        if active is not None:
            result.append((active, start, index))
        active = token
        start = index
    if active is not None:
        result.append((active, start, len(alignment_ids)))
    return result


def invalid_alignment_features(token_count: int = 0) -> dict[str, float | int]:
    return {
        "valid": 0,
        "token_count": int(token_count),
        "frame_count": 0,
        "path_mean_logprob": -100.0,
        "path_min_logprob": -100.0,
        "token_mean_logprob": -100.0,
        "token_min_logprob": -100.0,
        "nonblank_frame_ratio": 0.0,
        "token_frame_coverage": 0.0,
    }


@torch.no_grad()
def forced_alignment_features(log_probs: torch.Tensor, target_ids: Sequence[int], blank_id: int = 0) -> dict[str, float | int]:
    """Score one candidate on one audio's already-computed CTC log probabilities."""

    target = [int(value) for value in target_ids if int(value) != blank_id]
    if log_probs.ndim != 2 or not target or len(target) > int(log_probs.shape[0]):
        return invalid_alignment_features(len(target))
    if not torch.isfinite(log_probs).all():
        return invalid_alignment_features(len(target))
    try:
        target_tensor = torch.tensor(target, dtype=torch.long, device=log_probs.device).unsqueeze(0)
        alignment, path_scores = torchaudio.functional.forced_align(
            log_probs.float().unsqueeze(0), target_tensor, blank=blank_id
        )
    except (RuntimeError, ValueError):
        return invalid_alignment_features(len(target))
    alignment_ids = [int(value) for value in alignment[0].detach().cpu().tolist()]
    runs = ctc_token_runs(alignment_ids, blank_id)
    if [token for token, _, _ in runs] != target:
        return invalid_alignment_features(len(target))
    scores = path_scores[0].detach().float()
    token_scores: list[float] = []
    token_frames = 0
    for _, start, end in runs:
        if end <= start:
            return invalid_alignment_features(len(target))
        token_frames += end - start
        token_scores.append(float(scores[start:end].mean().item()))
    return {
        "valid": 1,
        "token_count": len(target),
        "frame_count": int(scores.numel()),
        "path_mean_logprob": float(scores.mean().item()),
        "path_min_logprob": float(scores.min().item()),
        "token_mean_logprob": float(np.mean(token_scores)),
        "token_min_logprob": float(np.min(token_scores)),
        "nonblank_frame_ratio": sum(value != blank_id for value in alignment_ids) / max(1, len(alignment_ids)),
        "token_frame_coverage": token_frames / max(1, len(alignment_ids)),
    }


@dataclass(frozen=True)
class EncodedBatch:
    row_ids: list[str]
    log_probs: list[torch.Tensor]
    decoder: list[dict[str, Any]]


class FireRedOnlineFeatureExtractor:
    """One-encoder-pass FireRed decoder and CTC candidate scorer."""

    def __init__(self, protocol: Mapping[str, Any]):
        config = protocol["firered_feature_export"]
        code_root = Path(config["code_root"])
        package_root = code_root / "fireredasr2s"
        if not package_root.is_dir():
            raise FileNotFoundError(package_root)
        if str(package_root) not in sys.path:
            sys.path.insert(0, str(package_root))
        from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

        model_config = FireRedAsr2Config(
            use_gpu=True,
            use_half=True,
            beam_size=int(config["beam_size"]),
            nbest=int(config["nbest"]),
            decode_max_len=0,
            softmax_smoothing=1.25,
            aed_length_penalty=0.6,
            eos_penalty=1.0,
            return_timestamp=False,
            elm_dir="",
            elm_weight=0.0,
        )
        if not torch.cuda.is_available():
            raise RuntimeError("P0n FireRed feature export requires CUDA")
        self.wrapper = FireRedAsr2.from_pretrained("aed", str(config["model_root"]), model_config)
        self.wrapper.model.eval()
        self.config = config

    @torch.no_grad()
    def encode_decode(self, row_ids: Sequence[str], audio_paths: Sequence[str]) -> EncodedBatch:
        if len(row_ids) != len(audio_paths) or not row_ids:
            raise ValueError("row_ids/audio_paths must be non-empty and aligned")
        feats, lengths, _, _, ordered_ids = self.wrapper.feat_extractor(list(audio_paths), list(row_ids))
        if feats is None or lengths is None or len(ordered_ids) != len(row_ids):
            raise RuntimeError("FireRed feature extractor returned an incomplete batch")
        feats = feats.cuda()
        lengths = lengths.cuda()
        if self.wrapper.config.use_half:
            feats = feats.bfloat16() if torch.cuda.is_bf16_supported() else feats.half()
        enc_outputs, enc_lengths, enc_mask = self.wrapper.model.encoder(feats, lengths)
        all_log_probs = self.wrapper.model.ctc(enc_outputs).float()
        hyps = self.wrapper.model.decoder.batch_beam_search(
            enc_outputs,
            enc_mask,
            int(self.config["beam_size"]),
            int(self.config["nbest"]),
            0,
            1.25,
            0.6,
            1.0,
            self.wrapper.elm,
            0.0,
        )
        decoder: list[dict[str, Any]] = []
        log_probs: list[torch.Tensor] = []
        for index, hypotheses in enumerate(hyps):
            items: list[dict[str, Any]] = []
            for hypothesis in hypotheses:
                token_ids = [int(value) for value in hypothesis["yseq"].detach().cpu().tolist()]
                items.append(
                    {
                        "text": sanitize_text(self.wrapper.tokenizer.detokenize(token_ids)),
                        "confidence": float(hypothesis["confidence"].detach().float().cpu().item()),
                        "token_count": len(token_ids),
                    }
                )
            first = items[0] if items else {"text": "", "confidence": 0.0, "token_count": 0}
            second_confidence = items[1]["confidence"] if len(items) > 1 else first["confidence"]
            decoder.append(
                {
                    "text": first["text"],
                    "confidence": first["confidence"],
                    "nbest_confidence_margin": first["confidence"] - second_confidence,
                    "nbest_unique_texts": len({item["text"] for item in items}),
                    "nbest": items,
                }
            )
            log_probs.append(all_log_probs[index, : int(enc_lengths[index].item())].contiguous())
        return EncodedBatch([str(value) for value in ordered_ids], log_probs, decoder)

    def tokenize(self, text: str) -> list[int]:
        _, ids = self.wrapper.tokenizer.tokenize(sanitize_text(text), replace_punc=True)
        return [int(value) for value in ids]

    def feature_rows(
        self,
        row_ids: Sequence[str],
        audio_paths: Sequence[str],
        candidates_by_row: Mapping[str, Mapping[str, Any]],
        audio_role: str,
    ) -> list[dict[str, Any]]:
        encoded = self.encode_decode(row_ids, audio_paths)
        rows: list[dict[str, Any]] = []
        for row_id, log_probs, decoder in zip(encoded.row_ids, encoded.log_probs, encoded.decoder, strict=True):
            candidates = candidates_by_row[row_id]
            item: dict[str, Any] = {
                "row_id": row_id,
                "audio_role": str(audio_role),
                "decoder": decoder,
                "candidate_text_features": candidate_text_features(candidates),
                "candidate_ctc": {},
            }
            for route in ROUTES:
                item["candidate_ctc"][route] = forced_alignment_features(log_probs, self.tokenize(str(candidates[route])))
            validate_online_record(item)
            rows.append(item)
        return rows


def protocol_contract_receipt(protocol_path: Path) -> dict[str, Any]:
    protocol = read_json(protocol_path)
    if protocol.get("protocol_id") != "XH-202615-V30-P0n-external-three-way-selector-v1":
        raise OnlineContractError("unexpected P0n protocol id")
    configured = {str(value).casefold() for value in protocol["online_feature_contract"]["prohibited_keys"]}
    if configured != PROHIBITED_KEYS:
        raise OnlineContractError("code/protocol prohibited-key sets differ")
    return {
        "schema_version": 1,
        "artifact_type": "P0N_PROTOCOL_AND_FEATURE_SCHEMA_RECEIPT",
        "status": "P0N_FEATURE_SCHEMA_VALIDATED",
        "protocol_id": protocol["protocol_id"],
        "routes": list(ROUTES),
        "online_prohibited_keys": sorted(PROHIBITED_KEYS),
        "raw_and_feature_seal_before_label_join": True,
        "dataset_a_allowed": False,
        "untouched_test_status": protocol["data"]["untouched_test_role"]["status"],
    }


def smoke() -> dict[str, Any]:
    torch.manual_seed(20260816)
    frames = 12
    vocab = 8
    logits = torch.full((frames, vocab), -8.0)
    path = [0, 1, 1, 0, 2, 2, 0, 3, 3, 0, 0, 0]
    for frame, token in enumerate(path):
        logits[frame, token] = 0.0
    log_probs = torch.log_softmax(logits, dim=-1)
    aligned = forced_alignment_features(log_probs, [1, 2, 3])
    if aligned["valid"] != 1 or aligned["token_count"] != 3:
        raise RuntimeError(f"forced alignment smoke failed: {aligned}")
    text_features = candidate_text_features(
        {"v5_clean": "打开空调", "firered_raw": "打开空调", "separated_track": "打开空条"}
    )
    row = {"row_id": "external_smoke_0001", "features": text_features, "alignment": aligned}
    validate_online_record(row)
    rejected = False
    try:
        validate_online_record({"row_id": "x", "nested": {"reference": "forbidden"}})
    except OnlineContractError:
        rejected = True
    if not rejected:
        raise RuntimeError("online contract failed to reject nested reference")
    return {
        "status": "P0N_FEATURE_SMOKE_PASS",
        "alignment": aligned,
        "text_features": text_features,
        "nested_forbidden_field_rejected": rejected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="P0n online feature contract and FireRed CTC scoring")
    parser.add_argument("stage", choices=["verify", "smoke", "export"])
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audio-role", default="original_mixture")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    protocol = read_json(args.protocol)
    if args.stage == "verify":
        print(json.dumps(protocol_contract_receipt(args.protocol), ensure_ascii=False, indent=2))
        return
    if args.stage == "smoke":
        protocol_contract_receipt(args.protocol)
        print(json.dumps(smoke(), ensure_ascii=False, indent=2))
        return
    if args.input is None or args.output is None:
        parser.error("export requires --input and --output")
    protocol_contract_receipt(args.protocol)
    source_rows = read_jsonl(args.input)
    for row in source_rows:
        validate_online_record(row)
    extractor = FireRedOnlineFeatureExtractor(protocol)
    result: list[dict[str, Any]] = []
    for offset in range(0, len(source_rows), max(1, args.batch_size)):
        block = source_rows[offset : offset + max(1, args.batch_size)]
        ids = [str(row["row_id"]) for row in block]
        paths = [str(row["audio_path"]) for row in block]
        candidates = {str(row["row_id"]): row["candidates"] for row in block}
        result.extend(extractor.feature_rows(ids, paths, candidates, args.audio_role))
        print(f"P0n features {len(result)}/{len(source_rows)}", flush=True)
    write_jsonl(args.output, result)


if __name__ == "__main__":
    main()
