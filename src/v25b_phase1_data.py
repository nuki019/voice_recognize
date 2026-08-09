"""Deterministic external-data recipes and feature/label generation for V25b.

This module never reads Dataset A and never writes mixed waveforms.  It reads
official source audio materialized outside the repository and renders each
recipe in memory from immutable source IDs and a recorded seed.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy.signal
import soundfile as sf
import torch


SAMPLE_RATE = 16000
FRAME_LENGTH = 400  # 25 ms
HOP_LENGTH = 160  # 10 ms
N_FFT = 512
N_MELS = 80
FMIN = 20.0
FMAX = 7600.0
TARGET_CLASS = 0
NON_TARGET_CLASS = 1
NON_SPEECH_CLASS = 2
CONDITIONS = (
    "target_only",
    "non_target_only",
    "noise_only",
    "target_plus_non_target",
    "target_plus_noise",
    "target_plus_non_target_plus_noise",
)
DEFAULT_AUDIO_CACHE_BYTES = 256 * 1024 * 1024


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def _stable_int(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def _rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(_stable_int(*parts))


def _choice(rng: np.random.Generator, values: list[Any] | tuple[Any, ...]) -> Any:
    if not values:
        raise ValueError("cannot choose from an empty sequence")
    return values[int(rng.integers(0, len(values)))]


@dataclass(frozen=True)
class SourceRecord:
    dataset_id: str
    split: str
    speaker_id: str
    utterance_id: str
    path: str


class SourceCatalog:
    """Index the frozen speaker/file manifest without touching Dataset A."""

    def __init__(self, split_manifest: dict[str, Any]) -> None:
        self.speech: dict[str, list[SourceRecord]] = defaultdict(list)
        self.speech_groups: dict[str, dict[tuple[str, str], list[SourceRecord]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.noise: dict[str, list[str]] = defaultdict(list)
        self.rir: dict[str, list[str]] = defaultdict(list)
        for source in split_manifest.get("source_manifests", []):
            dataset_id = str(source["dataset_id"])
            if "utterances" in source:
                for split in ("train", "dev", "test"):
                    for item in source.get("utterances", {}).get(split, []):
                        record = SourceRecord(
                            dataset_id=dataset_id,
                            split=split,
                            speaker_id=str(item["speaker_id"]),
                            utterance_id=str(item["utterance_id"]),
                            path=str(item["path"]),
                        )
                        self.speech[split].append(record)
                        self.speech_groups[split][(dataset_id, record.speaker_id)].append(record)
            elif dataset_id == "musan_slr17":
                for split in ("train", "dev", "test"):
                    self.noise[split].extend(str(path) for path in source.get("files", {}).get(split, []))
            elif dataset_id == "rirs_noises_slr28":
                for split in ("train", "dev", "test"):
                    self.rir[split].extend(str(path) for path in source.get("files", {}).get(split, []))
        for split in ("train", "dev", "test"):
            self.speech[split].sort(key=lambda x: (x.dataset_id, x.speaker_id, x.utterance_id, x.path))
            for key in list(self.speech_groups[split]):
                self.speech_groups[split][key].sort(key=lambda x: (x.utterance_id, x.path))
            self.noise[split].sort()
            self.rir[split].sort()

    def eligible_groups(self, split: str, minimum_records: int = 2) -> list[tuple[str, str]]:
        return sorted(
            key for key, records in self.speech_groups[split].items() if len(records) >= minimum_records
        )

    def all_groups(self, split: str) -> list[tuple[str, str]]:
        return sorted(self.speech_groups[split])

    def records(self, split: str, key: tuple[str, str]) -> list[SourceRecord]:
        return self.speech_groups[split][key]


class AudioStore:
    def __init__(self, source_root: str | Path, cache_bytes: int = DEFAULT_AUDIO_CACHE_BYTES) -> None:
        self.root = Path(source_root)
        self.cache_bytes = max(0, int(cache_bytes))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def path(self, dataset_id: str, member_path: str) -> Path:
        path = (self.root / "source_audio" / dataset_id / Path(member_path)).resolve()
        expected_root = (self.root / "source_audio" / dataset_id).resolve()
        if expected_root != path and expected_root not in path.parents:
            raise ValueError(f"source path escapes materialized root: {member_path}")
        return path

    def read(self, dataset_id: str, member_path: str) -> np.ndarray:
        path = self.path(dataset_id, member_path)
        if not path.is_file():
            raise FileNotFoundError(f"materialized source audio missing: {path}")
        cache_key = str(path)
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if sample_rate != SAMPLE_RATE:
            if int(sample_rate) <= 0:
                raise ValueError(f"invalid sample rate {sample_rate} for {path}")
            audio = scipy.signal.resample_poly(audio, SAMPLE_RATE, int(sample_rate)).astype(
                np.float32, copy=False
            )
        if audio.size == 0:
            raise ValueError(f"empty source audio: {path}")
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        audio.setflags(write=False)
        if self.cache_bytes and audio.nbytes <= self.cache_bytes:
            self._cache[cache_key] = audio
            self._cache_size += int(audio.nbytes)
            while self._cache and self._cache_size > self.cache_bytes:
                _, evicted = self._cache.popitem(last=False)
                self._cache_size -= int(evicted.nbytes)
        return audio

    def cache_stats(self) -> dict[str, int]:
        return {
            "cache_bytes_limit": self.cache_bytes,
            "cache_bytes_used": self._cache_size,
            "cache_entries": len(self._cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


def _source_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio), dtype=np.float64) + 1e-12))


def normalize_source(audio: np.ndarray, target_rms: float = 0.05, max_gain: float = 8.0) -> np.ndarray:
    """Apply only fixed source normalization, independent of Dataset A."""

    value = np.asarray(audio, dtype=np.float32).copy()
    value -= float(value.mean())
    rms = _source_rms(value)
    if rms > 0:
        value *= min(max_gain, target_rms / rms)
    peak = float(np.max(np.abs(value))) if value.size else 0.0
    if peak > 0.95:
        value *= 0.95 / peak
    return value.astype(np.float32, copy=False)


def _crop_or_pad(audio: np.ndarray, samples: int, offset_key: int) -> np.ndarray:
    samples = max(1, int(samples))
    if audio.size >= samples:
        max_start = audio.size - samples
        start = int(offset_key % (max_start + 1)) if max_start else 0
        return audio[start : start + samples].astype(np.float32, copy=True)
    output = np.zeros(samples, dtype=np.float32)
    output[: audio.size] = audio
    return output


def _repeat_to_length(audio: np.ndarray, samples: int) -> np.ndarray:
    if samples <= 0:
        return np.zeros(0, dtype=np.float32)
    if audio.size == 0:
        return np.zeros(samples, dtype=np.float32)
    repeats = int(math.ceil(samples / audio.size))
    return np.tile(audio, repeats)[:samples].astype(np.float32, copy=False)


def _place(destination: np.ndarray, source: np.ndarray, start: int) -> None:
    left = max(0, int(start))
    right = min(destination.size, left + source.size)
    if right > left:
        destination[left:right] += source[: right - left]


def _frame_rms(audio: np.ndarray, frame_length: int = FRAME_LENGTH, hop: int = HOP_LENGTH) -> np.ndarray:
    if audio.size < frame_length:
        padded = np.pad(audio, (0, frame_length - audio.size))
    else:
        padded = audio
    count = max(1, 1 + (padded.size - frame_length) // hop)
    values = np.empty(count, dtype=np.float32)
    for index in range(count):
        start = index * hop
        values[index] = _source_rms(padded[start : start + frame_length])
    return values


def _active_frames(audio: np.ndarray) -> np.ndarray:
    rms = _frame_rms(audio)
    noise_floor = float(np.percentile(rms, 20)) if rms.size else 0.0
    global_rms = _source_rms(audio)
    threshold = max(noise_floor * 2.5, global_rms * 0.35, 0.0015)
    return rms >= threshold


def _mel_filterbank() -> np.ndarray:
    def hz_to_mel(value: float) -> float:
        return 2595.0 * math.log10(1.0 + value / 700.0)

    def mel_to_hz(value: float) -> float:
        return 700.0 * (10.0 ** (value / 2595.0) - 1.0)

    bins = np.linspace(hz_to_mel(FMIN), hz_to_mel(FMAX), N_MELS + 2)
    hz = np.asarray([mel_to_hz(value) for value in bins], dtype=np.float32)
    fft_hz = np.arange(N_FFT // 2 + 1, dtype=np.float32) * SAMPLE_RATE / N_FFT
    matrix = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for index in range(N_MELS):
        left, center, right = hz[index : index + 3]
        left_slope = (fft_hz - left) / max(center - left, 1e-6)
        right_slope = (right - fft_hz) / max(right - center, 1e-6)
        matrix[index] = np.clip(np.minimum(left_slope, right_slope), 0.0, 1.0)
    return matrix


MEL_FILTERBANK = torch.from_numpy(_mel_filterbank())
WINDOW = torch.hann_window(FRAME_LENGTH)


def log_mel_features(audio: np.ndarray) -> np.ndarray:
    value = np.asarray(audio, dtype=np.float32)
    if value.size < FRAME_LENGTH:
        value = np.pad(value, (0, FRAME_LENGTH - value.size))
    waveform = torch.from_numpy(value)
    spectrum = torch.stft(
        waveform,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=FRAME_LENGTH,
        window=WINDOW,
        center=False,
        return_complex=True,
    )
    power = spectrum.abs().pow(2.0)
    mel = torch.matmul(MEL_FILTERBANK, power)
    return torch.log(torch.clamp(mel, min=1e-10)).transpose(0, 1).numpy().astype(np.float32)


def _scale_to_rms(audio: np.ndarray, desired_rms: float) -> np.ndarray:
    rms = _source_rms(audio)
    if rms <= 1e-7:
        return np.zeros_like(audio)
    return audio * (desired_rms / rms)


def _convolve_rir(audio: np.ndarray, rir: np.ndarray) -> np.ndarray:
    if audio.size == 0 or rir.size == 0:
        return audio
    impulse = normalize_source(rir, target_rms=0.02, max_gain=4.0)
    impulse = impulse[: min(impulse.size, SAMPLE_RATE * 2)]
    energy = float(np.sqrt(np.sum(np.square(impulse)) + 1e-12))
    if energy > 0:
        impulse = impulse / energy
    filtered = scipy.signal.fftconvolve(audio, impulse, mode="full")
    return filtered[: audio.size].astype(np.float32, copy=False)


def _record_payload(record: SourceRecord) -> dict[str, str]:
    return {
        "dataset_id": record.dataset_id,
        "speaker_id": record.speaker_id,
        "utterance_id": record.utterance_id,
        "path": record.path,
    }


def _choose_group(catalog: SourceCatalog, split: str, rng: np.random.Generator) -> tuple[str, str]:
    groups = catalog.eligible_groups(split)
    if not groups:
        raise RuntimeError(f"no eligible two-utterance speech group in split={split}")
    return groups[int(rng.integers(0, len(groups)))]


def _choose_non_target_group(
    catalog: SourceCatalog,
    split: str,
    target_group: tuple[str, str],
    rng: np.random.Generator,
) -> tuple[str, str]:
    groups = [group for group in catalog.all_groups(split) if group != target_group]
    if not groups:
        raise RuntimeError(f"no non-target group available in split={split} for {target_group}")
    return groups[int(rng.integers(0, len(groups)))]


def _select_target_and_enrollment(
    catalog: SourceCatalog,
    split: str,
    rng: np.random.Generator,
) -> tuple[SourceRecord, SourceRecord, tuple[str, str]]:
    group = _choose_group(catalog, split, rng)
    records = catalog.records(split, group)
    enrollment = records[0]
    target = records[1 + int(rng.integers(0, len(records) - 1))]
    return enrollment, target, group


def generate_recipes(
    catalog: SourceCatalog,
    split: str,
    count_per_condition: int,
    base_seed: int,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    recipes: list[dict[str, Any]] = []
    duration_choices = tuple(float(x) for x in protocol["target_command_duration_s"])
    enrollment_choices = tuple(float(x) for x in protocol["enrollment_duration_s"])
    overlap_choices = tuple(int(x) for x in protocol["overlap_percent"])
    snr_choices = tuple(float(x) for x in protocol["snr_db"])
    sir_choices = tuple(float(x) for x in protocol["sir_db"])
    rir_probabilities = tuple(float(x) for x in protocol["rir_probability"])
    enrollment_noise_choices = tuple(float(x) for x in protocol["enrollment_noise_snr_db"])
    for condition in CONDITIONS:
        for ordinal in range(count_per_condition):
            recipe_seed = _stable_int(base_seed, split, condition, ordinal)
            rng = np.random.default_rng(recipe_seed)
            enrollment, target, target_group = _select_target_and_enrollment(catalog, split, rng)
            non_target: SourceRecord | None = None
            if "non_target" in condition:
                non_group = _choose_non_target_group(catalog, split, target_group, rng)
                non_target = catalog.records(split, non_group)[int(rng.integers(0, len(catalog.records(split, non_group))))]
            duration_s = float(_choice(rng, duration_choices))
            enrollment_duration_s = float(_choice(rng, enrollment_choices))
            overlap = int(_choice(rng, overlap_choices)) if non_target is not None else 0
            snr_db = float(_choice(rng, snr_choices)) if "noise" in condition else None
            sir_db = float(_choice(rng, sir_choices)) if non_target is not None else None
            rir_probability = float(_choice(rng, rir_probabilities))
            use_rir = bool(catalog.rir[split] and rng.random() < rir_probability)
            rir_path = _choice(rng, catalog.rir[split]) if use_rir else None
            enrollment_noise_snr_db = None
            enrollment_noise_path = None
            if enrollment_noise_choices and rng.random() < 0.25 and catalog.noise[split]:
                enrollment_noise_snr_db = float(_choice(rng, enrollment_noise_choices))
                enrollment_noise_path = _choice(rng, catalog.noise[split])
            target_present_condition = condition in {
                "target_only",
                "target_plus_non_target",
                "target_plus_noise",
                "target_plus_non_target_plus_noise",
            }
            target_payload = _record_payload(target) if target_present_condition else None
            non_target_payload = _record_payload(non_target) if non_target is not None else None
            recipe = {
                "schema_version": 1,
                "recipe_id": f"{split}_{len(recipes):07d}_{condition}",
                "split": split,
                "condition": condition,
                "recipe_seed": int(recipe_seed),
                "base_seed": int(base_seed),
                "enrollment": _record_payload(enrollment),
                "target": target_payload,
                "non_target": non_target_payload,
                "noise": (
                    {"dataset_id": "musan_slr17", "path": _choice(rng, catalog.noise[split])}
                    if "noise" in condition and catalog.noise[split]
                    else None
                ),
                "rir": {"dataset_id": "rirs_noises_slr28", "path": rir_path} if rir_path else None,
                "enrollment_noise": (
                    {"dataset_id": "musan_slr17", "path": enrollment_noise_path}
                    if enrollment_noise_path
                    else None
                ),
                "target_duration_s": duration_s,
                "enrollment_duration_s": enrollment_duration_s,
                "target_start_s": 0.0,
                "non_target_start_s": round(duration_s * (1.0 - overlap / 100.0), 6)
                if non_target is not None
                else None,
                "overlap_percent": overlap,
                "snr_db": snr_db,
                "sir_db": sir_db,
                "rir_probability": rir_probability,
                "enrollment_noise_snr_db": enrollment_noise_snr_db,
                "label_method": "energy_v1_target_priority",
            }
            recipes.append(recipe)
    return recipes


def write_recipes(path: str | Path, recipes: Iterable[dict[str, Any]]) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for recipe in recipes:
            line = json.dumps(recipe, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            handle.write(line)
            digest.update(line.encode("utf-8"))
    return digest.hexdigest().upper()


def read_recipes(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _record_audio(store: AudioStore, payload: dict[str, Any] | None) -> np.ndarray | None:
    if payload is None:
        return None
    return store.read(str(payload["dataset_id"]), str(payload["path"]))


def _render_enrollment(recipe: dict[str, Any], store: AudioStore) -> np.ndarray:
    enrollment = recipe["enrollment"]
    audio = _record_audio(store, enrollment)
    assert audio is not None
    duration_samples = int(round(float(recipe["enrollment_duration_s"]) * SAMPLE_RATE))
    clip = normalize_source(_crop_or_pad(audio, duration_samples, _stable_int(recipe["recipe_seed"], "enroll")))
    noise_payload = recipe.get("enrollment_noise")
    if noise_payload is not None:
        noise_audio = _record_audio(store, noise_payload)
        if noise_audio is None:
            raise RuntimeError("enrollment noise payload did not resolve to audio")
        noise = normalize_source(noise_audio)
        noise = _repeat_to_length(noise, clip.size)
        clip_rms = _source_rms(clip)
        noise_rms = _source_rms(noise)
        if clip_rms > 0 and noise_rms > 0:
            wanted = clip_rms / (10.0 ** (float(recipe["enrollment_noise_snr_db"]) / 20.0))
            clip = clip + _scale_to_rms(noise, wanted)
    return np.clip(clip, -1.0, 1.0).astype(np.float32, copy=False)


def render_recipe(recipe: dict[str, Any], store: AudioStore) -> dict[str, Any]:
    duration_samples = max(1, int(round(float(recipe["target_duration_s"]) * SAMPLE_RATE)))
    non_start = (
        int(round(float(recipe["non_target_start_s"]) * SAMPLE_RATE))
        if recipe.get("non_target") is not None
        else 0
    )
    output_samples = duration_samples
    if recipe.get("non_target") is not None:
        output_samples = max(output_samples, non_start + duration_samples)
    target_source = _record_audio(store, recipe.get("target"))
    non_source = _record_audio(store, recipe.get("non_target"))
    noise_source = _record_audio(store, recipe.get("noise"))
    target_segment = (
        normalize_source(
            _crop_or_pad(target_source, duration_samples, _stable_int(recipe["recipe_seed"], "target"))
        )
        if target_source is not None
        else np.zeros(duration_samples, dtype=np.float32)
    )
    non_segment = (
        normalize_source(
            _crop_or_pad(non_source, duration_samples, _stable_int(recipe["recipe_seed"], "non_target"))
        )
        if non_source is not None
        else np.zeros(duration_samples, dtype=np.float32)
    )
    target_placed = np.zeros(output_samples, dtype=np.float32)
    non_placed = np.zeros(output_samples, dtype=np.float32)
    if recipe.get("target") is not None:
        _place(target_placed, target_segment, 0)
    if recipe.get("non_target") is not None:
        _place(non_placed, non_segment, non_start)
    speech = target_placed.copy()
    if recipe.get("non_target") is not None:
        target_rms = _source_rms(target_segment) if recipe.get("target") is not None else _source_rms(non_segment)
        non_rms = _source_rms(non_segment)
        if non_rms > 0 and recipe.get("sir_db") is not None:
            non_placed *= target_rms / (non_rms * (10.0 ** (float(recipe["sir_db"]) / 20.0)))
        speech = speech + non_placed
    mixture = speech.copy()
    if noise_source is not None:
        noise = normalize_source(noise_source)
        noise = _repeat_to_length(noise, output_samples)
        if recipe.get("snr_db") is not None:
            wanted = _source_rms(speech) / (10.0 ** (float(recipe["snr_db"]) / 20.0))
            noise = _scale_to_rms(noise, wanted)
        else:
            noise = _scale_to_rms(noise, 0.05)
        mixture = mixture + noise
    rir_payload = recipe.get("rir")
    if rir_payload is not None:
        rir = _record_audio(store, rir_payload)
        if rir is not None:
            mixture = _convolve_rir(mixture, rir)
    peak = float(np.max(np.abs(mixture))) if mixture.size else 0.0
    if peak > 0.98:
        mixture = mixture * (0.98 / peak)
    return {
        "mixture": np.clip(mixture, -1.0, 1.0).astype(np.float32, copy=False),
        "target_placed": target_placed,
        "non_target_placed": non_placed,
        "enrollment": _render_enrollment(recipe, store),
    }


def frame_labels(target_placed: np.ndarray, non_target_placed: np.ndarray, frame_count: int) -> np.ndarray:
    target_active = _active_frames(target_placed)
    non_target_active = _active_frames(non_target_placed)
    labels = np.full(frame_count, NON_SPEECH_CLASS, dtype=np.int64)
    for index in range(frame_count):
        target = bool(target_active[index]) if index < target_active.size else False
        non_target = bool(non_target_active[index]) if index < non_target_active.size else False
        if target:
            labels[index] = TARGET_CLASS
        elif non_target:
            labels[index] = NON_TARGET_CLASS
    return labels


def example_from_recipe(recipe: dict[str, Any], store: AudioStore) -> dict[str, Any]:
    rendered = render_recipe(recipe, store)
    features = log_mel_features(rendered["mixture"])
    labels = frame_labels(rendered["target_placed"], rendered["non_target_placed"], features.shape[0])
    return {
        "features": torch.from_numpy(features),
        "labels": torch.from_numpy(labels),
        "target_present": torch.tensor(float(np.any(labels == TARGET_CLASS)), dtype=torch.float32),
        "enrollment": rendered["enrollment"],
        "recipe": recipe,
    }


def collate_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    max_frames = max(int(example["features"].shape[0]) for example in examples)
    batch_size = len(examples)
    features = torch.zeros(batch_size, max_frames, N_MELS, dtype=torch.float32)
    labels = torch.full((batch_size, max_frames), NON_SPEECH_CLASS, dtype=torch.long)
    mask = torch.zeros(batch_size, max_frames, dtype=torch.bool)
    target_present = torch.zeros(batch_size, dtype=torch.float32)
    for index, example in enumerate(examples):
        length = int(example["features"].shape[0])
        features[index, :length] = example["features"]
        labels[index, :length] = example["labels"]
        mask[index, :length] = True
        target_present[index] = example["target_present"]
    return {
        "features": features,
        "labels": labels,
        "mask": mask,
        "target_present": target_present,
        "recipes": [example["recipe"] for example in examples],
        "enrollments": [example["enrollment"] for example in examples],
    }


def compute_train_normalizer(
    recipe_path: str | Path,
    store: AudioStore,
    output_path: str | Path,
    max_recipes: int | None = None,
) -> dict[str, Any]:
    recipes = read_recipes(recipe_path)
    selected = recipes if max_recipes is None else recipes[:max_recipes]
    total = 0
    sum_value = np.zeros(N_MELS, dtype=np.float64)
    sum_square = np.zeros(N_MELS, dtype=np.float64)
    for index, recipe in enumerate(selected, 1):
        features = example_from_recipe(recipe, store)["features"].numpy().astype(np.float64)
        sum_value += features.sum(axis=0)
        sum_square += np.square(features).sum(axis=0)
        total += features.shape[0]
        if index % 256 == 0 or index == len(selected):
            print(f"normalizer progress {index}/{len(selected)}", flush=True)
    if total <= 0:
        raise RuntimeError("normalizer received no training frames")
    mean = sum_value / total
    variance = np.maximum(sum_square / total - np.square(mean), 1e-6)
    normalizer = {
        "schema_version": 1,
        "method": "external_train_only_streaming_mean_std_v1",
        "recipe_path": str(recipe_path),
        "recipe_count": len(selected),
        "frame_count": total,
        "mean": mean.astype(np.float32).tolist(),
        "std": np.sqrt(variance).astype(np.float32).tolist(),
        "source_audio_cache": store.cache_stats(),
    }
    write_json(output_path, normalizer)
    return normalizer


def normalize_features(features: torch.Tensor, normalizer: dict[str, Any]) -> torch.Tensor:
    mean = torch.tensor(normalizer["mean"], dtype=features.dtype, device=features.device)
    std = torch.tensor(normalizer["std"], dtype=features.dtype, device=features.device)
    return (features - mean.view(1, 1, -1)) / std.clamp_min(1e-4).view(1, 1, -1)
