from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from ..runtime.r2g4_runtime import (
        R2G4Engine,
        SubmissionRuntime,
        _cluster_online,
        _normalise_device,
        _pick_text,
        _pool_track_text,
        _resolve_model_root,
        _text_coverage,
        clean_text,
        infer_model,
        load_model,
    )
except ImportError:  # pragma: no cover
    from runtime.r2g4_runtime import (
        R2G4Engine,
        SubmissionRuntime,
        _cluster_online,
        _normalise_device,
        _pick_text,
        _pool_track_text,
        _resolve_model_root,
        _text_coverage,
        clean_text,
        infer_model,
        load_model,
    )


class RuntimePureTests(unittest.TestCase):
    def test_prediction_only_text_guard(self) -> None:
        self.assertEqual(clean_text("<|zh|>打开 灯"), "打开灯")
        self.assertEqual(clean_text("abc@@@"), "")
        self.assertEqual(clean_text("哈哈哈哈哈哈"), "")

    def test_text_pool_prefers_agreement_then_firered(self) -> None:
        self.assertEqual(
            _pick_text({"firered": "打开灯", "sensevoice": "打开灯", "paraformer": "关灯"}),
            "打开灯",
        )

    def test_wake_coverage_is_input_only(self) -> None:
        self.assertEqual(_text_coverage("你好科慕", "<|zh|>你好科慕"), 1.0)
        self.assertGreaterEqual(_text_coverage("hi colmo", "hi colmo"), 0.99)
        self.assertLess(_text_coverage("你好科慕", "打开灯"), 0.5)

    def test_empty_rescue_text_filters(self) -> None:
        try:
            from ..runtime.text_postprocess import accept_empty_rescue_text, wake_logical_samples
        except ImportError:
            from runtime.text_postprocess import accept_empty_rescue_text, wake_logical_samples

        self.assertTrue(accept_empty_rescue_text("打开干衣机门"))
        self.assertTrue(accept_empty_rescue_text("播放少儿版红楼梦"))
        self.assertFalse(accept_empty_rescue_text("把空调温度设成十八"))
        self.assertFalse(accept_empty_rescue_text("请给我把温度调到二十三度"))
        self.assertFalse(accept_empty_rescue_text("我想听郭德纲的相声"))
        self.assertTrue(accept_empty_rescue_text("播放器里的旅行音乐"))
        self.assertEqual(wake_logical_samples("小爱"), (12800, 6400))
        self.assertEqual(wake_logical_samples("打开灯"), (16000, 8000))
        self.assertEqual(wake_logical_samples("小度小度"), (19200, 9600))

    def test_triple_agree_fill_and_junk_long_clear(self) -> None:
        try:
            from ..runtime.text_postprocess import maybe_junk_long_clear, maybe_triple_agree_fill
        except ImportError:
            from runtime.text_postprocess import maybe_junk_long_clear, maybe_triple_agree_fill

        filled = maybe_triple_agree_fill(
            "",
            "打开客厅灯",
            "打开客厅灯",
            "打开客厅灯",
            score=0.40,
        )
        self.assertEqual(filled, "打开客厅灯")
        self.assertEqual(
            maybe_triple_agree_fill("", "打开客厅灯", "关掉客厅灯", "打开客厅灯", score=0.40),
            "",
        )
        self.assertEqual(
            maybe_triple_agree_fill("", "打开客厅灯", "打开客厅灯", "打开客厅灯", score=0.55),
            "",
        )
        junk = "一二三四五六七八九十十一"
        self.assertEqual(
            maybe_junk_long_clear(junk, score=0.50, adjacent=3),
            "",
        )
        self.assertEqual(
            maybe_junk_long_clear("打开空调温度到二十六度", score=0.50, adjacent=3),
            "打开空调温度到二十六度",
        )

    def test_latin_long_clear(self) -> None:
        try:
            from ..runtime.text_postprocess import maybe_latin_long_clear
        except ImportError:
            from runtime.text_postprocess import maybe_latin_long_clear

        eng = "itsthroughaframeofoneofourstaffmembers"
        self.assertEqual(maybe_latin_long_clear(eng), "")
        self.assertEqual(maybe_latin_long_clear("打开灯"), "打开灯")
        self.assertEqual(maybe_latin_long_clear("abc"), "abc")

    def test_auto_device_selects_cuda_or_cpu_without_invalid_value(self) -> None:
        try:
            import torch

            expected = "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            expected = "cpu"
        self.assertEqual(_normalise_device("auto"), expected)

    def test_nested_weight_path_resolves_staged_package_root(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            package = Path(root)
            for name in (
                "clearvoice_runtime", "campp", "eres2netv2", "sensevoice",
                "paraformer", "firered_code", "firered_model",
            ):
                (package / name).mkdir()
            weight = package / "firered_model" / "model.pth.tar"
            weight.write_bytes(b"fixture")
            self.assertEqual(_resolve_model_root(weight), package.resolve())

    def test_tensor_batch_separator_path_and_file_fallback(self) -> None:
        class TensorSeparator:
            def __init__(self, fail: bool = False) -> None:
                self.fail = fail
                self.tensor_calls = 0
                self.file_calls = 0

            def separate(self, chunks: np.ndarray) -> np.ndarray:
                self.tensor_calls += 1
                if self.fail:
                    raise RuntimeError("shape mismatch")
                return np.stack([chunks, -chunks], axis=1)

            def separate_file(self, _path: Path, length: int) -> np.ndarray:
                self.file_calls += 1
                return np.stack([
                    np.ones(length, dtype=np.float32),
                    np.zeros(length, dtype=np.float32),
                ])

        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            config = {
                "profile": "r2g3_track_fixed",
                "sample_rate": 4,
                "window_samples": 8,
                "hop_samples": 4,
                "separation_mode": "tensor_batch",
            }
            audio = np.arange(12, dtype=np.float32)

            tensor_engine = R2G4Engine(config, "cpu")
            tensor_separator = TensorSeparator()
            tensor_engine.separator = tensor_separator
            tracks, _paths, mode = tensor_engine._separate_windows(audio, [0, 4], root_path, "tensor")
            self.assertEqual(mode, "tensor_batch")
            self.assertEqual(tracks.shape, (2, 2, 8))
            self.assertEqual(tensor_separator.tensor_calls, 1)
            self.assertEqual(tensor_separator.file_calls, 0)

            fallback_engine = R2G4Engine(config, "cpu")
            fallback_separator = TensorSeparator(fail=True)
            fallback_engine.separator = fallback_separator
            tracks, _paths, mode = fallback_engine._separate_windows(audio, [0, 4], root_path, "fallback")
            self.assertEqual(mode, "official_file")
            self.assertEqual(tracks.shape, (2, 2, 8))
            self.assertEqual(fallback_separator.tensor_calls, 1)
            self.assertEqual(fallback_separator.file_calls, 2)
            self.assertTrue(any("tensor_batch" in item for item in fallback_engine.last_trace["separator_errors"]))

    def test_track_pool_uses_family_support_and_stable_priority(self) -> None:
        self.assertEqual(
            _pool_track_text([
                ("firered", 1, "打开灯"),
                ("sensevoice", 1, "打开灯"),
                ("paraformer", 1, "关灯"),
                ("firered", 2, "开灯"),
            ]),
            "打开灯",
        )

    def test_online_cluster_keeps_adjacent_tracks(self) -> None:
        unit = [1.0, 0.0]
        nodes = []
        for window_index in range(2):
            for track_index, vector in enumerate((unit, [0.0, 1.0])):
                nodes.append({
                    "node_id": f"n{window_index}_{track_index}",
                    "window_index": window_index,
                    "start": window_index * 160,
                    "campp": vector,
                    "eres": vector,
                    "wave": [0.0] * 320,
                    "activity_fraction": 1.0,
                })
        clusters = _cluster_online(nodes, 320, 160)
        self.assertEqual(len(clusters), 2)
        self.assertEqual([len(cluster["nodes"]) for cluster in clusters], [2, 2])

    def test_online_r2g3_path_with_input_only_fake_models(self) -> None:
        try:
            import soundfile as sf
        except ImportError:  # pragma: no cover
            self.skipTest("soundfile unavailable")

        class FakeSeparator:
            def separate_file(self, path: Path, length: int) -> np.ndarray:
                left_value = 0.05 if str(path).startswith(str(path.parent / "wake")) else 0.051
                left = np.full(length, left_value, dtype=np.float32)
                right = np.full(length, 0.01, dtype=np.float32)
                return np.stack([left, right])

        class FakeSpeaker:
            def embedding_many(self, paths):
                return [
                    np.array([1.0, 0.0] if str(path).endswith("_0.wav") else [0.0, 1.0], dtype=np.float32)
                    for path in paths
                ]

            def embedding(self, path):
                return self.embedding_many([path])[0]

        class FakeAsr:
            def transcribe(self, path):
                name = Path(path).name
                if name.startswith("wake_track") or name.startswith("wake_global"):
                    return "你好科慕"
                return "打开灯"

        engine = R2G4Engine(
            {"profile": "r2g3_track_fixed", "threshold": 0.45, "sample_rate": 16000,
             "window_samples": 32000, "hop_samples": 16000},
            "cpu",
        )
        engine.separator = FakeSeparator()
        engine.campp = FakeSpeaker()
        engine.eres = FakeSpeaker()
        engine.firered = FakeAsr()
        engine.asr = {"sensevoice": FakeAsr(), "paraformer": FakeAsr()}
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            wake_path = root_path / "wake.wav"
            command_path = root_path / "command.wav"
            sf.write(wake_path, np.full(40000, 0.1, dtype=np.float32), 16000, subtype="PCM_16")
            sf.write(command_path, np.full(40000, 0.1, dtype=np.float32), 16000, subtype="PCM_16")
            text = engine.predict({
                "wake_audio_path": str(wake_path),
                "wake_text": "你好科慕",
                "command_audio_path": str(command_path),
            })
        self.assertEqual(text, "打开灯")
        self.assertTrue(engine.last_trace["accepted"])
        self.assertGreaterEqual(engine.last_trace["paths"][0]["persistent_support_windows"], 2)

    def test_text_postprocess_gray_and_raw_challenger(self) -> None:
        try:
            from ..runtime.text_postprocess import (
                is_junk_track_text,
                maybe_raw_challenger,
                should_decode,
            )
        except ImportError:
            from runtime.text_postprocess import (
                is_junk_track_text,
                maybe_raw_challenger,
                should_decode,
            )

        self.assertEqual(should_decode(0.46, 3), (True, "accepted"))
        self.assertEqual(should_decode(0.43, 2), (True, "gray_fill"))
        self.assertEqual(should_decode(0.43, 5), (False, "reject"))
        self.assertEqual(
            should_decode(0.46, 4, long_adj_reject=True, long_adj_score_max=0.48, long_adj_min=4),
            (False, "long_adj_reject"),
        )
        self.assertEqual(
            should_decode(0.50, 8, long_adj_reject=True, long_adj_score_max=0.48, long_adj_min=4),
            (True, "accepted"),
        )
        self.assertTrue(is_junk_track_text("aaaaaaaaaaaaaaaaaa"))
        self.assertEqual(
            maybe_raw_challenger("hello world hello world", "打开节能模式", ["打开灯"]),
            "打开节能模式",
        )
        try:
            from ..runtime.text_postprocess import pick_prefer_track_firered
        except ImportError:
            from runtime.text_postprocess import pick_prefer_track_firered
        self.assertEqual(
            pick_prefer_track_firered(
                [("sensevoice", 1, "关灯"), ("firered", 1, "打开灯")],
                "关灯",
            ),
            "打开灯",
        )
        self.assertEqual(pick_prefer_track_firered([("sensevoice", 1, "关灯")], "关灯"), "关灯")

    def test_phonetic_coverage_matches_enroll_rescue_unit(self) -> None:
        try:
            from ..runtime.text_postprocess import (
                phonetic_coverage,
                phonetic_dual_keep_n,
                phonetic_energy_veto,
                phonetic_pair_ok,
            )
        except ImportError:
            from runtime.text_postprocess import (
                phonetic_coverage,
                phonetic_dual_keep_n,
                phonetic_energy_veto,
                phonetic_pair_ok,
            )

        match = phonetic_coverage("hi colmo", "嗨科姆")
        miss = phonetic_coverage("hi colmo", "let's go")
        self.assertGreaterEqual(match, 0.5)
        self.assertGreater(match, miss)
        self.assertTrue(phonetic_energy_veto(0.05, 0.60))
        self.assertFalse(phonetic_energy_veto(0.40, 0.60))
        self.assertEqual(phonetic_dual_keep_n(0.50, 0.20), 1)
        self.assertEqual(phonetic_dual_keep_n(0.20, 0.18), 2)
        self.assertEqual(phonetic_pair_ok(0.46, 3), (True, "accepted"))
        self.assertEqual(phonetic_pair_ok(0.44, 1), (False, "below_045"))
        self.assertEqual(phonetic_pair_ok(0.46, 4), (False, "long_adj_reject"))

    def test_v5_fallback_is_loaded_lazily_after_r2_failure(self) -> None:
        class FakeEngine:
            def __init__(self, text: str, fail: bool = False) -> None:
                self.text = text
                self.fail = fail
                self.load_count = 0

            def load(self) -> None:
                self.load_count += 1

            def predict(self, _sample) -> str:
                if self.fail:
                    raise RuntimeError("r2 failure")
                return self.text

        runtime = SubmissionRuntime({"profile": "r2g3_track_fixed"}, "cpu")
        r2 = FakeEngine("r2")
        v5 = FakeEngine("v5")
        runtime.r2 = r2
        runtime.v5 = v5
        runtime.load()
        self.assertEqual(r2.load_count, 1)
        self.assertEqual(v5.load_count, 0)
        self.assertEqual(runtime.predict({}), "r2")
        r2.fail = True
        self.assertEqual(runtime.predict({}), "v5")
        self.assertEqual(v5.load_count, 1)
        self.assertIsNone(runtime.r2)

    def test_official_load_model_degrades_when_both_engines_are_missing(self) -> None:
        runtime = load_model("/definitely/missing/model", "cpu")
        self.assertIsNotNone(runtime.r2_error)
        self.assertIsNotNone(runtime.v5_error)
        self.assertEqual(infer_model(runtime, "cpu", {"wake_audio_path": "missing.wav", "command_audio_path": "missing.wav"}), "")
        self.assertEqual(
            _pick_text({"firered": "打开灯", "sensevoice": "", "paraformer": "关灯"}),
            "打开灯",
        )


if __name__ == "__main__":
    unittest.main()
