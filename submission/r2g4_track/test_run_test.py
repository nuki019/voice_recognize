from __future__ import annotations

import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

try:
    # Works when discovered as ``submission.r2g4_track.test_run_test``.
    from . import run_test as run_test_module
    from .run_test import HarnessError, _official_backend_config, infer_model, load_config, load_model, main, parse_samples, run_harness
except ImportError:  # pragma: no cover - direct ``python test_run_test.py`` mode
    import run_test as run_test_module
    from run_test import HarnessError, _official_backend_config, infer_model, load_config, load_model, main, parse_samples, run_harness


class HarnessTests(unittest.TestCase):
    def write_jsonl(self, path: Path, rows: list[dict]) -> None:
        path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")

    def test_jsonl_preserves_mixed_id_types_and_strips_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            self.write_jsonl(
                source,
                [
                    {"id": 7, "wake_audio": "wake.wav", "wake_text": "hi", "command_audio": "cmd.wav", "识别文本": "secret", "label": "pos"},
                    {"id": "x-2", "唤醒音频": "wake2.wav", "唤醒文本": "你好", "待识别音频": "cmd2.wav"},
                ],
            )
            samples, info = parse_samples(source, data_root=root / "data")
            self.assertEqual([sample.id for sample in samples], [7, "x-2"])
            self.assertEqual(info["forbidden_input_field_occurrences"], 2)
            self.assertFalse(hasattr(samples[0], "label"))

    def test_json_array_and_duplicate_guard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            source.write_text(json.dumps([{"id": 1}, {"id": "2"}]), encoding="utf-8")
            samples, _ = parse_samples(source)
            self.assertEqual([sample.id for sample in samples], [1, "2"])
            string_samples, _ = parse_samples(source, id_mode="string")
            self.assertEqual([sample.id for sample in string_samples], ["1", "2"])
            duplicate = root / "duplicate.jsonl"
            self.write_jsonl(duplicate, [{"id": 1}, {"id": 1}])
            with self.assertRaises(HarnessError):
                parse_samples(duplicate)
            string_duplicate = root / "string_duplicate.jsonl"
            self.write_jsonl(string_duplicate, [{"id": 1}, {"id": "1"}])
            with self.assertRaises(HarnessError):
                parse_samples(string_duplicate)

            envelope = root / "envelope.json"
            envelope.write_text(
                json.dumps({"result": {"results": [{"id": "enveloped"}]}}),
                encoding="utf-8",
            )
            envelope_samples, _ = parse_samples(envelope)
            self.assertEqual([sample.id for sample in envelope_samples], ["enveloped"])

    def test_atomic_harness_fallback_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            output = root / "out.json"
            report = root / "runtime.json"
            self.write_jsonl(source, [{"id": 1}, {"id": "two"}])
            runtime = run_harness(
                input_path=source,
                output_path=output,
                runtime_report_path=report,
                backend="stub",
                backend_config={"echo_wake_text": True, "fail_indices": [1], "fallback_content": "fallback"},
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual([row["id"] for row in payload["result"]["results"]], [1, "two"])
            self.assertEqual(payload["result"]["results"][0]["content"], "")
            self.assertEqual(payload["result"]["results"][1]["content"], "fallback")
            self.assertEqual(runtime["fallback_count"], 1)
            self.assertEqual(runtime["status"], "COMPLETE_WITH_FALLBACK")
            self.assertEqual(list(output.parent.glob("*.partial")), [])

    def test_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            self.write_jsonl(source, [{"id": 1, "command_audio": "../outside.wav"}])
            with self.assertRaises(HarnessError):
                parse_samples(source, data_root=root / "data")

    def test_relative_and_absolute_audio_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            (data / "test").mkdir(parents=True)
            relative_wake = data / "test" / "wake.wav"
            relative_command = data / "test" / "command.wav"
            absolute_wake = root / "outside_wake.wav"
            absolute_command = root / "outside_command.wav"
            for path in (relative_wake, relative_command, absolute_wake, absolute_command):
                path.write_bytes(b"fixture")
            source = root / "input.jsonl"
            self.write_jsonl(
                source,
                [
                    {
                        "id": 1,
                        "唤醒音频": str(absolute_wake),
                        "唤醒文本": "你好",
                        "识别音频": str(absolute_command),
                    },
                    {
                        "id": "relative",
                        "唤醒音频": "test/wake.wav",
                        "唤醒文本": "你好",
                        "识别音频": "test/command.wav",
                    },
                ],
            )
            samples, _ = parse_samples(source, data_root=data, require_audio=True)
            self.assertEqual(samples[0].wake_audio_path, str(absolute_wake.resolve()))
            self.assertEqual(samples[1].command_audio_path, str(relative_command.resolve()))

    def test_output_and_report_paths_must_be_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            self.write_jsonl(source, [{"id": "one"}])
            target = root / "same.json"
            with self.assertRaises(HarnessError):
                run_harness(input_path=source, output_path=target, runtime_report_path=target)

    def test_jsonl_output_contains_only_strict_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            output = root / "out.jsonl"
            self.write_jsonl(source, [{"id": False}])
            run_harness(input_path=source, output_path=output, output_format="jsonl")
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(row, {"id": False, "content": ""})
            self.assertEqual(set(row), {"id", "content"})

    def test_explicit_profile_config_controls_stub_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            output = root / "out.json"
            report = root / "runtime.json"
            config = root / "profile.json"
            self.write_jsonl(source, [{"id": "fail-me"}, {"id": 2}])
            config.write_text(
                json.dumps(
                    {
                        "profile": "r2g4_test_profile",
                        "device": "cuda:0",
                        "runtime": {
                            "kind": "stub",
                            "default_content": "from-config",
                            "content_by_id": {"2": "by-id"},
                            "fail_ids": ["fail-me"],
                        },
                        "fallback": {"enabled": True, "content": "fallback"},
                        "allow_network": True,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                main(
                    [
                        "--input",
                        str(source),
                        "--output",
                        str(output),
                        "--runtime-report",
                        str(report),
                        "--config",
                        str(config),
                        "--device",
                        "cpu",
                    ]
                ),
                0,
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            runtime = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual([row["content"] for row in payload["result"]["results"]], ["fallback", "by-id"])
            self.assertEqual(runtime["profile"], "r2g4_test_profile")
            self.assertEqual(runtime["fallback_count"], 1)
            self.assertEqual(runtime["backend"]["spec"], "stub")
            self.assertEqual(runtime["backend"]["config"]["device"], "cpu")
            self.assertFalse(runtime["data_boundary"]["network_allowed"])

    def test_official_boolean_profile_writes_compatibility_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            output = root / "out.json"
            report = root / "runtime.json"
            config = root / "profile.json"
            self.write_jsonl(source, [{"id": 1}])
            config.write_text(
                json.dumps(
                    {
                        "profile": "r2g4_test_profile",
                        "runtime": {"kind": "stub", "default_content": ""},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                main(
                    [
                        "--input",
                        str(source),
                        "--output",
                        str(output),
                        "--runtime-report",
                        str(report),
                        "--config",
                        str(config),
                        "--profile",
                    ]
                ),
                0,
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            result = payload["result"]
            self.assertIn("avg_dur", result)
            self.assertIn("cpu_mem", result)
            self.assertIn("gpu_mem", result)
            runtime = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(runtime["profile_enabled"])

    def test_official_config_global_is_flattened_without_harness_controls(self) -> None:
        previous = dict(run_test_module.CONFIG)
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "official.json"
                path.write_text(
                    json.dumps(
                        {
                            "profile": "r2g3_track_fixed",
                            "backend": "ignored",
                            "runtime": {"kind": "module"},
                            "backend_config": {"threshold": 0.45, "models": {}},
                        }
                    ),
                    encoding="utf-8",
                )
                loaded = load_config(path)
                self.assertEqual(loaded["profile"], "r2g3_track_fixed")
                flattened = _official_backend_config("/tmp/model.pt", "cpu")
                self.assertEqual(flattened["threshold"], 0.45)
                self.assertNotIn("backend", flattened)
                self.assertNotIn("runtime", flattened)
                self.assertNotIn("models", flattened)
        finally:
            run_test_module.CONFIG = previous

    def test_official_load_model_passes_global_config_to_runtime_factory(self) -> None:
        try:
            from .runtime import r2g4_runtime as runtime_module
        except ModuleNotFoundError as exc:  # pragma: no cover - light env
            if exc.name == "numpy":
                self.skipTest("runtime dependency numpy is not installed in this lightweight test environment")
            try:
                from runtime import r2g4_runtime as runtime_module
            except ModuleNotFoundError as exc:
                if exc.name == "numpy":
                    self.skipTest("runtime dependency numpy is not installed in this lightweight test environment")
                raise
        except ImportError:  # pragma: no cover - direct script mode
            from runtime import r2g4_runtime as runtime_module

        class FakeRuntime:
            def __init__(self, config):
                self.config = dict(config)
                self.loaded = False

            def load(self):
                self.loaded = True

            def predict(self, sample):
                return "ok"

        previous = dict(run_test_module.CONFIG)
        try:
            run_test_module.CONFIG = {
                "profile": "r2g3_track_fixed",
                "backend": "ignored",
                "backend_config": {"threshold": 0.45},
            }
            with mock.patch.object(runtime_module, "factory", side_effect=lambda config: FakeRuntime(config)):
                model = load_model("/tmp/model.pt", "cpu")
            self.assertTrue(model.loaded)
            self.assertEqual(model.config["threshold"], 0.45)
            self.assertEqual(model.config["model_path"], "/tmp/model.pt")
            self.assertNotIn("backend", model.config)
        finally:
            run_test_module.CONFIG = previous

    def test_infer_model_accepts_announcement_input_data(self) -> None:
        class FakeRuntime:
            device = "cuda:0"

        captured: dict = {}

        def fake_infer(model, device, sample):
            captured["model"] = model
            captured["device"] = device
            captured["sample"] = sample
            return "ok"

        previous = run_test_module._OFFICIAL_RUNTIME
        try:
            run_test_module._OFFICIAL_RUNTIME = FakeRuntime()
            try:
                target = "runtime.r2g4_runtime.infer_model"
                with mock.patch(target, fake_infer):
                    text = infer_model({"id": 1, "唤醒音频": "w.wav", "唤醒文本": "hi", "识别音频": "c.wav"})
            except ModuleNotFoundError:
                with mock.patch("submission.r2g4_track.runtime.r2g4_runtime.infer_model", fake_infer):
                    text = infer_model({"id": 1, "唤醒音频": "w.wav", "唤醒文本": "hi", "识别音频": "c.wav"})
            self.assertEqual(text, "ok")
            self.assertEqual(captured["device"], "cuda:0")
            self.assertEqual(captured["sample"]["wake_text"], "hi")
            self.assertEqual(captured["sample"]["command_audio_path"], "c.wav")
        finally:
            run_test_module._OFFICIAL_RUNTIME = previous


if __name__ == "__main__":
    unittest.main()
