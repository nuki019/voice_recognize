from __future__ import annotations

import unittest

from src.v29_p1b6_v5_firered_joint import accepted_replace, build_manifests, evaluate_rows, text_guard


class P1B6GuardTests(unittest.TestCase):
    def test_guard_accepts_normal_text(self) -> None:
        result = text_guard("打开空调。")
        self.assertTrue(result["passed"])
        self.assertEqual(result["text"], "打开空调")

    def test_guard_rejects_empty_error_and_repetition(self) -> None:
        self.assertIn("empty", text_guard("")["reasons"])
        self.assertIn("model_status_not_ok", text_guard("打开灯", "error")["reasons"])
        self.assertIn("single_character_run", text_guard("啊啊啊啊啊啊")["reasons"])
        self.assertIn("periodic_suffix_repetition", text_guard("天气天气天气天气")["reasons"])

    def test_accepted_replace_preserves_v5_mask_and_falls_back(self) -> None:
        self.assertEqual(accepted_replace("", "打开灯", "ok")["source"], "v5_rejected")
        self.assertEqual(accepted_replace("打开空调", "关闭空调", "ok")["text"], "关闭空调")
        fallback = accepted_replace("打开空调", "啊啊啊啊啊啊", "ok")
        self.assertEqual(fallback["source"], "v5_fallback")
        self.assertEqual(fallback["text"], "打开空调")


class P1B6ManifestTests(unittest.TestCase):
    def _rows(self):
        wakes = []
        recipes = []
        conditions = (
            "clean_target_present",
            "wake_non_target_louder_command_clean",
            "command_target_non_target_overlap",
            "wake_contamination_command_overlap",
            "target_absent",
            "wrong_enrollment",
        )
        for speaker in ("S1", "S2"):
            wakes.append({"wake_id": f"w_{speaker}", "speaker_id": speaker, "split": "calibration", "wake_audio": f"C:/{speaker}.wav", "wake_audio_sha256": speaker, "wake_text": "你好"})
        for condition in conditions:
            for index in range(8):
                recipes.append({
                    "row_id": f"{condition}_{index:02d}",
                    "split": "calibration",
                    "condition": condition,
                    "target_present": condition not in {"target_absent", "wrong_enrollment"},
                    "wake_id": "w_S1",
                    "wrong_wake_id": "w_S2",
                    "intended_target_speaker_id": "S1",
                    "command_audio": f"C:/{condition}_{index}.wav",
                    "command_audio_sha256": f"h{index}",
                    "command_text": "打开灯",
                })
        return recipes, wakes

    def test_smoke_is_balanced_and_wrong_enrollment_uses_wrong_wake(self) -> None:
        recipes, wakes = self._rows()
        neutral, key = build_manifests(recipes, wakes, "smoke")
        self.assertEqual(len(neutral), 48)
        wrong = [(n, k) for n, k in zip(neutral, key) if k["condition"] == "wrong_enrollment"]
        self.assertEqual(len(wrong), 8)
        self.assertTrue(all(item[0]["唤醒音频"].endswith("S2.wav") for item in wrong))
        self.assertTrue(all(item[1]["reference_text"] is None for item in wrong))


class P1B6EvaluationTests(unittest.TestCase):
    def test_mask_invariance_and_cer_improvement(self) -> None:
        key = [
            {"row_id": "p", "condition": "clean_target_present", "target_present": True, "reference_text": "打开灯"},
            {"row_id": "n", "condition": "target_absent", "target_present": False, "reference_text": None},
        ]
        v5 = [{"row_id": "p", "text": "打开门"}, {"row_id": "n", "text": ""}]
        fire = [{"row_id": "p", "text": "打开灯", "status": "ok"}, {"row_id": "n", "text": "随便", "status": "ok"}]
        details, summary = evaluate_rows(key, v5, fire)
        self.assertEqual(summary["mask_mismatches"], 0)
        self.assertEqual(summary["helped"], 1)
        self.assertLess(summary["joint_cer"], summary["v5_cer"])
        self.assertEqual(summary["joint_rr"], summary["v5_rr"])
        self.assertEqual(details[1]["joint_source"], "v5_rejected")


if __name__ == "__main__":
    unittest.main()
