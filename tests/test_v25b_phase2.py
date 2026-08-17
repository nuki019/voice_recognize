import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.v25b_phase2_v02 import enrollment_swap_loss
from src.v25b_phase2_v02 import load_config
from src.v25b_phase2_v02 import load_patch_manifest
from src.v25b_phase2_v02 import safe_external_path
from src.v25b_pvad_scaffold import PVADArchitecture
from src.v25b_pvad_scaffold import build_torch_module
from src.v25b_pvad_scaffold import expected_parameter_count


ROOT = Path(__file__).resolve().parents[1]


class Phase2ProtocolTests(unittest.TestCase):
    def test_frozen_config_values(self) -> None:
        config = load_config(ROOT / "configs" / "v25b_phase2_v02_experiment.json")
        self.assertEqual(config["variants"]["v0.2"]["pooling"]["top_k_ratio"], 0.25)
        self.assertEqual(config["variants"]["v0.2"]["pooling"]["temperature"], 0.5)
        self.assertEqual(config["variants"]["v0.2"]["enrollment_swap"]["margin"], 0.2)
        self.assertEqual(config["variants"]["v0.2"]["enrollment_swap"]["loss_weight"], 0.25)
        self.assertEqual(tuple(config["seeds"]), (20260808, 20260809))

    def test_patch_manifest_is_exactly_57_rows(self) -> None:
        config_path = ROOT / "configs" / "v25b_phase2_v02_experiment.json"
        config = load_config(config_path)
        payload, ids = load_patch_manifest(ROOT / "configs" / "v25b_phase2_label_patch_manifest.json", config)
        self.assertEqual(payload["patch_count"], 57)
        self.assertEqual(len(ids), 57)
        self.assertTrue(all(row["frame_labels_unchanged"] for row in payload["rows"]))

    def test_model_parameter_count_and_masked_pooling(self) -> None:
        torch.manual_seed(7)
        model = build_torch_module(
            PVADArchitecture(),
            pooling="masked_topk_normalized_logsumexp",
            top_k_ratio=0.25,
            temperature=0.5,
        )
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), expected_parameter_count())
        mel = torch.randn(2, 9, 80)
        embedding = torch.randn(2, 192)
        mask = torch.tensor(
            [[True, True, True, True, True, True, False, False, False],
             [True, True, True, True, True, True, True, True, True]],
            dtype=torch.bool,
        )
        output = model(mel, embedding, mask)
        self.assertEqual(tuple(output["frame_logits"].shape), (2, 9, 3))
        self.assertEqual(tuple(output["target_present_logit"].shape), (2,))
        self.assertEqual(tuple(output["utterance_frame_logits"].shape), (2, 9))
        for index in range(2):
            values = output["utterance_frame_logits"][index][mask[index]]
            k = max(1, int(torch.ceil(values.new_tensor(values.numel() * 0.25)).item()))
            top = torch.topk(values, k).values
            expected = 0.5 * torch.logsumexp(top / 0.5, dim=0) - 0.5 * torch.log(top.new_tensor(float(k)))
            self.assertTrue(torch.allclose(output["target_present_logit"][index], expected, atol=1e-6))

    def test_mean_pooling_preserves_phase1_formula(self) -> None:
        torch.manual_seed(9)
        model = build_torch_module(PVADArchitecture(), pooling="mean_unmasked")
        output = model(torch.randn(2, 5, 80), torch.randn(2, 192))
        expected = output["utterance_frame_logits"].mean(dim=1)
        self.assertTrue(torch.allclose(output["target_present_logit"], expected))

    def test_enrollment_swap_margin(self) -> None:
        correct = {"target_present_logit": torch.tensor([0.8, 0.2, 0.7])}
        swapped = {"target_present_logit": torch.tensor([0.6, 0.1, 0.8])}
        batch = {
            "target_present": torch.tensor([1.0, 1.0, 0.0]),
            "swap_valid": torch.tensor([True, True, True]),
        }
        loss = enrollment_swap_loss(correct, swapped, batch, margin=0.2)
        self.assertAlmostEqual(float(loss), 0.05, places=6)

    def test_dataset_a_path_is_rejected(self) -> None:
        with self.assertRaises(RuntimeError):
            safe_external_path(ROOT / "datasetA")

    def test_successor_recipe_receipt_is_frozen_before_model_access(self) -> None:
        receipt_path = Path(r"D:\XH-202615_V25b_successor_holdout\phase2\successor_recipe_freeze_receipt.json")
        self.assertTrue(receipt_path.is_file())
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "FROZEN_SUCCESSOR_MIXTURE_RECIPES")
        self.assertFalse(receipt["model_access_before_freeze"]["pvad_checkpoint_loaded"])
        self.assertFalse(receipt["model_access_before_freeze"]["campp_model_loaded"])
        self.assertEqual(receipt["recipe_protocol"]["recipe_count"], 1536)


if __name__ == "__main__":
    unittest.main()
