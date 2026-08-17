"""Full external train/dev run for the V32 clean-room BSRNN-TSE mainline."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

import src.v32_bsrnn_tse_external as base
from src.v30_waketrack_p0b_train import WakeTrackDataset
from src.v32b_bsrnn_tse_capacity_recovery import GatedBandSplitTSE, evaluate, normalized_loss_terms


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v32c_bsrnn_tse_full_external_train_protocol.json"


def selection_score(metrics: dict[str, float]) -> tuple[float, float]:
    if metrics["negative_attenuation_db_mean"] < 6.0:
        return (-math.inf, -metrics["composite_loss"])
    primary = metrics["overlap_si_sdr_improvement_db_mean"] + 2.0 * metrics["overlap_target_attribution_accuracy"]
    return (primary, -metrics["composite_loss"])


def make_loader(dataset: WakeTrackDataset, protocol: dict[str, Any], shuffle: bool, seed: int) -> DataLoader:
    workers = int(protocol["training"]["num_workers"])
    return DataLoader(
        dataset,
        batch_size=int(protocol["training"]["batch_size"]),
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=workers,
        prefetch_factor=int(protocol["training"]["prefetch_factor"]) if workers else None,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = base.read_json(protocol_path)
    root = Path(protocol["output"]["root"]).resolve()
    receipt_path = root / protocol["output"]["receipt"]
    if receipt_path.exists():
        return base.read_json(receipt_path)
    with base.single_writer_lock(root / protocol["output"]["writer_lock"]):
        if receipt_path.exists():
            return base.read_json(receipt_path)
        for key in ("v32b_no_go_receipt", "late_epoch_diagnostic"):
            path = Path(protocol["supersedes"][key]).resolve()
            if base.sha256_file(path) != protocol["supersedes"][f"{key}_sha256"]:
                raise RuntimeError(f"successor parent hash mismatch: {key}")
        seed = int(protocol["training"]["seed"])
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        recipes, source_paths, embeddings = base.load_context(protocol)
        train_rows = [row for row in recipes if row["split"] == "train"]
        dev_rows = [row for row in recipes if row["split"] == "dev"]
        if len(train_rows) != int(protocol["data"]["train_rows"]) or len(dev_rows) != int(protocol["data"]["dev_rows"]):
            raise RuntimeError("frozen train/dev row count mismatch")
        if any(row["split"] == "evaluation" for row in train_rows + dev_rows):
            raise RuntimeError("sealed evaluation row escaped")
        quick_dev_rows = base.deterministic_subset(
            recipes, "dev", list(protocol["data"]["conditions"]),
            int(protocol["data"]["quick_dev_per_condition"]), protocol["protocol_id"],
        )
        train_dataset = WakeTrackDataset(train_rows, source_paths, embeddings, protocol["data"])
        quick_dataset = WakeTrackDataset(quick_dev_rows, source_paths, embeddings, protocol["data"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_enabled = device.type == "cuda" and protocol["training"]["amp_dtype"] == "bfloat16"
        model = GatedBandSplitTSE(protocol["model"]).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(protocol["training"]["learning_rate"]),
            weight_decay=float(protocol["training"]["weight_decay"]),
        )
        quick_loader = make_loader(quick_dataset, protocol, False, seed)
        state_path = root / protocol["output"]["state"]
        start_epoch, best_score, best_epoch, history = 1, (-math.inf, -math.inf), 0, []
        if state_path.exists():
            state = base.read_json(state_path)
            checkpoint_path = Path(state["latest_checkpoint"]["path"])
            if base.sha256_file(checkpoint_path) != state["latest_checkpoint"]["sha256"]:
                raise RuntimeError("resume checkpoint hash mismatch")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"]); optimizer.load_state_dict(checkpoint["optimizer_state"])
            start_epoch = int(state["epoch"]) + 1
            best_score = tuple(float(value) for value in state["best_score"])
            best_epoch = int(state["best_epoch"]); history = list(state["history"])
        started = time.perf_counter()
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        for epoch in range(start_epoch, int(protocol["training"]["epochs"]) + 1):
            train_loader = make_loader(train_dataset, protocol, True, seed + epoch)
            model.train(); losses: list[float] = []
            for step, batch in enumerate(train_loader, start=1):
                numeric = {key: value.to(device, non_blocking=True) for key, value in batch.items() if torch.is_tensor(value)}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    output = model(numeric["mixture"], numeric["embedding"])
                    terms = normalized_loss_terms(model, output, numeric, protocol["training"]["loss_weights"])
                terms["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(protocol["training"]["gradient_clip_norm"]))
                optimizer.step(); losses.append(float(terms["total"].detach().item()))
                if step % 100 == 0:
                    print(f"epoch={epoch} step={step}/{len(train_loader)} loss={np.mean(losses[-50:]):.4f}", flush=True)
            quick_metrics = evaluate(model, quick_loader, device, protocol["training"]["loss_weights"], amp_enabled)
            score = selection_score(quick_metrics)
            row = {
                "epoch": epoch, "train_loss": float(np.mean(losses)),
                "quick_dev_loss": quick_metrics["composite_loss"],
                "quick_dev_overlap_si_sdri": quick_metrics["overlap_si_sdr_improvement_db_mean"],
                "quick_dev_attribution": quick_metrics["overlap_target_attribution_accuracy"],
                "quick_dev_negative_attenuation_db": quick_metrics["negative_attenuation_db_mean"],
                "selection_score": score[0],
            }
            history.append(row); print(json.dumps(row), flush=True)
            checkpoint = {"protocol_id": protocol["protocol_id"], "epoch": epoch, "model_config": protocol["model"], "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict()}
            epoch_path = root / f"epoch_{epoch:02d}.pt"; base.atomic_torch_save(epoch_path, checkpoint)
            if score > best_score:
                best_score, best_epoch = score, epoch; base.atomic_torch_save(root / "best.pt", checkpoint)
            base.atomic_write_json(state_path, {
                "status": "TRAINING_ACTIVE", "protocol_id": protocol["protocol_id"], "protocol_sha256": base.sha256_file(protocol_path),
                "epoch": epoch, "best_score": list(best_score), "best_epoch": best_epoch, "history": history,
                "latest_checkpoint": {"path": str(epoch_path), "sha256": base.sha256_file(epoch_path)}, "updated_at": base.utc_now(),
            })
        if best_epoch == 0:
            raise RuntimeError("no epoch satisfied the frozen quick-dev attenuation constraint")
        checkpoint = torch.load(root / "best.pt", map_location=device, weights_only=False); model.load_state_dict(checkpoint["model_state"])
        full_dev_dataset = WakeTrackDataset(dev_rows, source_paths, embeddings, protocol["data"])
        full_dev_metrics = evaluate(model, make_loader(full_dev_dataset, protocol, False, seed), device, protocol["training"]["loss_weights"], amp_enabled)
        gate = protocol["dev_gate"]
        checks = {
            "overlap_si_sdri": full_dev_metrics["overlap_si_sdr_improvement_db_mean"] >= float(gate["overlap_si_sdr_improvement_db_ge"]),
            "target_attribution": full_dev_metrics["overlap_target_attribution_accuracy"] >= float(gate["overlap_target_attribution_accuracy_ge"]),
            "negative_attenuation": full_dev_metrics["negative_attenuation_db_mean"] >= float(gate["negative_attenuation_db_ge"]),
            "presence_recall": full_dev_metrics["presence_recall_at_0_5"] >= float(gate["presence_recall_at_0_5_ge"]),
            "presence_fpr": full_dev_metrics["presence_fpr_at_0_5"] <= float(gate["presence_fpr_at_0_5_le"]),
        }
        passed = all(checks.values())
        if torch.cuda.is_available(): torch.cuda.synchronize()
        receipt = {
            "schema_version": 1, "artifact_type": "V32C_BSRNN_TSE_FULL_EXTERNAL_DEV_RECEIPT", "protocol_id": protocol["protocol_id"], "created_at": base.utc_now(),
            "status": "V32C_BSRNN_TSE_EXTERNAL_DEV_PASS" if passed else "V32C_BSRNN_TSE_EXTERNAL_DEV_NO_GO", "decision": "GO_TO_SINGLE_SEALED_EXTERNAL_EVALUATION" if passed else "NO_GO_STOP_BEFORE_EXTERNAL_EVALUATION",
            "best_epoch": best_epoch, "best_selection_score": list(best_score), "history": history, "full_dev_metrics": full_dev_metrics, "gate_checks": checks,
            "rows": {"train": len(train_rows), "quick_dev": len(quick_dev_rows), "full_dev": len(dev_rows), "evaluation": 0},
            "runtime_seconds": time.perf_counter() - started, "batch_size": int(protocol["training"]["batch_size"]), "num_workers": int(protocol["training"]["num_workers"]),
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()), "peak_vram_allocated_mb": torch.cuda.max_memory_allocated()/1048576 if torch.cuda.is_available() else None, "peak_vram_reserved_mb": torch.cuda.max_memory_reserved()/1048576 if torch.cuda.is_available() else None,
            "selected_checkpoint": {"path": str(root / "best.pt"), "sha256": base.sha256_file(root / "best.pt")}, "protocol_sha256": base.sha256_file(protocol_path), "runner_sha256": base.sha256_file(Path(__file__).resolve()),
            "dataset_a_audio_passes": 0, "dataset_a_label_joins": 0, "evaluation_audio_reads": 0, "firered_calls": 0, "git": base.git_provenance(),
        }
        base.atomic_write_json(receipt_path, receipt)
        base.atomic_write_json(state_path, {"status": "TRAINING_COMPLETE", "epoch": int(protocol["training"]["epochs"]), "best_epoch": best_epoch, "receipt_sha256": base.sha256_file(receipt_path), "updated_at": base.utc_now()})
        base.append_matrix(root / protocol["output"]["experiment_matrix"], {
            "created_at": receipt["created_at"], "protocol_id": protocol["protocol_id"], "git_commit": receipt["git"]["commit"], "seed": seed,
            "checkpoint_sha256": receipt["selected_checkpoint"]["sha256"], "best_epoch": best_epoch,
            "dev_overlap_si_sdri": full_dev_metrics["overlap_si_sdr_improvement_db_mean"], "dev_attribution": full_dev_metrics["overlap_target_attribution_accuracy"],
            "dev_negative_attenuation_db": full_dev_metrics["negative_attenuation_db_mean"], "runtime_seconds": receipt["runtime_seconds"], "peak_vram_allocated_mb": receipt["peak_vram_allocated_mb"], "decision": receipt["status"],
        })
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL); args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
