from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Any


MODULES = [
    "torch",
    "torchaudio",
    "speechbrain",
    "asteroid",
    "demucs",
    "soundfile",
    "librosa",
    "funasr",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline V8 TSE dependency and feasibility preflight.")
    parser.add_argument("--output", default="outputs/v8_tse_preflight_summary.json")
    return parser.parse_args()


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def torch_status() -> dict[str, Any]:
    if not module_available("torch"):
        return {"available": False}
    import torch

    cuda_available = bool(torch.cuda.is_available())
    result: dict[str, Any] = {
        "available": True,
        "version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_device_count": int(torch.cuda.device_count()) if cuda_available else 0,
    }
    if cuda_available:
        devices: list[dict[str, Any]] = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_mb": int(props.total_memory / (1024 * 1024)),
                    "major": int(props.major),
                    "minor": int(props.minor),
                }
            )
        result["cuda_devices"] = devices
    return result


def candidate_backends(modules: dict[str, bool]) -> list[dict[str, Any]]:
    return [
        {
            "name": "speechbrain_sepformer",
            "dependency_ready": modules.get("speechbrain", False) and modules.get("torchaudio", False),
            "enrollment_conditioned": False,
            "status": "generic_separation_only",
            "notes": "SpeechBrain SepFormer separates sources but does not select the enrollment speaker by itself.",
        },
        {
            "name": "speakerbeam_or_voicefilter",
            "dependency_ready": modules.get("asteroid", False),
            "enrollment_conditioned": True,
            "status": "no_local_pretrained_backend",
            "notes": "Requires a dedicated target-speaker extraction model and fixed local weights before any submission use.",
        },
        {
            "name": "demucs_style_enhancement",
            "dependency_ready": modules.get("demucs", False),
            "enrollment_conditioned": False,
            "status": "not_target_speaker_extraction",
            "notes": "General enhancement/separation is not enough to resolve target-speaker identity.",
        },
        {
            "name": "existing_soft_segment_gate",
            "dependency_ready": True,
            "enrollment_conditioned": True,
            "status": "already_evaluated_weak_probe",
            "notes": "Existing soft-gate is a lightweight proxy and has already shown weak benefit; keep it out of default.",
        },
    ]


def main() -> None:
    args = parse_args()
    modules = {name: module_available(name) for name in MODULES}
    candidates = candidate_backends(modules)
    ready_enrollment_backends = [
        item for item in candidates if item["dependency_ready"] and item["enrollment_conditioned"] and item["status"] == "ready"
    ]
    summary = {
        "schema_version": 1,
        "profile": "v8_tse_preflight",
        "status": "offline_research_not_default",
        "default_recommended": False,
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "platform": platform.platform(),
        },
        "modules": modules,
        "torch": torch_status(),
        "candidate_backends": candidates,
        "can_run_enrollment_conditioned_tse_now": bool(ready_enrollment_backends),
        "hard_stop_reasons": [
            "No local ready enrollment-conditioned TSE backend with fixed weights was detected.",
            "SpeechBrain SepFormer-style generic separation has output-speaker permutation ambiguity and is not target-speaker extraction by itself.",
            "Prior soft-gate probes in this repository showed weak benefit and should not be promoted to default.",
        ],
        "safe_next_steps": [
            "Keep run_final.ps1 default at v5_post_block.",
            "If V8 continues, first install and pin a real enrollment-conditioned TSE backend in a separate research environment.",
            "Run only gray-zone triggers with trigger rate <=10% before any full evaluation.",
            "Compare against V5 on Full A and locked stress with runtime and memory reports.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote: {output}")
    print(json.dumps({"modules": modules, "can_run_enrollment_conditioned_tse_now": summary["can_run_enrollment_conditioned_tse_now"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
