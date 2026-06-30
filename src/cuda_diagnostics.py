from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose CUDA availability for the voice-recognize runtime environment."
    )
    parser.add_argument("--output", default=None, help="Optional JSON report path.")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Return success even when CUDA is unavailable. Useful for CPU-only smoke machines.",
    )
    parser.add_argument(
        "--matmul-smoke",
        action="store_true",
        help="Run a small CUDA tensor matmul after the availability probe.",
    )
    return parser.parse_args()


def import_available(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def nvidia_smi_summary() -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=10)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "raw": result.stdout.strip()}


def build_report(matmul_smoke: bool) -> tuple[dict[str, Any], bool]:
    report: dict[str, Any] = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "imports": {
            "funasr": import_available("funasr"),
            "modelscope": import_available("modelscope"),
            "torchaudio": import_available("torchaudio"),
        },
        "nvidia_smi": nvidia_smi_summary(),
    }

    try:
        import torch
    except Exception as exc:
        report["torch"] = {"available": False, "error": str(exc)}
        report["verdict"] = "torch_import_failed"
        return report, False

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    torch_report: dict[str, Any] = {
        "available": True,
        "version": getattr(torch, "__version__", None),
        "version_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "cuda_device_count": device_count,
        "cuda_devices": [],
    }
    if cuda_available:
        for index in range(device_count):
            torch_report["cuda_devices"].append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
            )

    if matmul_smoke and cuda_available:
        try:
            torch.cuda.reset_peak_memory_stats(0)
            x = torch.randn(1024, 1024, device="cuda")
            y = x @ x
            torch.cuda.synchronize()
            torch_report["matmul_smoke"] = {
                "ok": True,
                "shape": list(y.shape),
                "peak_allocated_mb": torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0),
            }
        except Exception as exc:
            torch_report["matmul_smoke"] = {"ok": False, "error": str(exc)}
            report["torch"] = torch_report
            report["verdict"] = "cuda_matmul_failed"
            return report, False
    elif matmul_smoke:
        torch_report["matmul_smoke"] = {"ok": False, "error": "cuda_unavailable"}

    report["torch"] = torch_report
    if not cuda_available:
        report["verdict"] = "cuda_unavailable_in_this_python"
        return report, False
    if matmul_smoke and not torch_report.get("matmul_smoke", {}).get("ok", False):
        report["verdict"] = "cuda_matmul_failed"
        return report, False

    report["verdict"] = "cuda_ready"
    return report, True


def main() -> None:
    args = parse_args()
    report, ok = build_report(matmul_smoke=args.matmul_smoke)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not ok and not args.allow_cpu:
        sys.exit(1)


if __name__ == "__main__":
    main()
