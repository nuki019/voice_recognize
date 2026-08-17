"""Run the frozen V5 entry point with an explicit package-local CAM++ model."""

from __future__ import annotations

import os


def main() -> None:
    from . import infer
    from .speaker import FunASRSpeakerVerifier

    campp_model = os.environ.get("XH_CAMPP_MODEL_PATH", "").strip()
    if not campp_model:
        raise RuntimeError("XH_CAMPP_MODEL_PATH is required")

    original_builder = infer.build_speaker_verifier

    def build_local_speaker(name: str, device: str = "cuda"):
        if name.lower() in {"funasr_campp", "cam++", "campp"}:
            return FunASRSpeakerVerifier(model=campp_model, device=device)
        return original_builder(name, device=device)

    infer.build_speaker_verifier = build_local_speaker
    infer.main()


if __name__ == "__main__":
    main()
