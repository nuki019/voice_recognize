from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.v32d_all_models_a_shadow import FORBIDDEN, atomic_jsonl, load_audio, resolve_neutral_audio


class V32DAllModelsAShadowTests(unittest.TestCase):
    def test_raw_writer_rejects_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                atomic_jsonl(Path(directory) / "x.jsonl", [{"row_id": "x", "split": "pos"}])

    def test_audio_normalization_and_prepend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"x.wav"; sf.write(path,np.ones(1600,dtype=np.float32)*0.1,16000)
            audio,rms=load_audio(path,{"sample_rate_hz":16000,"subtract_mean":False,"active_rms":0.08,"prepend_seconds":0.5})
            self.assertEqual(audio.size,9600); self.assertTrue(np.allclose(audio[:8000],0.0)); self.assertGreater(rms,0.09)

    def test_forbidden_schema_is_complete(self) -> None:
        self.assertTrue({"split","reference_text","cer","pos","neg"} <= FORBIDDEN)

    def test_neutral_audio_path_is_manifest_relative(self) -> None:
        protocol={"a_neutral_inputs":{"paired_manifest":"work/v28_blind/paired_manifest.jsonl"}}
        path=resolve_neutral_audio(protocol,"command_audio/row_00000000.wav")
        self.assertTrue(str(path).endswith("work\\v28_blind\\command_audio\\row_00000000.wav"))


if __name__=="__main__": unittest.main()
