import json
from pathlib import Path


def test_aishell1_source_gate_protocol_is_fixed_to_official_apache_source():
    protocol = json.loads(Path("configs/v29_p1b3_aishell1_source_gate_protocol.json").read_text(encoding="utf-8"))
    assert protocol["source"]["official_page"] == "https://www.openslr.org/33/"
    assert protocol["source"]["license"] == "Apache License v.2.0"
    assert protocol["source"]["expected_content_length_bytes"] == 15582913665
    assert protocol["license_gate"]["minimum_unique_speakers"] >= 120
