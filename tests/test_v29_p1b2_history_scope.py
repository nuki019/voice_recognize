from pathlib import Path

from src import v29_p1b2_timestamp_adapter as p1b2


def test_p1b2_keeps_dataset_a_and_old_dev_out_of_explicit_history_inputs():
    values = [str(path).lower().replace("\\", "/") for _, path in p1b2.collect_historical_test_files()]
    assert not any("dataseta" in value for value in values)
    assert not any("v29_campaign/p1_external/dev" in value for value in values)
    assert not any("v28r_external_rule_family/recipes_dev" in value for value in values)


def test_p1b2_has_required_primary_test_lineages_when_workspace_is_present():
    values = {Path(path).name for _, path in p1b2.collect_historical_test_files()}
    assert "test.jsonl" in values
    assert "recipes_test.jsonl" in values
    assert "source_manifest_test.jsonl" in values
