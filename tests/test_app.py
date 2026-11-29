"""Host and bridge tests; direct SVG/JS interactions are checked in the browser."""
import json
from pathlib import Path
from copy import deepcopy
import pytest
from core import ROOT, load_schemas
from studio import initial_config, run_studio

@pytest.fixture
def config():
    case=json.loads((ROOT/"data"/"cases.json").read_text(encoding="utf-8"))[0]
    return initial_config(case,load_schemas())

def test_host_initializes_animated_component():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not app.exception
    assert app.session_state["studio_bundle"]["global"]["backend"] == "teaching"
    assert app.session_state["studio_ack"] == "initial"
    assert not app.session_state["studio_error"]

def test_evidence_toggle_updates_both_traces(config):
    before=run_studio(config)
    config["cards"][0]["active"]=False
    after=run_studio(config)
    assert len(before["global"]["propositions"]) == 12
    assert len(after["global"]["propositions"]) == 8
    assert after["global"]["evidence"] == after["baseline"]["evidence"]
    assert [e["id"] for e in after["global"]["evidence"]] == ["E2","E3"]

def test_checkpoint_failure_never_falls_back(config):
    config["backend"]="checkpoint"
    config["checkpoint"]=""
    with pytest.raises(ValueError,match="best.pt"):
        run_studio(config)

def test_no_active_evidence_rejected(config):
    for card in config["cards"]:card["active"]=False
    with pytest.raises(ValueError):run_studio(config)

def test_duplicate_ids_and_bad_inputs_rejected(config):
    config["cards"][1]["id"]=config["cards"][0]["id"]
    with pytest.raises(ValueError,match="trùng"):run_studio(config)
    config["cards"][1]["id"]="E2"
    config["cards"][0]["marked"]="missing markers"
    with pytest.raises(ValueError,match="\\[H\\]"):run_studio(config)
