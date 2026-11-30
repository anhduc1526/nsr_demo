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
    return initial_config(case,load_schemas(),default_backend="teaching")

def test_host_initializes_animated_component(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("GNSR_DEFAULT_BACKEND","teaching")
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not app.exception
    assert app.session_state["studio_bundle"]["global"]["backend"] == "teaching"
    assert app.session_state["studio_ack"] == "initial"
    assert not app.session_state["studio_error"]

def test_host_autodetects_real_checkpoint(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    seed_path=ROOT.parent/"nsr_server"/"seed_0.pt"
    if not seed_path.is_file():
        pytest.skip("seed_0.pt not present")
    monkeypatch.delenv("GNSR_DEFAULT_BACKEND",raising=False)
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    assert not app.exception
    bundle=app.session_state["studio_bundle"]
    assert bundle["global"]["backend"] == "checkpoint"
    assert bundle["global"]["metadata"]["zero_shot_verified"] is True
    assert Path(bundle["global"]["metadata"]["checkpoint"]).resolve() == seed_path.resolve()

def test_evidence_toggle_updates_both_traces(config):
    n_rels=len(config["schemas"])
    before=run_studio(config)
    config["cards"][0]["active"]=False
    after=run_studio(config)
    assert len(before["global"]["propositions"]) == 2 * len(config["cards"]) * n_rels
    assert len(after["global"]["propositions"]) == 2 * (len(config["cards"]) - 1) * n_rels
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
