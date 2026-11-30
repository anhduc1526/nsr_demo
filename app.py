"""Streamlit host for the animated, bidirectional G-NSR studio."""
import json
import streamlit as st
import streamlit.components.v1 as components
from core import ROOT, load_schemas
from studio import discover_checkpoints, initial_config, run_studio

st.set_page_config(page_title="G-NSR · In motion", page_icon="✳", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
html,body,[data-testid="stAppViewContainer"],.stApp{background:#09090B!important;margin:0!important;padding:0!important}
header[data-testid="stHeader"],footer,[data-testid="stToolbar"],#MainMenu{display:none!important}
[data-testid="stMainBlockContainer"],.block-container{max-width:100%!important;width:100%!important;padding:0!important;margin:0!important}
[data-testid="stVerticalBlock"],[data-testid="stElementContainer"],[data-testid="stCustomComponentV1"]{width:100%!important;max-width:100%!important;gap:0!important}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{overflow:hidden!important}
[data-testid="stMainBlockContainer"]{min-height:0!important}
iframe[title*="gnsr_motion"]{display:block;border:0;width:100%!important;max-width:100%!important}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False, max_entries=1)
def checkpoint_loader(path, device, stamp):
    from engines import CheckpointEngine
    return CheckpointEngine(path, device)

cases = json.loads((ROOT / "data" / "cases.json").read_text(encoding="utf-8"))
log_insights = json.loads((ROOT / "data" / "error_log_insights.json").read_text(encoding="utf-8"))
schema_map = load_schemas()
if "studio_config" not in st.session_state:
    config = initial_config(cases[0], schema_map)
    st.session_state["studio_config"] = config
    st.session_state["studio_bundle"] = run_studio(config, checkpoint_loader)
    st.session_state["studio_ack"] = "initial"
    st.session_state["studio_error"] = None

motion = components.declare_component("gnsr_motion", path=str(ROOT / "frontend"))
event = motion(bundle=st.session_state["studio_bundle"], config=st.session_state["studio_config"],
               ack=st.session_state["studio_ack"], error=st.session_state["studio_error"], cases=cases,
               log_insights=log_insights,
               available_schemas=[vars(s) for s in schema_map.values()],
               detected_checkpoints=discover_checkpoints(), key="motion_studio", height=1100, default=None)
if isinstance(event, dict) and event.get("id") and event["id"] != st.session_state["studio_ack"]:
    st.session_state["studio_ack"] = event["id"]
    try:
        if event.get("action") != "run":
            raise ValueError("Thao tác không được hỗ trợ.")
        candidate = event.get("config")
        bundle = run_studio(candidate, checkpoint_loader)
        bundle["previous"] = st.session_state["studio_bundle"]["global"]
        st.session_state["studio_bundle"] = bundle
        st.session_state["studio_config"] = candidate
        st.session_state["studio_error"] = None
    except Exception as exc:
        st.session_state["studio_error"] = f"{type(exc).__name__}: {exc}"
    st.rerun()
