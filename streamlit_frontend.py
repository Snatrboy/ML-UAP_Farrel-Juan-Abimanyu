"""Load the prebuilt SatelliteLens Streamlit frontend without runtime JS rewriting."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

def assets():
    template = (ROOT / "templates/index.html").read_text(encoding="utf-8")
    body = re.search(r"<body\b[^>]*>(.*?)</body\s*>", template, flags=re.I | re.S)
    if body is None:
        raise RuntimeError("Missing body in templates/index.html. Restore the SatelliteLens template.")
    css = (ROOT / "static/css/app.css").read_text(encoding="utf-8")
    component = ROOT / "static/js/streamlit_component.js"
    if not component.is_file():
        raise RuntimeError("Missing static/js/streamlit_component.js. Apply the complete frontend fix.")
    js = component.read_text(encoding="utf-8")
    # Validate the prebuilt module, not formatting in the old Flask JS source.
    if not all(marker in js for marker in ("function initSatellite", "bridge.onStatus", "setTriggerValue")):
        raise RuntimeError("The prebuilt Streamlit component is incomplete. Restore it from the patch.")
    return body.group(1), css, js
