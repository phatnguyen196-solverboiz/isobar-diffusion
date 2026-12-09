import json
from pathlib import Path


def render(result):
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    payload = json.dumps(result, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return template.replace("__EMBEDDED_RESULTS__", payload.replace("<", "\\u003c"))
