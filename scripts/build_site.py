#!/usr/bin/env python3
"""Build a small static web page (site/index.html) that shows the results.

Run after scripts/run_all.py:
    .\\.venv\\Scripts\\python.exe scripts\\build_site.py

It only READS reports/. Every number on the page comes from those files, so the page
can never disagree with the results. The output is one self-contained HTML file
(charts embedded, no internet needed): open it by double-clicking.
"""

from __future__ import annotations

import base64
import html
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import REPORTS_DIR, SITE_DIR  # noqa: E402

TEMPLATE = Path(__file__).with_name("site_template.html")


def read_csv(name: str) -> pd.DataFrame:
    path = REPORTS_DIR / name
    if not path.exists():
        sys.exit(f"Missing reports/{name}. Run scripts/run_all.py first.")
    return pd.read_csv(path, encoding="utf-8")


def png(name: str) -> str:
    data = base64.b64encode((REPORTS_DIR / name).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def markdown_to_html(md: str) -> str:
    """Tiny converter for the generated notes: headings, numbered and bullet lists, text."""
    out, list_tag = [], None
    for raw in md.splitlines():
        line = raw.strip()
        m_num = re.match(r"^\d+\.\s+(.*)", line)
        m_bul = re.match(r"^-\s+(.*)", line)
        tag = "ol" if m_num else "ul" if m_bul else None
        if list_tag and tag != list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None
        if line.startswith("# "):
            continue                                   # page has its own section title
        if line.startswith("## "):
            out.append(f"<h3>{html.escape(line[3:])}</h3>")
        elif tag:
            if list_tag is None:
                out.append(f"<{tag}>")
                list_tag = tag
            out.append(f"<li>{html.escape((m_num or m_bul).group(1))}</li>")
        elif line:
            out.append(f"<p>{html.escape(line)}</p>")
    if list_tag:
        out.append(f"</{list_tag}>")
    return "\n".join(out)


def records(df: pd.DataFrame) -> list[dict]:
    # NaN -> None so the JSON is valid
    return json.loads(df.to_json(orient="records"))


def main() -> int:
    results = read_csv("all_results.csv")
    payload = {
        "results": records(results),
        "approval": records(read_csv("approval_curve.csv")),
        "groups": records(read_csv("group_errors.csv")),
        "calibration": records(read_csv("calibration.csv")),
        "info": json.loads((REPORTS_DIR / "run_info.json").read_text(encoding="utf-8")),
    }

    page = TEMPLATE.read_text(encoding="utf-8")
    replacements = {
        "__DATA_JSON__": json.dumps(payload).replace("</", "<\\/"),
        "__ROC_PNG__": png("roc_core.png"),
        "__CAL_PNG__": png("calibration.png"),
        "__EXPL_PNG__": png("explanations.png"),
        "__NOTES_HTML__": markdown_to_html(
            (REPORTS_DIR / "explanation_notes.md").read_text(encoding="utf-8")),
    }
    for key, value in replacements.items():
        page = page.replace(key, value)

    SITE_DIR.mkdir(exist_ok=True)
    out = SITE_DIR / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"saved {out.relative_to(SITE_DIR.parent)} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
