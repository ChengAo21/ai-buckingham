"""Published run downloads use the same report as the case notebook."""
import io
import json
from pathlib import Path
import zipfile

import pytest

from ai_buckingham.reports import render_report
from ai_buckingham.web.data import archive_bytes


ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "results/index.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["case_id"])
def test_published_run_and_download_have_one_current_report(case):
    selected = next(run for run in case["runs"] if run["run_id"] == case["selected_run"])
    folder = ROOT / selected["directory"]
    report = folder / "result.html"
    assert ROOT / selected["report"] == report
    expected = render_report(folder)
    assert report.read_text(encoding="utf-8") == expected
    notebook = json.loads((ROOT / case["notebook"]).read_text(encoding="utf-8"))
    displayed = [output["data"]["text/html"]
                 for cell in notebook["cells"] for output in cell.get("outputs", [])
                 if "text/html" in output.get("data", {})]
    assert expected in ["".join(value) if isinstance(value, list) else value for value in displayed]
    with zipfile.ZipFile(io.BytesIO(archive_bytes(folder))) as archive:
        names = set(archive.namelist())
        assert {"state.json", "manifest.json", "resolved_config.json", "evidence/display_bundles.json", "result.html"} <= names
        assert names.isdisjoint({"notebook.ipynb", "report.html", "report.md"})
        assert archive.read("result.html").decode("utf-8") == expected


def test_run_archive_rebuilds_report_and_omits_legacy_exports(tmp_path):
    (tmp_path / "manifest.json").write_text('{"case_id":"custom","status":"completed"}', encoding="utf-8")
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    for name in ("notebook.ipynb", "report.html", "report.md", "result.html"):
        (tmp_path / name).write_text("old export", encoding="utf-8")
    with zipfile.ZipFile(io.BytesIO(archive_bytes(tmp_path))) as archive:
        names = set(archive.namelist())
        assert names.isdisjoint({"notebook.ipynb", "report.html", "report.md"})
        assert archive.read("result.html").decode("utf-8") == render_report(tmp_path)
    assert (tmp_path / "result.html").read_text(encoding="utf-8") == "old export"
