"""Scientific evidence remains portable, finite and immutable across consumers."""
from pathlib import Path
import base64
import json

import numpy as np
import pytest

from ai_buckingham.artifacts import RunRecorder, load_run, portable


def test_state_export_preserves_arrays_and_redacts_credentials(tmp_path):
    recorder = RunRecorder(tmp_path / "run", "custom", {"dataset": "missing.csv", "prompt": "example"})
    update = {"basis": np.array([[1.0, -1.0]]), "mi": np.float64(2.5), "api_key": "never-distribute-this"}
    recorder.record_event("NumericalInference", update)
    state = {"workflow_status": "success", "workflow_result": update,
             "final_report": "A recorded result", "array": np.array([1, 2, 3])}
    recorder.finalize(state)
    loaded = load_run(recorder.run_dir)
    assert loaded["state"]["array"] == [1, 2, 3]
    assert loaded["state"]["workflow_result"]["mi"] == 2.5
    assert loaded["events"][0]["update"]["basis"] == [[1.0, -1.0]]
    assert loaded["state"]["workflow_result"]["api_key"] == "[REDACTED]"
    assert "never-distribute-this" not in (recorder.run_dir / "state.json").read_text()
    assert loaded["state"]["final_report"] == "A recorded result"
    assert (recorder.run_dir / "result.html").is_file()
    assert not (recorder.run_dir / "report.html").exists()
    assert not (recorder.run_dir / "report.md").exists()
    with pytest.raises(FileExistsError):
        RunRecorder(recorder.run_dir, "custom", {})


def test_nonfinite_diagnostics_are_explicit_in_standard_json():
    exported = portable({"mi": np.nan, "ratio": np.inf, "loss": -np.inf})
    assert json.loads(json.dumps(exported, allow_nan=False))["ratio"] == {"nonfinite": "inf"}


def test_rich_cards_and_original_image_are_stored(tmp_path):
    recorder = RunRecorder(tmp_path / "run", "custom", {})
    original_html = '<section data-stage="physical-consistency">CONFLICT then RETRY</section>'
    image = b"captured-scientific-figure"
    recorder.save_rich_outputs([
        {"data": {"text/html": original_html}},
        {"data": {"image/png": base64.b64encode(image).decode()}},
    ])
    recorder.finalize({"workflow_status": "terminal_unresolved"}, status="blocked")
    bundles = json.loads((recorder.run_dir / "evidence/display_bundles.json").read_text(encoding="utf-8"))
    assert bundles == [{"text/html": original_html}]
    assert (recorder.run_dir / "plots/display_001.png").read_bytes() == image
    page = (recorder.run_dir / "result.html").read_text(encoding="utf-8")
    assert original_html in page and "Run status: blocked" in page
    assert base64.b64encode(image).decode() in page
    assert load_run(recorder.run_dir)["manifest"]["status"] == "blocked"


def test_saved_stage_cards_keep_the_last_failure_without_route_decorations(tmp_path):
    recorder = RunRecorder(tmp_path / "run", "custom", {})
    def card(body):
        return {"data": {"text/html": '<section class="daa-card"><h3 class="daa-card-title">'
                        'Problem formulation</h3>' + body + '</section>'}}
    recorder.save_rich_outputs([card("old snapshot")])
    recorder.save_rich_outputs([
        {"data": {"text/html": '<div class="daa-shell"><div class="daa-route">routing</div></div>'}},
        card('<span class="daa-status">Blocked</span><details><summary>Input ledger</summary>scientific failure</details>'),
    ])
    recorder.finalize({"workflow_status": "terminal_unresolved"}, status="blocked")
    bundles = json.loads((recorder.run_dir / "evidence/display_bundles.json").read_text(encoding="utf-8"))
    assert len(bundles) == 1
    page = (recorder.run_dir / "result.html").read_text(encoding="utf-8")
    assert "Blocked" in page and "scientific failure" in page
    assert "old snapshot" not in page and "routing" not in page
    assert "<details" not in bundles[0]["text/html"]
