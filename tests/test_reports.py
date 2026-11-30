"""Reader reports preserve selected runs and recorded terminal stage cards."""
import base64
import hashlib
import json
from pathlib import Path
import re

import pytest

from ai_buckingham.reports import (
    _CardParser, _sections_from_bundles, export_report, render_report, render_report_body,
    report_figures, report_sections, report_sections_from_state,
)


ROOT = Path(__file__).resolve().parents[1]


def _card(title, status, body):
    return {"text/html": '<section class="daa-card"><h3 class="daa-card-title">'
            + title + '</h3><span class="daa-status">' + status + "</span>" + body + "</section>"}


def _run(tmp_path, cards):
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/display_bundles.json").write_text(json.dumps(cards), encoding="utf-8")
    (tmp_path / "manifest.json").write_text('{"case_id":"custom", "status":"failed"}', encoding="utf-8")
    return tmp_path


def test_last_stage_snapshot_retains_a_failure_and_flattens_scientific_details(tmp_path):
    run = _run(tmp_path, [
        _card("Problem formulation", "Running", "old snapshot"),
        _card("Problem formulation", "Blocked", '<details><summary>Input ledger</summary>kept</details>'),
        _card("Auxiliary presentation", "completed", "unselected output"),
    ])
    sections = report_sections(run)
    assert len(sections) == 1
    body = sections[0]["html"]
    assert "Blocked" in body and "kept" in body
    assert "old snapshot" not in body and "unselected output" not in body
    assert "<details" not in body


def test_render_report_reads_only_selected_run_and_preserves_source_files(tmp_path):
    run = _run(tmp_path, [_card("Selected dimensionless relations", "success", "custom formula")])
    (run / "plots").mkdir()
    image_bytes = b"selected-run-image"
    (run / "plots/selected.png").write_bytes(image_bytes)
    before = {path.relative_to(run): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in run.rglob("*") if path.is_file()}
    page = render_report(run)
    assert "custom formula" in page
    assert base64.b64encode(image_bytes).decode() in page
    assert "Magnetohydrodynamic" not in page
    after = {path.relative_to(run): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in run.rglob("*") if path.is_file()}
    assert after == before


def test_all_cards_in_a_bundle_are_available_and_outer_folds_do_not_nest(tmp_path):
    one = _card("Problem formulation", "Complete", "problem")
    two = _card("Analysis protocol", "Complete", '<details><summary>Method</summary>settings</details>')
    run = _run(tmp_path, [{"text/html": one["text/html"] + two["text/html"]}])
    sections = report_sections(run)
    assert [section["id"] for section in sections] == ["formulation", "planning"]
    page = render_report(run)
    assert page.count('<details class="daa-report-stage"') == 2
    assert page.count("</details>") == 2
    assert "settings" in page


def test_partial_run_retains_figures_from_legacy_directory(tmp_path):
    run = _run(tmp_path, [])
    (run / "figures").mkdir()
    image_bytes = b"partial-legacy-image"
    (run / "figures/partial.png").write_bytes(image_bytes)
    page = render_report(run)
    assert base64.b64encode(image_bytes).decode() in page


def test_inline_captures_are_retained_but_not_repeated_beside_saved_plots(tmp_path):
    run = _run(tmp_path, [])
    folder = run / "plots"
    folder.mkdir()
    original = folder / "custom_global_evidence.png"
    capture = folder / "display_007.png"
    original.write_bytes(b"saved-plot")
    capture.write_bytes(b"inline-copy")
    assert report_figures(run) == [original]
    page = render_report(run)
    assert base64.b64encode(original.read_bytes()).decode() in page
    assert base64.b64encode(capture.read_bytes()).decode() not in page
    assert capture.read_bytes() == b"inline-copy"


def test_inline_only_run_still_shows_its_captured_plot(tmp_path):
    run = _run(tmp_path, [])
    (run / "plots").mkdir()
    capture = run / "plots/display_003.png"
    capture.write_bytes(b"only-inline-plot")
    assert report_figures(run) == [capture]
    assert base64.b64encode(capture.read_bytes()).decode() in render_report(run)


def test_report_export_is_repeatable_for_partial_runs(tmp_path):
    run = _run(tmp_path, [])
    destination = run / "result.html"
    export_report(run, destination)
    first = destination.read_bytes()
    export_report(run, destination)
    assert destination.read_bytes() == first
    assert "unavailable" in destination.read_text(encoding="utf-8")
    assert not (run / "report.html").exists()
    assert not (run / "report.md").exists()
    assert not list(run.glob("*.tmp"))


def test_terminal_failure_is_visible_above_previously_completed_cards(tmp_path):
    run = _run(tmp_path, [_card("Selected dimensionless relations", "success", "completed earlier")])
    page = render_report(run)
    assert "Run status: failed" in page
    assert page.index("Run status: failed") < page.index("completed earlier")
    (run / "manifest.json").write_text('{"case_id":"custom", "status":"completed"}', encoding="utf-8")
    assert "Run status:" not in render_report(run)


def test_interpretation_uses_result_formulas_retrieval_records_and_recorded_cost(tmp_path):
    cards = [_card("Selected dimensionless relations", "success", "result card")]
    run = _run(tmp_path, cards)
    state = {
        "workflow_result": {"local_workflows": [
            {"scope_id": "regime_1", "final_solution": {"input_formulas": ["a/b", "c/d"]}},
            {"scope_id": "regime_2", "final_solution": {"input_formulas": ["e/f"]}},
        ]},
        "final_interpretation": {"scopes": [
            {"scope_id": "regime_2", "groups": [
                {"group_index": 1, "explanation": "Other regime", "record_ids": []},
            ]},
            {"scope_id": "regime_1", "groups": [
                {"group_index": 2, "explanation": "Second group", "record_ids": ["r2"]},
                {"group_index": 1, "explanation": "First group <detail>", "record_ids": ["r1"]},
            ], "joint_explanation": "Joint meaning", "record_ids": ["r1"]},
        ]},
        "interpretation_knowledge_retrieval": {"matches": [
            {"entry_id": "r1", "canonical_name": "First reference", "source": "A study",
             "source_identifier": "doi:10.1000/123", "defining_expression": "g=a/b",
             "physical_interpretation": "A ratio"},
            {"entry_id": "r2", "canonical_name": "Second reference",
             "source_identifier": "javascript:alert(1)"},
        ]},
        "run_provenance": {"wall_seconds": 10.75, "http_attempts": [
            {"kind": "llm", "input_tokens": 200, "output_tokens": 50, "duration_seconds": 1.25},
            {"kind": "llm", "input_tokens": None, "output_tokens": None, "duration_seconds": .5},
            {"kind": "embedding", "total_tokens": 250, "duration_seconds": .25},
        ]},
        "final_report": "Obsolete raw model output",
    }
    (run / "state.json").write_text(json.dumps(state), encoding="utf-8")
    sections = report_sections(run)
    assert sections == report_sections_from_state(state, cards)
    assert [section["id"] for section in sections] == ["results", "interpretation", "cost"]
    assert [section["title"] for section in sections[1:]] == [
        "Physical interpretation", "Execution time and API usage",
    ]
    body = render_report_body(run)
    assert body in render_report(run)
    assert body.index("Regime 1") < body.index("Regime 2")
    assert body.index("First group &lt;detail&gt;") < body.index("Second group")
    assert "Π<sub>2</sub> = c/d" in body and "Joint meaning" in body
    assert 'href="#interpretation-reference-1"' in body and 'id="interpretation-reference-1"' in body
    assert 'href="https://doi.org/10.1000/123"' in body
    assert 'href="javascript:' not in body
    assert "Obsolete raw model output" not in body
    folds = list(_elements_with_tag(_CardParser(body).root, "details"))
    assert [dict(fold.attrs).get("id") for fold in folds] == ["interpretation", "cost"]
    assert {dict(fold.attrs)["id"] for fold in folds if "open" in dict(fold.attrs)} == {"interpretation"}
    assert all(len(list(_elements_with_tag(fold, "details"))) == 1 for fold in folds)
    assert "First reference" in folds[0].text() and "Second reference" in folds[0].text()
    assert "Retrieved dimensionless relations" in folds[0].text()
    assert body.count("Physical interpretation") == body.count("Execution time and API usage") == 1
    ids = [dict(element.attrs)["id"] for element in _elements_with_tag(_CardParser(body).root, "div")
           if "id" in dict(element.attrs)]
    ids.extend(dict(element.attrs)["id"] for tag in ("details", "section", "article", "h4")
               for element in _elements_with_tag(_CardParser(body).root, tag) if "id" in dict(element.attrs))
    assert len(ids) == len(set(ids))
    values = {metric.find("daa-metric-key").text(): metric.find("daa-metric-value").text()
              for metric in _CardParser(sections[-1]["html"]).root.find_all("daa-metric")}
    assert values == {"Total wall time": "10.750 s", "Cumulative API request time": "2.000 s",
                      "API requests": "3 (2 LLM, 1 embedding)", "LLM input tokens": "200 + unreported",
                      "LLM output tokens": "50 + unreported", "Embedding tokens": "250"}


def test_missing_usage_is_not_reported_as_zero():
    sections = report_sections_from_state({"run_provenance": {"http_attempts": [{"kind": "llm"}]}}, [])
    values = {metric.find("daa-metric-key").text(): metric.find("daa-metric-value").text()
              for metric in _CardParser(sections[0]["html"]).root.find_all("daa-metric")}
    assert values["LLM input tokens"] == "Not reported"
    assert values["Cumulative API request time"] == "Not reported"
    assert values["Total wall time"] == "Not recorded"


def _elements_with_tag(element, tag):
    if element.tag == tag:
        yield element
    for child in element.children:
        if hasattr(child, "tag"):
            yield from _elements_with_tag(child, tag)


def _cost_table_rows(body):
    parsed = _CardParser(body).root
    return [[cell.text() for cell in row.children if getattr(cell, "tag", None) == "td"]
            for row in _elements_with_tag(parsed, "tr")
            if any(getattr(cell, "tag", None) == "td" for cell in row.children)]


def test_cost_stage_time_combines_visits_basis_and_replanning():
    timings = [("Analyzer", 1.1), ("Analyzer", .4), ("Hallu_Checker", 2),
               ("Basis_Decider", .125), ("Basis_Executor", .375),
               ("Workflow_Planner", .2), ("Workflow_Replanner", .3),
               ("Workflow_Executor", 4), ("Workflow_Report", 1), ("Visualizer", .25)]
    provenance = {"wall_seconds": 123.456, "http_attempts": [], "node_timings": [
        {"node": node, "visit": index, "duration_seconds": seconds}
        for index, (node, seconds) in enumerate(timings)
    ]}
    body = report_sections_from_state({"run_provenance": provenance}, [])[0]["html"]
    chart = next(element for element in _elements_with_tag(_CardParser(body).root, "figure")
                 if dict(element.attrs).get("aria-label") == "Stage elapsed time")
    expected = {"Problem formulation": 1.5, "Dimensional checking": 2,
                "Buckingham–Π basis": .5, "Analysis protocol": .5,
                "Numerical analysis": 4, "Result interpretation": 1, "Visualization": .25}
    for label, seconds in expected.items():
        match = re.search(re.escape(label) + r"\s*([\d.,]+)\s*s", chart.text())
        assert match is not None, label
        assert float(match[1].replace(",", "")) == seconds
        assert chart.text().count(label) == 1
    assert "Basis_Decider" not in chart.text() and "Workflow_Replanner" not in chart.text()


def test_cost_api_usage_groups_stage_and_model_without_mixing_embeddings():
    attempts = [
        {"node": "Analyzer", "kind": "llm", "requested_model": "small-model",
         "input_tokens": 100, "output_tokens": 20, "duration_seconds": 1.25},
        {"node": "Analyzer", "kind": "llm", "requested_model": "small-model",
         "input_tokens": 30, "output_tokens": 10, "duration_seconds": .75},
        {"node": "Output_Binding_Checker", "kind": "llm", "requested_model": "small-model",
         "input_tokens": 10, "output_tokens": 5, "duration_seconds": .5},
        {"node": "Hallu_Checker", "kind": "embedding", "requested_model": "embedding-model",
         "total_tokens": 100, "duration_seconds": .1},
        {"node": "Hallu_Checker", "kind": "embedding", "requested_model": "embedding-model",
         "input_tokens": 50, "total_tokens": 500, "duration_seconds": .2},
        {"node": "Workflow_Report", "kind": "llm", "requested_model": "other-model",
         "input_tokens": 10, "output_tokens": 0, "duration_seconds": .25},
        {"node": "Workflow_Report", "kind": "llm", "requested_model": "other-model"},
    ]
    body = report_sections_from_state({"run_provenance": {"http_attempts": attempts}}, [])[0]["html"]
    rows = _cost_table_rows(body)
    assert len(rows) == 3 and all(len(row) == 6 for row in rows)
    small = next(row for row in rows if row[1].startswith("small-model"))
    assert small[0] == "Problem formulation"
    assert small[2:] == ["3", "140", "35", "2.500"]
    embedding = next(row for row in rows if "embedding-model" in row[1])
    assert embedding[0].startswith("Dimensional checking")
    assert embedding[2:] == ["2", "150", "—", "0.300"]
    other = next(row for row in rows if row[1].startswith("other-model"))
    assert other[0] == "Result interpretation"
    assert other[2:] == ["2", "10 + unreported", "0 + unreported", "0.250 + unreported"]


def test_cost_details_keep_missing_values_distinct_from_zero_and_escape_metadata():
    node = "custom_<b>stage</b>"
    model = '<img src=x onerror="alert(1)">'
    provenance = {"node_timings": [
        {"node": node, "duration_seconds": None},
        {"node": node, "duration_seconds": 0},
    ], "http_attempts": [
        {"node": node, "kind": "llm", "requested_model": model,
         "input_tokens": True, "output_tokens": 0, "duration_seconds": float("nan")},
        {"node": "Workflow_Report", "kind": "llm", "requested_model": "zero-model",
         "input_tokens": 0, "output_tokens": 0, "duration_seconds": 0},
    ]}
    body = report_sections_from_state({"run_provenance": provenance}, [])[0]["html"]
    assert "&lt;b&gt;stage&lt;/b&gt;" in body and "<b>stage</b>" not in body
    assert "&lt;img" in body and "<img" not in body
    assert "0.000 s + unreported" in _CardParser(body).root.text()
    rows = _cost_table_rows(body)
    custom = next(row for row in rows if row[1].startswith(model))
    assert custom[0] == "custom <b>stage</b>"
    assert custom[2:] == ["1", "Not reported", "0", "Not reported"]
    zero = next(row for row in rows if row[1].startswith("zero-model"))
    assert zero[2:] == ["1", "0", "0", "0.000"]


@pytest.mark.parametrize("case", json.loads((ROOT / "docs/paper_cases.json").read_text(encoding="utf-8"))["cases"],
                         ids=lambda case: case["id"])
def test_published_reader_report_preserves_final_card_values_for_all_cases(case):
    index = json.loads((ROOT / "results/index.json").read_text(encoding="utf-8"))
    entry = next(item for item in index["cases"] if item["case_id"] == case["id"])
    selected = next(run for run in entry["runs"] if run["run_id"] == entry["selected_run"])
    run_dir = ROOT / selected["directory"]
    sections = report_sections(run_dir)
    assert [section["id"] for section in sections] == [
        "results", "interpretation", "formulation",
        "dimensions", "planning", "regimes", "learning", "cost",
    ]
    bundles = json.loads((run_dir / "evidence/display_bundles.json").read_text(encoding="utf-8"))
    recorded = [section for section in sections if section["id"] not in {"interpretation", "cost"}]
    assert bundles == [{"text/html": section["html"]} for section in recorded]
    assert _sections_from_bundles(bundles) == recorded
    saved_html = (run_dir / "result.html").read_text(encoding="utf-8")
    assert saved_html == render_report(run_dir)
    notebook = json.loads((ROOT / "notebooks/cases" / (case["id"] + ".ipynb")).read_text(encoding="utf-8"))
    notebook_html = [''.join(output.get("data", {}).get("text/html", []))
                     for cell in notebook["cells"] for output in cell.get("outputs", [])]
    assert saved_html in notebook_html
    content = "".join(section["html"] for section in sections)
    assert "Run provenance and recorded costs" not in content
    assert "<details" not in content
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    for local in state["workflow_result"]["local_workflows"]:
        for formula in local["final_solution"]["input_formulas"]:
            assert formula.replace("&", "&amp;").replace('"', "&quot;") in sections[0]["html"]

    parsed = _CardParser(content).root
    planning = next(card for card in parsed.find_all("daa-card")
                    if card.find("daa-card-title") is not None
                    and card.find("daa-card-title").text() == "Analysis protocol")
    plan_metrics = planning.find("daa-metrics").find_all("daa-metric")
    assert [metric.find("daa-metric-key").text() for metric in plan_metrics] == [
        "Protocol", "Similarity", "Output optimization", "Similarity decision · relative MI threshold",
        "Input constraints", "Output constraints", "Manual overrides",
    ]
    screens = [card for card in parsed.find_all("daa-card")
               if card.find("daa-card-title") is not None
               and card.find("daa-card-title").text().startswith("Similarity-class screening")]
    assert len(screens) == sum(local.get("similarity_screening", {}).get("status") == "success"
                               for local in state["workflow_result"]["local_workflows"])
    for card in screens:
        assert len(card.find("daa-metrics").find_all("daa-metric")) == 10
    for unwanted in (
        "Physical exponents are display-normalized", "Restart stability",
        "A candidate representation was optimized", "Termination:",
        "Authoritative manual", "pending numerical screen", "Replanning budget",
        "Type I was selected because", "Type II was selected because",
        "MI-only decision", "Screening is diagnostic only", "Auto screening ignores",
        "Count selection, parsimony checks", "scale-equivalent representations",
        "Final relations are copied directly",
        "Program-compiled dimensional matrix", "Counts are computed from this matrix", "structured_analyzer",
        "Checker decisions are model judgments",
    ):
        assert unwanted not in content
    assert "Dimensional matrix" in content


def test_report_flattens_visible_details_and_removes_executable_markup(tmp_path):
    body = ('<details><summary>Result details</summary>'
            '<p onclick="alert(1)">Additional result 2.718</p>'
            '<script>unwanted_script()</script><iframe src="https://example.com"></iframe></details>')
    run = _run(tmp_path, [_card("global · candidate k=1", "Complete", body)])
    content = report_sections(run)[0]["html"]
    assert "Result details" in content and "Additional result 2.718" in content
    assert "<details" not in content
    assert "onclick" not in content and "unwanted_script" not in content and "<iframe" not in content


@pytest.mark.parametrize(("stage_label", "title"), [
    ("Stage 03", "Buckingham–Π basis"),
    ("Stage 04", "Analysis protocol"),
    ("Stage 05B", "Local model selection"),
    ("Stage 07", "Evidence figures"),
])
def test_workflow_stage_directly_renders_explicit_final_identity(monkeypatch, stage_label, title):
    from ai_buckingham import presentation

    captured = []
    monkeypatch.setattr(presentation, "_inject_agent_editorial_styles", lambda: None)
    monkeypatch.setattr(presentation, "_workflow_ui_enabled", lambda _: True)
    monkeypatch.setattr(presentation, "display", lambda output: captured.append(output.data))
    presentation.display_workflow_stage(
        title, stage_label=stage_label, status="completed", rows=[("Result", 2.718)],
    )
    card = _CardParser(captured.pop()).root
    assert card.find("daa-card-title").text() == title
    assert card.find("daa-card-label").text() == stage_label
    assert card.find("daa-metric-value").text() == "2.718"


@pytest.mark.parametrize(("stage_label", "title"), [
    ("Stage 01", "Problem formulation"),
    ("Stage 02", "Physical consistency"),
])
def test_frontend_stage_uses_explicit_identity_and_preserves_failure(monkeypatch, stage_label, title):
    from ai_buckingham import presentation

    frames, captured = {}, []
    monkeypatch.setattr(presentation, "_workflow_ui_enabled", lambda _: True)
    monkeypatch.setattr(presentation, "_frontend_frames", lambda: frames)
    monkeypatch.setattr(presentation, "_frontend_update", lambda stage: captured.append(
        presentation._frontend_render(stage, presentation._frontend_context(stage))))
    presentation.display_frontend_stage(
        title, stage_label=stage_label, status="failed", summary="A required quantity is unresolved.",
    )
    card = _CardParser(captured.pop()).root
    assert card.find("daa-card-title").text() == title
    assert card.find("daa-card-label").text() == stage_label
    assert "A required quantity is unresolved." in card.text()
    assert frames[stage_label.removeprefix("Stage ")]["status"] == "failed"


def test_problem_template_directly_generates_final_labels_without_debug_payloads():
    from ai_buckingham import presentation

    context = {
        "status": "completed", "round": 1,
        "raw_analyzer": {"diagnostic": "hidden-analysis-payload"},
        "compiled": {
            "ledger_sha256": "hidden-ledger-fingerprint",
            "ledger": {
                "input_variable_names": ["rho"], "output_variable_name": "u/U",
                "output_variable_reasoning": "A normalized velocity.",
                "variables": [{"csv_name": "rho", "quantity_name": "Density",
                               "physical_definition": "Mass per unit volume.",
                               "si_exponents": {"M": 1, "L": -3, "T": 0, "I": 0,
                                                "Theta": 0, "N": 0, "J": 0}}],
            },
            "contract": {"n": 1, "r": 1, "k": 0, "status": "complete",
                         "D_exact": [[1], [-3]], "row_order": ["M", "L"], "var_names": ["rho"]},
        },
    }
    before = json.loads(json.dumps(context))
    raw = presentation._frontend_render("01", context)
    assert context == before
    assert "Physical quantities and dimensions" in raw and "Input variable" in raw
    assert "SI dimensions" in raw and "Dimensional matrix" in raw
    assert "Mass per unit volume." in raw and "rho" in raw and "-3" in raw
    assert "hidden-analysis-payload" not in raw and "hidden-ledger-fingerprint" not in raw
    assert "<pre>" not in raw
    sections = _sections_from_bundles([{"text/html": raw}])
    assert len(sections) == 1 and sections[0]["id"] == "formulation"
    assert "Mass per unit volume." in sections[0]["html"]


def test_checking_template_retains_physical_reasoning_and_failure_without_debug_payloads():
    from ai_buckingham import presentation

    dimensions = {"M": 1, "L": -3, "T": 0, "I": 0, "Theta": 0, "N": 0, "J": 0}
    checker = {"variables": [{"csv_name": "rho", "decision": "PASSED",
                             "reason": "Density has mass per volume dimensions.",
                             "before_si_exponents": dimensions, "suggested_si_exponents": dimensions,
                             "support_mode": "KB_RECORD", "evidence_entry_ids": ["density-reference"]}]}
    context = {
        "status": "failed", "round": 2, "failure": "A required quantity remains unresolved.",
        "raw_checker": {"diagnostic": "hidden-checker-payload"},
        "audit": {"gate_status": "BLOCKED", "retry_budget_exhausted": True,
                  "checker_audit": checker, "ledger_sha256": "hidden-audit-fingerprint",
                  "feedback": "hidden-feedback-payload"},
        "retrieval": {"status": "success", "embedding_status": "success",
                      "retrieval_modes": ["hybrid"], "n_retrieved_records": 1,
                      "queries_by_variable": {"rho": "hidden-query-payload"},
                      "query_sha256_by_variable": {"rho": "hidden-query-fingerprint"},
                      "matches_by_variable": {"rho": [{"entry_id": "density-reference",
                                                      "definition": "hidden-reference-payload"}]},
                      "evidence_markdown": "hidden-evidence-payload"},
    }
    before = json.loads(json.dumps(context))
    raw = presentation._frontend_render("02", context)
    assert context == before
    for expected in ("Dimensional-checking decision", "PASSED", "density-reference",
                     "Density has mass per volume dimensions.", "Retrieval-grounded evidence",
                     "Retrieved records", "hybrid", "A required quantity remains unresolved."):
        assert expected in raw
    for hidden in ("hidden-checker-payload", "hidden-audit-fingerprint", "hidden-feedback-payload",
                   "hidden-query-payload", "hidden-query-fingerprint", "hidden-reference-payload",
                   "hidden-evidence-payload"):
        assert hidden not in raw
    assert "<pre>" not in raw
    sections = _sections_from_bundles([{"text/html": raw}])
    assert len(sections) == 1 and sections[0]["id"] == "dimensions"
    assert "Density has mass per volume dimensions." in sections[0]["html"]
    assert "A required quantity remains unresolved." in sections[0]["html"]


def test_generated_workflow_cards_preserve_settings_before_and_after_report_reading(monkeypatch):
    from ai_buckingham import presentation

    captured = []
    monkeypatch.setattr(presentation, "_inject_agent_editorial_styles", lambda: None)
    monkeypatch.setattr(presentation, "_workflow_ui_enabled", lambda _: True)
    monkeypatch.setattr(presentation, "display_workflow_path", lambda *args, **kwargs: None)
    monkeypatch.setattr(presentation, "display", lambda output: captured.append(output.data))
    presentation.display_compiled_plan(
        {"rationale": "old rationale"},
        {"template": "auto_mechanism_adaptive", "local_workflow": {"similarity_type": "auto",
         "similarity_screening_max_relative_mi_change": .15, "fixed_in_power": {"x": 2},
         "fixed_out_power": {"y": -1}}, "max_replans": 2},
        {"manual_overrides": {"one": 1, "two": 2}},
    )
    planning_html = captured.pop()
    planning = _CardParser(planning_html).root
    assert planning.find("daa-card-title").text() == "Analysis protocol"
    assert planning.find("daa-card-label").text() == "Stage 04"
    assert len(planning.find_all("daa-metric")) == 7
    values = {metric.find("daa-metric-key").text(): metric.find("daa-metric-value").text()
              for metric in planning.find_all("daa-metric")}
    assert json.loads(values["Input constraints"]) == {"x": 2}
    assert json.loads(values["Output constraints"]) == {"y": -1}
    assert "old rationale" not in planning.text() and "Replanning budget" not in planning.text()
    plan_section = _sections_from_bundles([{"text/html": planning_html}])[0]
    plan_values = {metric.find("daa-metric-key").text(): metric.find("daa-metric-value").text()
                   for metric in _CardParser(plan_section["html"]).root.find_all("daa-metric")}
    assert plan_values == values

    presentation.display_similarity_screening_summary({
        "status": "success", "scope_id": "global", "selected_similarity_type": "first_kind",
        "fixed_output_mutual_information": 3.14, "joint_output_mutual_information": 3.16,
        "relative_mi_loss_without_output_scaling": .01, "max_relative_mi_change": .15,
        "screening_max_cosine_similarity": .7, "reason": "old explanatory reason",
    })
    screening_html = captured.pop()
    screening = _CardParser(screening_html).root
    assert len(screening.find_all("daa-metric")) == 10
    assert "3.14" in screening.text() and "3.16" in screening.text()
    assert "old explanatory reason" not in screening_html and "Methods and diagnostics" not in screening_html
    screen_section = _sections_from_bundles([{"text/html": screening_html}])[0]
    screen_values = {metric.find("daa-metric-key").text(): metric.find("daa-metric-value").text()
                     for metric in _CardParser(screen_section["html"]).root.find_all("daa-metric")}
    raw_screen_values = {metric.find("daa-metric-key").text(): metric.find("daa-metric-value").text()
                         for metric in screening.find_all("daa-metric")}
    assert screen_values == raw_screen_values
