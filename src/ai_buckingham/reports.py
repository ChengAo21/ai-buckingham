"""Read completed system cards for notebooks, Streamlit and static reports."""
from __future__ import annotations

import ast
import base64
from dataclasses import dataclass, field
from functools import lru_cache
import html
from html.parser import HTMLParser
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

from .artifacts import run_figures


@dataclass
class _Element:
    tag: str
    attrs: list[tuple[str, str | None]] = field(default_factory=list)
    children: list = field(default_factory=list)

    def classes(self):
        return dict(self.attrs).get("class", "").split()

    def text(self):
        return "".join(child.text() if isinstance(child, _Element) else html.unescape(child)
                        for child in self.children).strip()

    def find(self, class_name):
        if class_name in self.classes():
            return self
        for child in self.children:
            if isinstance(child, _Element):
                found = child.find(class_name)
                if found is not None:
                    return found
        return None

    def find_all(self, class_name):
        found = [self] if class_name in self.classes() else []
        for child in self.children:
            if isinstance(child, _Element):
                found.extend(child.find_all(class_name))
        return found


_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}


class _CardParser(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.root = _Element("div")
        self.stack = [self.root]
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        element = _Element(tag, attrs)
        self.stack[-1].children.append(element)
        if tag not in _VOID:
            self.stack.append(element)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(_Element(tag, attrs))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)

    def handle_entityref(self, name):
        self.handle_data("&" + name + ";")

    def handle_charref(self, name):
        self.handle_data("&#" + name + ";")


def _readable(element):
    """Keep card content while making every included detail immediately visible."""
    if isinstance(element, str):
        return element
    if element.tag in {"script", "iframe", "style"} or "daa-card-label" in element.classes():
        return ""
    if element.tag == "details":
        summary = next((child for child in element.children
                        if isinstance(child, _Element) and child.tag == "summary"), None)
        body = "".join(_readable(child) for child in element.children if child is not summary)
        if not body.strip():
            return ""
        heading = _readable(summary) if summary is not None else ""
        return '<section class="daa-flat-details">' + heading + body + "</section>"
    tag = "h4" if element.tag == "summary" else element.tag
    attrs = [(key, value) for key, value in element.attrs if not key.lower().startswith("on")]
    attributes = "".join(" " + key + ('="' + html.escape(value, quote=True) + '"' if value is not None else "")
                         for key, value in attrs)
    start = "<" + tag + attributes + ">"
    if tag in _VOID:
        return start
    body = "".join(_readable(child) for child in element.children)
    if tag in {"table", "thead", "tbody", "tr"} and not body.strip():
        return ""
    return start + body + "</" + tag + ">"


_STAGES = [
    ("results", "Selected dimensionless relations"),
    ("formulation", "Problem formulation"),
    ("dimensions", "Physical consistency and Buckingham–Π basis"),
    ("planning", "Analysis protocol"),
    ("regimes", "Physical-regime identification"),
    ("learning", "Dimensionless learning and simplification"),
]


_REPORT_SUMMARIES = {"interpretation", "interpretation_evidence", "cost"}


def _report_sources(run_dir: Path) -> tuple[dict, list[dict]]:
    state = run_dir / "state.json"
    bundles = run_dir / "evidence" / "display_bundles.json"
    return (json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {},
            json.loads(bundles.read_text(encoding="utf-8")) if bundles.is_file() else [])


def report_sections(run_dir: Path | str) -> list[dict]:
    """Read the scientific cards, interpretation, evidence and cost from a saved run."""
    return report_sections_from_state(*_report_sources(Path(run_dir)))


def report_sections_from_state(state: dict, bundles: list[dict]) -> list[dict]:
    """Assemble the same report sections for saved and in-memory results."""
    stages = _sections_from_bundles(bundles)
    results = [section for section in stages if section["id"] == "results"]
    details = [section for section in stages if section["id"] != "results"]
    return results + _interpretation_sections(state) + details + _cost_sections(state.get("run_provenance"))


def _summary_card(section_id: str, title: str, body: str) -> dict:
    return {
        "id": section_id,
        "title": title,
        "html": '<div class="daa-shell"><section class="daa-card">'
                f'{body}</section></div>',
    }


def _reference_source(record: dict) -> str:
    source = str(record.get("source") or "")
    identifier = str(record.get("source_identifier") or "")
    if not identifier:
        return html.escape(source)
    if identifier.lower().startswith("doi:"):
        url = "https://doi.org/" + identifier[4:].strip()
        link_text = identifier
    else:
        url = identifier
        link_text = source or identifier
    try:
        parsed = urlsplit(url)
        linked = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
    except ValueError:
        linked = False
    if not linked:
        return html.escape(" · ".join(dict.fromkeys(value for value in (source, identifier) if value)))
    link = f'<a href="{html.escape(url, quote=True)}">{html.escape(link_text)}</a>'
    return html.escape(source) + " · " + link if source and link_text != source else link


def _interpretation_sections(state: dict) -> list[dict]:
    retrieval = state.get("interpretation_knowledge_retrieval") or {}
    records = {record["entry_id"]: record for record in retrieval.get("matches", []) or []
               if record.get("entry_id")}
    references = {key: number for number, key in enumerate(records, 1)}

    def cited(record_ids):
        links = [f'<a href="#interpretation-reference-{references[key]}">[{references[key]}]</a>'
                 for key in record_ids if key in references]
        return f' <span class="daa-interpretation-citations">{" ".join(links)}</span>' if links else ""

    scope_cards = []
    interpretation = state.get("final_interpretation") or {}
    by_scope = {scope["scope_id"]: scope for scope in interpretation.get("scopes", [])}
    workflow = state.get("workflow_result") or {}
    for local in workflow.get("local_workflows", []) or []:
        scope_id = local.get("scope_id")
        scope = by_scope.get(scope_id)
        if not scope:
            continue
        formulas = (local.get("final_solution") or {}).get("input_formulas") or []
        groups = {group["group_index"]: group for group in scope.get("groups", [])}
        group_cards = []
        for index, formula in enumerate(formulas, 1):
            group = groups.get(index)
            if group:
                group_cards.append(
                    f'<div class="daa-formula">Π<sub>{index}</sub> = {html.escape(formula)}</div>'
                    f'<p>{html.escape(group["explanation"])}{cited(group.get("record_ids", []))}</p>'
                )
        if group_cards:
            scope_label = html.escape(scope_id.replace("_", " ").title())
            joint = scope.get("joint_explanation")
            joint_html = (f'<p><strong>Joint interpretation</strong> {html.escape(joint)}'
                          f'{cited(scope.get("record_ids", []))}</p>') if joint else ""
            scope_cards.append(f'<article class="daa-result"><h4>{scope_label}</h4>'
                               + "".join(group_cards) + joint_html + "</article>")
    body = ('<div class="daa-interpretation-scopes">' + "".join(scope_cards) + '</div>') if scope_cards else ""

    if records:
        cards = []
        for key, record in records.items():
            i = references[key]
            name = html.escape(str(record.get("canonical_name") or key))
            expression = html.escape(str(record.get("defining_expression") or ""))
            meaning = html.escape(str(record.get("physical_interpretation") or ""))
            source = _reference_source(record)
            cards.append(f'<article class="daa-result" id="interpretation-reference-{i}">'
                         f'<h4>[{i}] {name}</h4>'
                         + (f'<div class="daa-formula">{expression}</div>' if expression else "")
                         + (f'<p>{meaning}</p>' if meaning else "")
                         + (f'<p>{source}</p>' if source else "") + '</article>')
        body += ('<h4 class="daa-reference-heading" id="interpretation_evidence">'
                 'Retrieved dimensionless relations</h4>'
                 '<div class="daa-result-grid daa-reference-grid">' + "".join(cards) + '</div>')
    return [_summary_card("interpretation", "Physical interpretation", body)] if body else []


def _recorded_number(value) -> bool:
    return type(value) in {int, float} and math.isfinite(value) and value >= 0


_COST_STAGE_NODES = {
    "Problem formulation": ("Analyzer", "Output_Binding_Checker"),
    "Dimensional checking": ("Hallu_Checker",),
    "Buckingham–Π basis": ("Basis_Decider", "Basis_Executor"),
    "Analysis protocol": ("Workflow_Planner", "Workflow_Replanner"),
    "Numerical analysis": ("Workflow_Executor",),
    "Result interpretation": ("Workflow_Report",),
    "Visualization": ("Visualizer",),
}
_COST_STAGE_LABELS = {node: stage for stage, nodes in _COST_STAGE_NODES.items() for node in nodes}


def _cost_stage(node) -> str:
    return _COST_STAGE_LABELS.get(node, str(node or "Unassigned").replace("_", " "))


def _cost_total(rows: list[dict], field: str, format_value) -> str:
    recorded = [row[field] for row in rows if _recorded_number(row.get(field))]
    if rows and not recorded:
        return "Not reported"
    value = format_value(sum(recorded))
    return value if len(recorded) == len(rows) else value + " + unreported"


def _cost_stage_chart(node_timings) -> str:
    if not isinstance(node_timings, list) or not node_timings:
        return ""
    stages = {}
    for row in node_timings:
        stages.setdefault(_cost_stage(row.get("node")), []).append(row)
    ordered = sorted(stages, key=lambda label: list(_COST_STAGE_NODES).index(label)
                     if label in _COST_STAGE_NODES else len(_COST_STAGE_NODES))
    durations = {stage: sum(row["duration_seconds"] for row in rows
                            if _recorded_number(row.get("duration_seconds")))
                 for stage, rows in stages.items()}
    maximum = max(durations.values()) or 1
    bars = []
    for stage in ordered:
        duration = _cost_total(stages[stage], "duration_seconds", lambda value: f"{value:,.3f} s")
        width = 100 * durations[stage] / maximum
        bars.append(
            '<div class="daa-cost-stage">'
            f'<span class="daa-cost-stage-label">{html.escape(stage)}</span>'
            f'<span class="daa-cost-bar-track"><span class="daa-cost-bar" style="width:{width:.6f}%"></span></span>'
            f'<span class="daa-cost-stage-value">{duration}</span></div>'
        )
    return ('<figure class="daa-cost-chart" aria-label="Stage elapsed time">'
            '<figcaption>Stage elapsed time</figcaption>' + "".join(bars) + '</figure>')


def _cost_api_table(attempts) -> str:
    if not isinstance(attempts, list) or not attempts:
        return ""
    groups = {}
    for row in attempts:
        stage = _cost_stage(row.get("node"))
        kind = row.get("kind") or "unknown"
        model = row.get("requested_model") or row.get("response_model") or "Not recorded"
        groups.setdefault((stage, kind, str(model)), []).append(row)
    stage_order = {stage: index for index, stage in enumerate(_COST_STAGE_NODES)}
    ordered = sorted(groups, key=lambda key: (stage_order.get(key[0], len(stage_order)),
                                              {"llm": 0, "embedding": 1}.get(key[1], 2)))
    rows = []
    for stage, kind, model in ordered:
        calls = groups[(stage, kind, model)]
        inputs = calls
        if kind == "embedding":
            inputs = [{"input_tokens": row.get("input_tokens")
                       if _recorded_number(row.get("input_tokens")) else row.get("total_tokens")}
                      for row in calls]
        input_tokens = _cost_total(inputs, "input_tokens", lambda value: f"{int(value):,}")
        output_tokens = ("—" if kind == "embedding" else
                         _cost_total(calls, "output_tokens", lambda value: f"{int(value):,}"))
        seconds = _cost_total(calls, "duration_seconds", lambda value: f"{value:,.3f}")
        service = '<span class="daa-cost-service">Embedding</span>' if kind == "embedding" else ""
        cells = (html.escape(stage), html.escape(model) + service,
                 f"{len(calls):,}", input_tokens, output_tokens, seconds)
        rows.append('<tr>' + "".join(f'<td>{value}</td>' for value in cells) + '</tr>')
    return ('<div class="daa-front-scroll"><table class="daa-diagnostic-table daa-cost-table">'
            '<caption>API usage by stage</caption><thead><tr>'
            '<th scope="col">Stage</th><th scope="col">Model</th><th scope="col">Requests</th>'
            '<th scope="col">Input tokens</th><th scope="col">Output tokens</th>'
            '<th scope="col">API time (s)</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')


def _cost_sections(provenance: dict | None) -> list[dict]:
    if not provenance:
        return []
    attempts = provenance.get("http_attempts")
    requests = "Not recorded"
    seconds = "Not recorded"
    inputs = outputs = embedding_tokens = "Not recorded"

    def tokens(value):
        return f"{int(value):,}"

    def duration(value):
        return f"{value:,.3f} s"

    if isinstance(attempts, list):
        llm = [row for row in attempts if row.get("kind") == "llm"]
        embeddings = [row for row in attempts if row.get("kind") == "embedding"]
        requests = f"{len(attempts):,} ({len(llm):,} LLM, {len(embeddings):,} embedding)"
        seconds = _cost_total(attempts, "duration_seconds", duration)
        inputs = _cost_total(llm, "input_tokens", tokens)
        outputs = _cost_total(llm, "output_tokens", tokens)
        embedding_tokens = _cost_total(embeddings, "total_tokens", tokens)

    wall = provenance.get("wall_seconds")
    metrics = (
        ("Total wall time", duration(wall) if _recorded_number(wall) else "Not recorded"),
        ("Cumulative API request time", seconds),
        ("API requests", requests),
        ("LLM input tokens", inputs),
        ("LLM output tokens", outputs),
        ("Embedding tokens", embedding_tokens),
    )
    body = '<div class="daa-metrics">' + "".join(
        f'<div class="daa-metric"><div class="daa-metric-key">{label}</div>'
        f'<div class="daa-metric-value">{value}</div></div>'
        for label, value in metrics
    ) + '</div>'
    body += _cost_stage_chart(provenance.get("node_timings")) + _cost_api_table(attempts)
    return [_summary_card("cost", "Execution time and API usage", body)]


def _sections_from_bundles(bundles: list[dict]) -> list[dict]:
    """Select final scientific cards and normalize their reader presentation."""
    cards = {}
    for bundle in bundles:
        parsed = _CardParser(bundle.get("text/html", ""))
        for card in parsed.root.find_all("daa-card"):
            title_element = card.find("daa-card-title")
            if title_element is None:
                continue
            title = " ".join(title_element.text().split())
            if title == "Selected dimensionless relations":
                stage = "results"
            elif title == "Problem formulation":
                stage = "formulation"
            elif title in {"Physical consistency", "Buckingham–Π basis"}:
                stage = "dimensions"
            elif title == "Analysis protocol":
                stage = "planning"
            elif title == "Physical-regime identification":
                stage = "regimes"
            elif title.startswith("Similarity-class screening") or "candidate k=" in title or title in {"global", "Local model selection"} or title.startswith("regime_"):
                stage = "learning"
            else:
                continue
            cards[title] = (stage, _readable(card))
    sections = []
    for stage, title in _STAGES:
        content = "".join(content for group, content in cards.values() if group == stage)
        if content:
            sections.append({"id": stage, "title": title,
                             "html": '<div class="daa-shell">' + content + "</div>"})
    return sections


def _standalone_html(bundles: list[dict]) -> list[str]:
    """Keep custom rich HTML outside the system's cards and route decorations."""
    content = []
    for bundle in bundles:
        parsed = _CardParser(bundle.get("text/html", ""))
        if parsed.root.find_all("daa-card") or parsed.root.find_all("daa-shell"):
            continue
        body = "".join(_readable(child) for child in parsed.root.children)
        if body.strip():
            content.append(body)
    return content


@lru_cache(maxsize=1)
def report_styles() -> str:
    """Reuse the system card stylesheet without importing its numerical code."""
    module = ast.parse(Path(__file__).with_name("presentation.py").read_text(encoding="utf-8"))
    assignment = next(node for node in module.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "_AGENT_EDITORIAL_CSS"
                              for target in node.targets))
    styles = ast.literal_eval(assignment.value)
    return styles + """<style>
    .daa-flat-details {margin:1rem 0;}
    .daa-flat-details > h4 {margin:.75rem 0 .4rem;font-size:1rem;}
    .daa-shell table {width:100%;border-collapse:collapse;}
    .daa-shell td,.daa-shell th {overflow-wrap:anywhere;vertical-align:top;}
    .daa-shell .daa-front-scroll {overflow-x:auto;}
    .daa-report-figure {margin:1.5rem 0;}
    .daa-report-figure img {width:100%;height:auto;}
    .daa-report-stage > summary, .daa-report-stage h3 {overflow-wrap:anywhere;}
    .daa-report-stage {margin:1.25rem 0;border:1px solid #d9dee5;padding:1rem;}
    .daa-report-stage > summary {font:600 1.15rem Georgia,serif;cursor:pointer;}
    .daa-interpretation-scopes {display:grid;gap:10px;margin-top:10px;}
    .daa-interpretation-citations {white-space:nowrap;}
    .daa-reference-heading {margin:24px 0 12px;font-size:17px;}
    .daa-reference-grid {grid-template-columns:repeat(2,minmax(0,1fr));}
    .daa-cost-chart {margin:24px 0;font-family:"Times New Roman",Times,serif;}
    .daa-cost-chart figcaption {font-size:18px;font-weight:600;margin-bottom:14px;}
    .daa-cost-stage {display:grid;grid-template-columns:minmax(130px,190px) minmax(50px,1fr) minmax(78px,auto);align-items:center;gap:14px;margin:10px 0;}
    .daa-cost-stage-label {font-size:15px;line-height:1.25;overflow-wrap:anywhere;}
    .daa-cost-stage-value {font-size:15px;text-align:right;font-variant-numeric:tabular-nums;}
    .daa-cost-bar-track {display:block;background:#edf3f5;border-radius:3px;overflow:hidden;height:16px;}
    .daa-cost-bar {display:block;height:100%;background:#2a7285;border-radius:3px;}
    .daa-cost-table {min-width:650px;font-family:"Times New Roman",Times,serif;font-variant-numeric:tabular-nums;}
    .daa-cost-table caption {text-align:left;font-family:"Times New Roman",Times,serif;font-size:18px;font-weight:600;padding:0 0 10px;}
    .daa-cost-table th,.daa-cost-table td {font-family:"Times New Roman",Times,serif;padding:10px 12px;border-bottom:1px solid #dde5e9;}
    .daa-cost-table th:nth-child(n+3),.daa-cost-table td:nth-child(n+3) {text-align:right;white-space:nowrap;}
    .daa-cost-service {display:block;font-size:12px;color:#657982;margin-top:3px;}
    @media (max-width:640px) { .daa-reference-grid {grid-template-columns:1fr;} }
    @media (max-width:480px) { .daa-cost-stage {grid-template-columns:minmax(90px,1fr) minmax(40px,1.1fr) minmax(66px,auto);gap:9px;} .daa-cost-stage-label,.daa-cost-stage-value {font-size:13px;} }
    </style>"""


def _run_title(run_dir):
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    case_id = manifest["case_id"]
    metadata = Path(__file__).resolve().parents[2] / "docs" / "paper_cases.json"
    if metadata.is_file():
        cases = json.loads(metadata.read_text(encoding="utf-8"))["cases"]
        return next((case["title"] for case in cases if case["id"] == case_id), case_id)
    return case_id


def report_figures(run_dir: Path | str) -> list[Path]:
    """Prefer saved plot PNGs over captured copies in a run's presentation."""
    images = [path for path in run_figures(run_dir) if path.suffix.lower() == ".png"]
    originals = [path for path in images if not path.name.startswith("display_")]
    return originals or images


def report_figure_html(data_bytes: bytes, label: str) -> str:
    encoded = base64.b64encode(data_bytes).decode("ascii")
    return ('<figure class="daa-report-figure"><img src="data:image/png;base64,'
            + encoded + '" alt="' + html.escape(label, quote=True) + '"></figure>')


def render_report_content(sections, figure_html, *, fallback_html=()) -> str:
    """Lay out the report independently of the notebook, web or file wrapper."""
    content = [section["html"] for section in sections if section["id"] == "results"]
    if not any(section["id"] not in _REPORT_SUMMARIES for section in sections):
        content.extend(fallback_html or ["<p>Scientific stage cards are unavailable for this run.</p>"])
    content.extend(figure_html)
    for section in sections:
        if section["id"] != "results":
            expanded = " open" if section["id"] == "interpretation" else ""
            content.append('<details class="daa-report-stage" id="' + section["id"] + '"' + expanded + '><summary>'
                           + html.escape(section["title"]) + '</summary>' + section["html"] + '</details>')
    return "".join(content)


def render_report_body(run_dir: Path | str) -> str:
    """Render a saved report body for embedding in another page."""
    run_dir = Path(run_dir)
    state, bundles = _report_sources(run_dir)
    sections = report_sections_from_state(state, bundles)
    figures = (report_figure_html(figure.read_bytes(), figure.stem.replace("_", " "))
               for figure in report_figures(run_dir))
    fallback = _standalone_html(bundles) if all(section["id"] in _REPORT_SUMMARIES for section in sections) else ()
    return render_report_content(sections, figures, fallback_html=fallback)


def render_report(run_dir: Path | str) -> str:
    """Render the selected run's scientific cards and figures as standalone HTML."""
    run_dir = Path(run_dir)
    title = html.escape(_run_title(run_dir))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    status = manifest.get("status", "unknown")
    run_status = ('<p class="daa-run-status">Run status: ' + html.escape(str(status)) + '</p>'
                  if status != "completed" else "")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>' + title + '</title>' + report_styles()
            + '<style>body{font:16px/1.5 Arial,sans-serif;margin:2rem auto;max-width:1180px;padding:0 1.25rem;color:#17202a}h1{font-family:Georgia,serif;font-size:2rem;overflow-wrap:anywhere}</style>'
            '</head><body><h1>' + title + '</h1>' + run_status + render_report_body(run_dir) + "</body></html>")


def export_report(run_dir: Path | str, output_path: Path | str) -> Path:
    """Write the selected run's standalone report atomically."""
    run_dir = Path(run_dir).resolve()
    output_path = Path(output_path)
    page = render_report(run_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=output_path.parent, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(page)
        os.replace(temporary, output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output_path
