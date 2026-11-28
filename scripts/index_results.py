"""Index actual case runs and figure sources without inventing missing evidence."""
from pathlib import Path
import json
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from ai_buckingham.artifacts import find_runs, run_figures, write_json
    cases, summaries = [], []
    for config in sorted((ROOT / "configs" / "cases").glob("*.json")):
        case = json.loads(config.read_text(encoding="utf-8"))
        runs = find_runs(ROOT, case["case_id"])
        records = []
        for run in runs:
            folder = Path(run.pop("run_dir"))
            run.pop("_run_dir", None)
            trace = folder / "evidence" / "optimization_trace.jsonl"
            generations = 0
            if trace.is_file():
                generations = sum(json.loads(line).get("event") == "optimizer_generation" for line in trace.read_text(encoding="utf-8").splitlines() if line.strip())
            records.append({"run_id": run["run_id"], "status": run["status"], "mode": run.get("mode"),
                            "directory": folder.relative_to(ROOT).as_posix(),
                            "manifest": (folder / "manifest.json").relative_to(ROOT).as_posix(),
                            "optimizer_generations": generations,
                            "figures": [p.relative_to(ROOT).as_posix() for p in run_figures(folder)],
                            "report": (folder / "result.html").relative_to(ROOT).as_posix()})
        successful = [item for item in records if item["status"] == "completed"]
        if successful:
            state = json.loads((ROOT / successful[-1]["directory"] / "state.json").read_text(encoding="utf-8"))
            numerical = state.get("workflow_result") or {}
            for local in numerical.get("local_workflows", []):
                if local.get("status") != "success":
                    continue
                final = local.get("final_solution") or {}
                summaries.append({"case_id": case["case_id"], "run_id": successful[-1]["run_id"],
                    "mechanism_decision": numerical.get("mechanism_decision"), "scope_id": local.get("scope_id"),
                    "local_samples": local.get("n_samples"), "similarity_type": local.get("similarity_type"),
                    "group_count": local.get("locked_count"), "mutual_information": final.get("mutual_information"),
                    "information_score": final.get("normalized_information_score"),
                    "conditional_test_r2": (final.get("gpr_validation") or {}).get("test_r2_mean"),
                    "input_formulas": json.dumps(final.get("input_formulas"), ensure_ascii=False),
                    "output_formula": final.get("output_dimensionless_formula"),
                    "recorded_attempts": len(records)})
        cases.append({"case_id": case["case_id"], "title": case["title"],
                      "dataset": case["dataset"], "notebook": f"notebooks/cases/{case['case_id']}.ipynb",
                      "selected_run": successful[-1]["run_id"] if successful else None,
                      "runs": records})
    study = {
        "mhd_discovery": ["mhd"],
        "four_type_i_examples": ["pressure_gradient", "rayleigh_benard", "laser_keyhole", "blasius"],
        "sandgrain_prediction": ["sandgrain"],
        "type_ii_examples": ["velocity_scaling", "goldenfeld"],
        "multiple_regimes": ["cess_channel", "rough_pipe"],
    }
    index = {"schema_version": "1.0", "cases": cases, "study_figure_groups": study,
             "historical_comparisons": {name: f"reproduction/{name}/README.md" for name in ["rag_ablation", "regime_comparison", "velocity_comparison"]},
             "mi_landscapes": {case["case_id"]: f"results/cases/{case['case_id']}/mi_landscape"
                               for case in cases
                               if (ROOT / "results" / "cases" / case["case_id"] / "mi_landscape").is_dir()},
             "interpretation": "The included snapshot contains reviewed completed case executions. Historical comparison evidence is identified separately; reader-created runs belong under generated/."}
    write_json(ROOT / "results" / "index.json", index)
    if summaries:
        with (ROOT / "results" / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    paper_cases = json.loads((ROOT / "docs" / "paper_cases.json").read_text(encoding="utf-8"))["cases"]
    by_id = {case["case_id"]: case for case in cases}
    rows = ["# Case results", "",
            "The table follows the ten cases in the accompanying paper. **View results** opens the system's HTML cards and figures; **Reproduce** gives the case inputs, configuration and commands. Each run directory contains `result.html`, state, settings, numerical tables, `plots/` and workflow records. `index.json` selects the paper's run for each case.",
            "", "| Case | Results | Reproduce |", "|---|---|---|"]
    for paper_case in paper_cases:
        case = by_id[paper_case["id"]]
        page = f"https://chengao21.github.io/ai-buckingham/cards/{case['case_id']}.html"
        rows.append(f"| {paper_case['title']} | [View results]({page}) | [Reproduce]({page}#reproduce) |")
    rows += ["", "The case notebooks rebuild reports from the saved results offline. New analyses use their own directories under `generated/cases/`, with an HTML report for each run. See the [result-file guide](../docs/evidence.md) for file contents and validation settings.", ""]
    (ROOT / "results" / "README.md").write_text("\n".join(rows), encoding="utf-8", newline="\n")
    print(json.dumps({"cases": len(cases), "completed_cases": sum(bool(c["selected_run"]) for c in cases), "attempts": sum(len(c["runs"]) for c in cases)}))


if __name__ == "__main__":
    main()
