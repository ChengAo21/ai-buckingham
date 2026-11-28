"""Export figure source tables from completed runs without calling APIs."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "plot_data")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    from ai_buckingham.plot_data import export_plot_data
    count = 0
    for path in sorted((ROOT / "results" / "cases").glob("*/*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            continue
        state = json.loads((path.parent / "state.json").read_text(encoding="utf-8"))
        destination = output / manifest["case_id"] / manifest["run_id"]
        result = export_plot_data(state, destination)
        print(json.dumps({"case": manifest["case_id"], "tables": len(result["files"]), "warnings": result["warnings"]}))
        count += 1
    return count


if __name__ == "__main__":
    main()
