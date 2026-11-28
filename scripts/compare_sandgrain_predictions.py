"""Compare seven original predictors with the learned groups on one saved split.

This is an explicit offline GPR refit using the existing validation routine.
It does not repeat discovery or change the selected representation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def plot_prediction_comparison(predictions, output_dir: Path) -> None:
    """Draw the saved prediction comparison without fitting either model."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "Times New Roman", "font.size": 10,
             "axes.labelsize": 13, "axes.titlesize": 14, "axes.linewidth": .65,
             "text.color": "#203F50", "axes.labelcolor": "#203F50",
             "xtick.color": "#203F50", "ytick.color": "#203F50",
             "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
             "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
             "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
             "mathtext.fallback": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
             "svg.hashsalt": "ai-buckingham-sandgrain-prediction"}
    train_color, test_color, line_color = "#9AAEBB", "#159F94", "#203F50"
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.75))
        fig.subplots_adjust(left=.075, right=.975, bottom=.28, top=.88, wspace=.37)
        reference = predictions["reference"].to_numpy(dtype=float)
        x_max = max(25.5, float(reference.max()) * 1.04)
        y_max = max(30.0, float(predictions[["reference", "original_seven", "learned_groups"]].max().max()) * 1.08)
        for ax, column, title in zip(axes, ("original_seven", "learned_groups"),
                                     ("Seven raw descriptors", "Two learned groups")):
            for part, color, filled in (("train", train_color, False), ("test", test_color, True)):
                rows = predictions["split"].eq(part).to_numpy()
                observed = reference[rows]
                estimated = predictions.loc[rows, column].to_numpy(dtype=float)
                ax.scatter(observed, estimated, s=42 if filled else 32, marker="o",
                           facecolors=color if filled else "white", edgecolors=color,
                           linewidths=.9, alpha=.98 if filled else .85, zorder=3)
                mare = float(np.mean(np.abs((estimated - observed) / observed)) * 100)
                r2 = float(1 - np.sum((estimated - observed)**2) / np.sum((observed - observed.mean())**2))
                ax.text(.04, .945 if part == "train" else .855,
                        f"{part.title()} MARE {mare:.2f}%    " + rf"$R^2 = {r2:.3f}$",
                        transform=ax.transAxes, va="top", color="#245B78" if part == "train" else test_color,
                        fontsize=10.5)
            xx = np.linspace(0, x_max, 100)
            ax.plot(xx, xx, color=line_color, linewidth=1)
            ax.plot(xx, 1.35 * xx, ":", color="#8DA5B4", linewidth=1)
            ax.plot(xx, .65 * xx, ":", color="#8DA5B4", linewidth=1)
            ax.set(xlim=(0, x_max), ylim=(0, y_max), xlabel=r"Reference $k_s/R_a$",
                   ylabel=r"Predicted $k_s/R_a$", title=title)
            ax.grid(color="#dce6ec", linewidth=.55, alpha=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            for spine in ("left", "bottom"):
                ax.spines[spine].set_color("#8195A0")
            ax.tick_params(width=.6, length=3)
        train_count = int(predictions["split"].eq("train").sum())
        test_count = int(predictions["split"].eq("test").sum())
        handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                          markeredgecolor=train_color, markersize=6,
                          label=f"Training surfaces (n={train_count})"),
                   Line2D([], [], marker="o", linestyle="none", color=test_color, markersize=6,
                          label=f"Test surfaces (n={test_count})"),
                   Line2D([], [], linestyle=":", color="#8DA5B4", linewidth=1,
                          label="±35% relative-error bounds")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .035),
                   ncol=3, frameon=False, fontsize=10, columnspacing=2.8, handletextpad=.7)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output_dir / f"sandgrain_prediction.{extension}", dpi=160,
                        metadata={"CreationDate": None} if extension == "pdf" else None)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "generated" / "sandgrain_prediction")
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    from ai_buckingham.artifacts import read_json, sha256_file, write_json
    from ai_buckingham.optimization import global_coef_to_pi_mat
    from ai_buckingham.plotting import _load_visualization_frame
    from ai_buckingham.validation import evaluate_gpr_collapse, resolve_gpr_validation_options
    runs = sorted((ROOT / "results" / "cases" / "sandgrain").glob("*/manifest.json"), reverse=True)
    selected = args.run_dir
    if selected is None:
        selected = next((p.parent for p in runs if read_json(p).get("status") == "completed"), None)
    if selected is None:
        raise FileNotFoundError("A completed Sandgrain run is required.")
    selected = selected.resolve()
    state = read_json(selected / "state.json")
    local = next(local for local in state["workflow_result"]["local_workflows"] if local.get("status") == "success")
    final = local["final_solution"]
    fixed_split = final["gpr_validation"].get("fixed_split")
    if fixed_split is None:
        raise ValueError("The comparison requires the exact recorded source-stratified split.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "manifest.json").exists():
        raise FileExistsError("Comparison already exists; use another output directory.")
    config = read_json(ROOT / "configs" / "cases" / "sandgrain.json")
    source = ROOT / config["dataset"]
    raw = pd.read_csv(source, float_precision="round_trip")
    transformed = _load_visualization_frame(source, state["workflow_result"])
    columns = state["input_vars"]
    raw_predictors = raw[columns].to_numpy(dtype=float)
    X = transformed[columns].to_numpy(dtype=float)
    learned = np.column_stack([global_coef_to_pi_mat(np.asarray(row), X).ravel() for row in final["input_physical_exponents"]])
    target = raw[state["output_var"]].to_numpy(dtype=float)
    options = resolve_gpr_validation_options(state["manual_hyperparams"])
    reports, models = {}, {}
    for label, coordinates in [("original_seven", raw_predictors), ("learned_groups", learned)]:
        captured = []
        report = evaluate_gpr_collapse(coordinates, target,
            max_samples=options["gpr_max_samples"], repeats=options["gpr_n_splits"],
            n_restarts_optimizer=options["gpr_n_restarts_optimizer"], log_features=options["gpr_log_features"],
            log_target=options["gpr_log_target"], constant_value_bounds=options["gpr_constant_value_bounds"],
            length_scale_bounds=options["gpr_length_scale_bounds"], noise_level_bounds=options["gpr_noise_level_bounds"],
            r2_threshold=options["gpr_r2_threshold"], test_size=options["gpr_test_size"], random_state=options["gpr_random_state"],
            fixed_split=fixed_split, on_first_fit=captured.append)
        if report["status"] != "success" or not captured:
            raise RuntimeError("GPR comparison fit did not complete.")
        model, train, test, seed, log_x, log_y = captured[0]
        predictions = model.predict(np.log(coordinates) if log_x else coordinates).ravel()
        if log_y:
            predictions = np.exp(predictions)
        reports[label] = report
        models[label] = predictions
    agreement = bool(np.isclose(reports["learned_groups"]["test_r2_mean"], final["gpr_validation"]["test_r2_mean"], rtol=1e-8, atol=1e-8))
    split = np.full(len(raw), "train", dtype=object)
    split[np.asarray(fixed_split["test_rows"], dtype=int)] = "test"
    predictions = pd.DataFrame({"csv_row": np.arange(len(raw)), "source": raw["case"], "split": split,
                                "reference": target, **models})
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    plot_prediction_comparison(predictions, args.output_dir)
    write_json(args.output_dir / "manifest.json", {"mode": "offline_validation_refit", "source_run": selected.relative_to(ROOT).as_posix(),
        "dataset_sha256": sha256_file(source), "original_features": columns, "learned_group_count": learned.shape[1],
        "train_count": int(np.count_nonzero(split == "train")), "test_count": int(np.count_nonzero(split == "test")),
        "fixed_split": fixed_split, "gpr_options": options, "validation": reports,
        "learned_r2_matches_saved_run": agreement,
        "method": "Both representations use the existing evaluate_gpr_collapse implementation and the identical recorded source-stratified train/test rows. Raw predictors use unshifted original Sk; learned groups use the declared preprocessing snapshot.",
        "files": {p.name: sha256_file(p) for p in sorted(args.output_dir.iterdir()) if p.is_file()}})
    print(json.dumps({"status": "completed", "learned_r2_matches_saved_run": agreement,
                      "scores": {k:v["test_r2_mean"] for k,v in reports.items()}}))


if __name__ == "__main__":
    main()
