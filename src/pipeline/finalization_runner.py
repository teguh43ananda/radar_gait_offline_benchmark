from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.io.result_writer import (
    FINAL_OFFLINE_SUMMARY_COLUMNS,
    write_records_csv,
)
from src.pipeline.config_builder import build_all_preprocessing_configs
from src.pipeline.run_manager import load_yaml_file, write_json_file


FINAL_PIPELINE_ROLES = {
    ("GMF", "GMF_N005_A0950", "legacy_max_vparallel_vz"): {
        "final_role": "main_realtime_candidate",
        "decision_note": (
            "Selected as the main offline-to-realtime candidate because it achieved "
            "zero failure on calibration and locked test, the best locked-test "
            "step-count MAE, the best locked-test mean-step-length MAE, and the "
            "most stable trajectory diagnostics among the pre-selected pipelines."
        ),
    },
    ("GMF", "GMF_N007_A0950", "legacy_max_vparallel_vz"): {
        "final_role": "secondary_accuracy_candidate",
        "decision_note": (
            "Retained as the secondary accuracy-oriented candidate because it was "
            "selected from calibration as the best step-count candidate, although "
            "it did not outperform the robustness-oriented GMF candidate on locked test."
        ),
    },
    ("DBSCAN", "DBSCAN_E035_MS005", "legacy_max_vparallel_vz"): {
        "final_role": "dbscan_comparator",
        "decision_note": (
            "Retained as the density-based comparator because it represents the most "
            "stable DBSCAN candidate selected from calibration."
        ),
    },
}


MAIN_REALTIME_KEY = (
    "GMF",
    "GMF_N005_A0950",
    "legacy_max_vparallel_vz",
)


def _append_finalization_log(run_dir: Path, message: str) -> None:
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "run_log.txt"

    with log_path.open("a", encoding="utf-8") as file:
        file.write(f"{message}\n")


def _require_file(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def _require_columns(df: pd.DataFrame, required_columns: list[str], file_name: str) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required column(s) in {file_name}: {missing}")


def _match_one(
    df: pd.DataFrame,
    method: str,
    config_id: str,
    signal_mode: str,
    file_name: str,
) -> pd.Series:
    match_df = df.loc[
        (df["method"] == method)
        & (df["config_id"] == config_id)
        & (df["signal_mode"] == signal_mode)
    ].copy()

    if len(match_df) != 1:
        raise ValueError(
            f"Expected exactly one row in {file_name} for "
            f"{method} | {config_id} | {signal_mode}, found {len(match_df)}."
        )

    return match_df.iloc[0]


def _value(row: pd.Series, column: str):
    if column not in row.index:
        return pd.NA

    return row[column]


def _build_final_summary_records(
    selected_df: pd.DataFrame,
    calibration_summary_df: pd.DataFrame,
    test_summary_df: pd.DataFrame,
) -> list[dict]:
    records: list[dict] = []

    for _, selected_row in selected_df.iterrows():
        method = str(selected_row["method"])
        config_id = str(selected_row["config_id"])
        signal_mode = str(selected_row["signal_mode"])
        key = (method, config_id, signal_mode)

        role_info = FINAL_PIPELINE_ROLES.get(
            key,
            {
                "final_role": "selected_comparator",
                "decision_note": "Pre-selected from calibration and retained for locked-test comparison.",
            },
        )

        calibration_row = _match_one(
            calibration_summary_df,
            method=method,
            config_id=config_id,
            signal_mode=signal_mode,
            file_name="02_pipeline_summary.csv",
        )

        test_row = _match_one(
            test_summary_df,
            method=method,
            config_id=config_id,
            signal_mode=signal_mode,
            file_name="05_test_pipeline_summary.csv",
        )

        record = {
            "run_id": str(selected_row["run_id"]),
            "final_role": role_info["final_role"],
            "selection_scope": str(selected_row["selection_scope"]),
            "method": method,
            "config_id": config_id,
            "signal_mode": signal_mode,

            "calibration_n_trials": _value(calibration_row, "n_trials"),
            "calibration_n_success": _value(calibration_row, "n_success"),
            "calibration_failure_rate": _value(calibration_row, "failure_rate"),
            "calibration_step_count_MAE": _value(calibration_row, "step_count_MAE"),
            "calibration_step_count_RMSE": _value(calibration_row, "step_count_RMSE"),
            "calibration_walking_speed_MAE": _value(calibration_row, "walking_speed_MAE"),
            "calibration_walking_speed_RMSE": _value(calibration_row, "walking_speed_RMSE"),
            "calibration_mean_step_length_MAE": _value(calibration_row, "mean_step_length_MAE"),
            "calibration_mean_step_length_RMSE": _value(calibration_row, "mean_step_length_RMSE"),

            "test_n_trials": _value(test_row, "n_trials"),
            "test_n_success": _value(test_row, "n_success"),
            "test_failure_rate": _value(test_row, "failure_rate"),
            "test_step_count_MAE": _value(test_row, "step_count_MAE"),
            "test_step_count_RMSE": _value(test_row, "step_count_RMSE"),
            "test_walking_speed_MAE": _value(test_row, "walking_speed_MAE"),
            "test_walking_speed_RMSE": _value(test_row, "walking_speed_RMSE"),
            "test_mean_step_length_MAE": _value(test_row, "mean_step_length_MAE"),
            "test_mean_step_length_RMSE": _value(test_row, "mean_step_length_RMSE"),

            "calibration_valid_frame_rate_mean": _value(calibration_row, "valid_frame_rate_mean"),
            "test_valid_frame_rate_mean": _value(test_row, "valid_frame_rate_mean"),
            "calibration_mid_gap_ratio_mean": _value(calibration_row, "mid_gap_ratio_mean"),
            "test_mid_gap_ratio_mean": _value(test_row, "mid_gap_ratio_mean"),
            "calibration_retained_point_ratio_mean": _value(calibration_row, "retained_point_ratio_mean"),
            "test_retained_point_ratio_mean": _value(test_row, "retained_point_ratio_mean"),

            "final_decision_note": role_info["decision_note"],
        }

        records.append(record)

    role_order = {
        "main_realtime_candidate": 0,
        "secondary_accuracy_candidate": 1,
        "dbscan_comparator": 2,
        "selected_comparator": 3,
    }

    records = sorted(
        records,
        key=lambda item: role_order.get(item["final_role"], 99),
    )

    return records


def _to_plain_dict(obj: Any) -> dict:
    if obj is None:
        return {}

    if is_dataclass(obj):
        return asdict(obj)

    if isinstance(obj, dict):
        return dict(obj)

    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)

    return {}


def _build_preprocessing_lookup(project_root: Path) -> dict[tuple[str, str], Any]:
    gmf_grid_yaml = load_yaml_file(project_root / "configs" / "gmf_grid.yaml")
    dbscan_grid_yaml = load_yaml_file(project_root / "configs" / "dbscan_grid.yaml")

    preprocessing_configs = build_all_preprocessing_configs(
        gmf_grid_yaml=gmf_grid_yaml,
        dbscan_grid_yaml=dbscan_grid_yaml,
    )

    lookup = {}

    for config in preprocessing_configs:
        lookup[(config.method, config.config_id)] = config

    return lookup


def _build_locked_config(
    run_dir: Path,
    project_root: Path,
    final_summary_df: pd.DataFrame,
) -> dict:
    method, config_id, signal_mode = MAIN_REALTIME_KEY

    main_row = _match_one(
        final_summary_df,
        method=method,
        config_id=config_id,
        signal_mode=signal_mode,
        file_name="06_final_offline_summary.csv",
    )

    preprocessing_lookup = _build_preprocessing_lookup(project_root)

    if (method, config_id) not in preprocessing_lookup:
        raise ValueError(f"Final preprocessing config not found in grid: {method} | {config_id}")

    preprocessing_config = preprocessing_lookup[(method, config_id)]

    gmf_config = _to_plain_dict(getattr(preprocessing_config, "gmf_config", None))
    dbscan_config = _to_plain_dict(getattr(preprocessing_config, "dbscan_config", None))

    roi_config = load_yaml_file(project_root / "configs" / "spatial_filter.yaml")
    gait_config = load_yaml_file(project_root / "configs" / "gait_extraction.yaml")
    signal_modes_config = load_yaml_file(project_root / "configs" / "signal_modes.yaml")

    locked_config = {
        "run_id": str(main_row["run_id"]),
        "baseline_version": "offline_locked_baseline_v1",
        "selection_basis": {
            "calibration_file": str(run_dir / "02_pipeline_summary.csv"),
            "selected_pipelines_file": str(run_dir / "03_selected_pipelines.csv"),
            "locked_test_file": str(run_dir / "05_test_pipeline_summary.csv"),
        },
        "final_candidate": {
            "final_role": str(main_row["final_role"]),
            "method": method,
            "config_id": config_id,
            "signal_mode": signal_mode,
            "decision_note": str(main_row["final_decision_note"]),
        },
        "locked_test_performance": {
            "n_trials": _python_scalar(main_row["test_n_trials"]),
            "n_success": _python_scalar(main_row["test_n_success"]),
            "failure_rate": _python_scalar(main_row["test_failure_rate"]),
            "step_count_MAE": _python_scalar(main_row["test_step_count_MAE"]),
            "step_count_RMSE": _python_scalar(main_row["test_step_count_RMSE"]),
            "walking_speed_MAE": _python_scalar(main_row["test_walking_speed_MAE"]),
            "walking_speed_RMSE": _python_scalar(main_row["test_walking_speed_RMSE"]),
            "mean_step_length_MAE": _python_scalar(main_row["test_mean_step_length_MAE"]),
            "mean_step_length_RMSE": _python_scalar(main_row["test_mean_step_length_RMSE"]),
        },
        "preprocessing": {
            "method": method,
            "config_id": config_id,
            "gmf": gmf_config,
            "dbscan": dbscan_config,
        },
        "roi": roi_config,
        "trajectory_and_gait": gait_config,
        "signal_modes": signal_modes_config,
        "realtime_readiness_note": (
            "This configuration is exported as the offline-locked candidate for "
            "future real-time replay and live radar implementation. Further "
            "real-time adaptation must preserve the locked preprocessing and signal "
            "configuration unless a new offline refinement protocol is explicitly defined."
        ),
    }

    return locked_config


def _python_scalar(value):
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value

    return value


def _write_yaml_file(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            data,
            file,
            sort_keys=False,
            allow_unicode=True,
        )


def _build_realtime_candidate_yaml(locked_config: dict) -> dict:
    final_candidate = locked_config["final_candidate"]
    preprocessing = locked_config["preprocessing"]

    realtime_config = {
        "baseline_version": locked_config["baseline_version"],
        "pipeline": {
            "method": final_candidate["method"],
            "config_id": final_candidate["config_id"],
            "signal_mode": final_candidate["signal_mode"],
        },
        "roi": locked_config["roi"],
        "gmf": preprocessing.get("gmf", {}),
        "dbscan": preprocessing.get("dbscan", {}),
        "trajectory_and_gait": locked_config["trajectory_and_gait"],
        "signal_modes": locked_config["signal_modes"],
        "notes": {
            "source": "Phase 9 final offline consolidation",
            "intended_use": "real-time replay and live radar implementation candidate",
            "do_not_tune_on_test": True,
        },
    }

    return realtime_config


def _format_float(value, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"

    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def _build_markdown_report(
    final_summary_df: pd.DataFrame,
    locked_config: dict,
) -> str:
    main_df = final_summary_df.loc[
        final_summary_df["final_role"] == "main_realtime_candidate"
    ].copy()

    if len(main_df) != 1:
        raise ValueError("Expected exactly one main_realtime_candidate row.")

    main_row = main_df.iloc[0]

    lines: list[str] = []

    lines.append("# Final Offline Benchmark Report")
    lines.append("")
    lines.append("## 1. Purpose")
    lines.append("")
    lines.append(
        "This report consolidates the offline calibration and locked-test results "
        "for radar point-cloud based aggregate gait parameter estimation. The goal "
        "is to lock a defensible baseline configuration before moving to real-time "
        "replay or live radar implementation."
    )
    lines.append("")
    lines.append("## 2. Evaluation Protocol")
    lines.append("")
    lines.append("- Calibration split: subjects A-G, primary path group.")
    lines.append("- Locked test split: subjects H-I-J, primary path group.")
    lines.append("- Pipeline selection was performed on calibration results only.")
    lines.append("- Locked test used only the pre-selected pipelines from `03_selected_pipelines.csv`.")
    lines.append("")
    lines.append("## 3. Final Recommended Candidate")
    lines.append("")
    lines.append(f"- Method: `{main_row['method']}`")
    lines.append(f"- Config ID: `{main_row['config_id']}`")
    lines.append(f"- Signal mode: `{main_row['signal_mode']}`")
    lines.append(f"- Final role: `{main_row['final_role']}`")
    lines.append("")
    lines.append("### Locked-test performance")
    lines.append("")
    lines.append(f"- Test trials: {main_row['test_n_trials']}")
    lines.append(f"- Test success: {main_row['test_n_success']}")
    lines.append(f"- Test failure rate: {_format_float(main_row['test_failure_rate'], 4)}")
    lines.append(f"- Step-count MAE: {_format_float(main_row['test_step_count_MAE'], 3)} steps")
    lines.append(f"- Step-count RMSE: {_format_float(main_row['test_step_count_RMSE'], 3)} steps")
    lines.append(f"- Walking-speed MAE: {_format_float(main_row['test_walking_speed_MAE'], 3)} m/s")
    lines.append(f"- Walking-speed RMSE: {_format_float(main_row['test_walking_speed_RMSE'], 3)} m/s")
    lines.append(f"- Mean-step-length MAE: {_format_float(main_row['test_mean_step_length_MAE'], 3)} m")
    lines.append(f"- Mean-step-length RMSE: {_format_float(main_row['test_mean_step_length_RMSE'], 3)} m")
    lines.append("")
    lines.append("## 4. Selected Pipeline Comparison")
    lines.append("")
    lines.append(
        "| Final role | Method | Config | Signal | Calib step MAE | Test step MAE | "
        "Calib speed MAE | Test speed MAE | Calib length MAE | Test length MAE | "
        "Calib failure | Test failure |"
    )
    lines.append(
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    for _, row in final_summary_df.iterrows():
        lines.append(
            f"| {row['final_role']} "
            f"| {row['method']} "
            f"| {row['config_id']} "
            f"| {row['signal_mode']} "
            f"| {_format_float(row['calibration_step_count_MAE'], 3)} "
            f"| {_format_float(row['test_step_count_MAE'], 3)} "
            f"| {_format_float(row['calibration_walking_speed_MAE'], 3)} "
            f"| {_format_float(row['test_walking_speed_MAE'], 3)} "
            f"| {_format_float(row['calibration_mean_step_length_MAE'], 3)} "
            f"| {_format_float(row['test_mean_step_length_MAE'], 3)} "
            f"| {_format_float(row['calibration_failure_rate'], 4)} "
            f"| {_format_float(row['test_failure_rate'], 4)} |"
        )

    lines.append("")
    lines.append("## 5. Decision Notes")
    lines.append("")

    for _, row in final_summary_df.iterrows():
        lines.append(f"### {row['final_role']}")
        lines.append("")
        lines.append(f"`{row['method']} | {row['config_id']} | {row['signal_mode']}`")
        lines.append("")
        lines.append(str(row["final_decision_note"]))
        lines.append("")

    lines.append("## 6. Locked Configuration")
    lines.append("")
    lines.append(
        "The final configuration has been exported to "
        "`metadata/final_locked_config.json` and "
        "`metadata/realtime_candidate_config.yaml`."
    )
    lines.append("")
    lines.append("## 7. Known Limitations")
    lines.append("")
    lines.append("- The reference is an aggregate manual/path-length-based reference, not a motion-capture gold standard.")
    lines.append("- The evaluation is performed in a controlled indoor environment.")
    lines.append("- The current walking-speed estimator remains sensitive to centroid jitter.")
    lines.append("- The locked configuration should be treated as baseline v1 before any post-baseline offline refinement.")
    lines.append("")
    lines.append("## 8. Next Step")
    lines.append("")
    lines.append(
        "The recommended next step is real-time replay simulation using the locked "
        "offline candidate before proceeding to live radar integration."
    )
    lines.append("")

    return "\n".join(lines)


def run_finalization(run_dir: str | Path, project_root: str | Path | None = None) -> dict:
    """
    Run Phase 9 final offline consolidation.

    Required files in run_dir:
    - 02_pipeline_summary.csv
    - 03_selected_pipelines.csv
    - 05_test_pipeline_summary.csv
    """
    run_dir = Path(run_dir)

    if project_root is None:
        project_root = Path.cwd()
    else:
        project_root = Path(project_root)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    selected_path = run_dir / "03_selected_pipelines.csv"
    calibration_summary_path = run_dir / "02_pipeline_summary.csv"
    test_summary_path = run_dir / "05_test_pipeline_summary.csv"

    _require_file(selected_path, "Selected pipelines file")
    _require_file(calibration_summary_path, "Calibration summary file")
    _require_file(test_summary_path, "Locked test summary file")

    _append_finalization_log(run_dir, "Final offline consolidation started.")

    selected_df = pd.read_csv(selected_path)
    calibration_summary_df = pd.read_csv(calibration_summary_path)
    test_summary_df = pd.read_csv(test_summary_path)

    selected_required_columns = [
        "run_id",
        "selection_scope",
        "method",
        "config_id",
        "signal_mode",
        "selected_from_split",
    ]

    summary_required_columns = [
        "run_id",
        "split",
        "method",
        "config_id",
        "signal_mode",
        "n_trials",
        "n_success",
        "failure_rate",
        "step_count_MAE",
        "step_count_RMSE",
        "walking_speed_MAE",
        "walking_speed_RMSE",
        "mean_step_length_MAE",
        "mean_step_length_RMSE",
        "valid_frame_rate_mean",
        "mid_gap_ratio_mean",
        "retained_point_ratio_mean",
    ]

    _require_columns(selected_df, selected_required_columns, "03_selected_pipelines.csv")
    _require_columns(calibration_summary_df, summary_required_columns, "02_pipeline_summary.csv")
    _require_columns(test_summary_df, summary_required_columns, "05_test_pipeline_summary.csv")

    if set(selected_df["selected_from_split"].astype(str).tolist()) != {"calibration"}:
        raise ValueError("Selected pipelines must originate from calibration split only.")

    final_records = _build_final_summary_records(
        selected_df=selected_df,
        calibration_summary_df=calibration_summary_df,
        test_summary_df=test_summary_df,
    )

    final_summary_path = run_dir / "06_final_offline_summary.csv"

    final_summary_df = write_records_csv(
        records=final_records,
        output_path=final_summary_path,
        columns=FINAL_OFFLINE_SUMMARY_COLUMNS,
    )

    metadata_dir = run_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    locked_config = _build_locked_config(
        run_dir=run_dir,
        project_root=project_root,
        final_summary_df=final_summary_df,
    )

    locked_config_path = metadata_dir / "final_locked_config.json"

    write_json_file(
        locked_config_path,
        locked_config,
    )

    realtime_config = _build_realtime_candidate_yaml(locked_config)

    realtime_config_path = metadata_dir / "realtime_candidate_config.yaml"

    _write_yaml_file(
        realtime_config_path,
        realtime_config,
    )

    report_text = _build_markdown_report(
        final_summary_df=final_summary_df,
        locked_config=locked_config,
    )

    report_path = run_dir / "07_final_offline_report.md"

    report_path.write_text(report_text, encoding="utf-8")

    finalization_summary = {
        "run_dir": str(run_dir),
        "final_summary_file": str(final_summary_path),
        "final_report_file": str(report_path),
        "final_locked_config_file": str(locked_config_path),
        "realtime_candidate_config_file": str(realtime_config_path),
        "main_realtime_candidate": {
            "method": MAIN_REALTIME_KEY[0],
            "config_id": MAIN_REALTIME_KEY[1],
            "signal_mode": MAIN_REALTIME_KEY[2],
        },
    }

    write_json_file(
        metadata_dir / "finalization_summary.json",
        finalization_summary,
    )

    _append_finalization_log(run_dir, f"Final summary written: {final_summary_path}")
    _append_finalization_log(run_dir, f"Final report written: {report_path}")
    _append_finalization_log(run_dir, f"Final locked config written: {locked_config_path}")
    _append_finalization_log(run_dir, f"Realtime candidate config written: {realtime_config_path}")
    _append_finalization_log(run_dir, "Final offline consolidation completed.")

    return finalization_summary