from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.io.result_writer import (
    SELECTED_PIPELINES_COLUMNS,
    write_records_csv,
)


SELECTED_PIPELINE_SPECS = [
    {
        "selection_scope": "primary_accuracy_candidate",
        "method": "GMF",
        "config_id": "GMF_N007_A0950",
        "signal_mode": "legacy_max_vparallel_vz",
        "selection_reason": (
            "Selected from calibration as the main accuracy-oriented candidate. "
            "It achieved the best step-count MAE among calibration pipelines while "
            "maintaining acceptable walking-speed and step-length errors."
        ),
    },
    {
        "selection_scope": "primary_robustness_candidate",
        "method": "GMF",
        "config_id": "GMF_N005_A0950",
        "signal_mode": "legacy_max_vparallel_vz",
        "selection_reason": (
            "Selected from calibration as the robustness-oriented GMF candidate. "
            "It achieved zero failure rate on calibration while retaining competitive "
            "step-count and mean-step-length performance."
        ),
    },
    {
        "selection_scope": "dbscan_comparator_candidate",
        "method": "DBSCAN",
        "config_id": "DBSCAN_E035_MS005",
        "signal_mode": "legacy_max_vparallel_vz",
        "selection_reason": (
            "Selected from calibration as the stable DBSCAN comparator. "
            "It represents the density-based preprocessing alternative with the most "
            "stable calibration behavior among DBSCAN candidates."
        ),
    },
]


def _append_selection_log(run_dir: Path, message: str) -> None:
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "run_log.txt"

    with log_path.open("a", encoding="utf-8") as file:
        file.write(f"{message}\n")


def _require_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required column(s) in pipeline summary: {missing}")


def run_pipeline_selection(run_dir: str | Path) -> dict:
    """
    Create 03_selected_pipelines.csv from 02_pipeline_summary.csv.

    This function does not run test data.
    It only locks selected pipelines based on calibration results.
    """
    run_dir = Path(run_dir)

    summary_path = run_dir / "02_pipeline_summary.csv"
    selected_output_path = run_dir / "03_selected_pipelines.csv"

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Pipeline summary not found: {summary_path}. "
            "Run calibration first."
        )

    summary_df = pd.read_csv(summary_path)

    required_columns = [
        "run_id",
        "split",
        "method",
        "config_id",
        "signal_mode",
        "step_count_MAE",
        "step_count_RMSE",
        "walking_speed_MAE",
        "walking_speed_RMSE",
        "mean_step_length_MAE",
        "mean_step_length_RMSE",
        "failure_rate",
        "valid_frame_rate_mean",
        "mid_gap_ratio_mean",
        "retained_point_ratio_mean",
        "dmu_p95_mean",
        "noise_ratio_mean",
    ]

    _require_columns(summary_df, required_columns)

    records: list[dict] = []

    for spec in SELECTED_PIPELINE_SPECS:
        match_df = summary_df.loc[
            (summary_df["method"] == spec["method"])
            & (summary_df["config_id"] == spec["config_id"])
            & (summary_df["signal_mode"] == spec["signal_mode"])
        ].copy()

        if len(match_df) != 1:
            raise ValueError(
                "Expected exactly one matching row for selected pipeline, "
                f"but found {len(match_df)}: {spec}"
            )

        row = match_df.iloc[0]

        record = {
            "run_id": row["run_id"],
            "selection_scope": spec["selection_scope"],
            "method": spec["method"],
            "config_id": spec["config_id"],
            "signal_mode": spec["signal_mode"],
            "selected_from_split": row["split"],
            "selection_reason": spec["selection_reason"],

            "step_count_MAE": row["step_count_MAE"],
            "step_count_RMSE": row["step_count_RMSE"],

            "walking_speed_MAE": row["walking_speed_MAE"],
            "walking_speed_RMSE": row["walking_speed_RMSE"],

            "mean_step_length_MAE": row["mean_step_length_MAE"],
            "mean_step_length_RMSE": row["mean_step_length_RMSE"],

            "failure_rate": row["failure_rate"],
            "valid_frame_rate_mean": row["valid_frame_rate_mean"],
            "mid_gap_ratio_mean": row["mid_gap_ratio_mean"],
            "retained_point_ratio_mean": row["retained_point_ratio_mean"],
            "dmu_p95_mean": row["dmu_p95_mean"],
            "noise_ratio_mean": row["noise_ratio_mean"],
        }

        records.append(record)

    selected_df = write_records_csv(
        records=records,
        output_path=selected_output_path,
        columns=SELECTED_PIPELINES_COLUMNS,
    )

    summary = {
        "run_dir": str(run_dir),
        "pipeline_summary_file": str(summary_path),
        "selected_pipelines_file": str(selected_output_path),
        "n_selected_pipelines": int(len(selected_df)),
        "selected_pipelines": [
            {
                "selection_scope": str(row["selection_scope"]),
                "method": str(row["method"]),
                "config_id": str(row["config_id"]),
                "signal_mode": str(row["signal_mode"]),
            }
            for _, row in selected_df.iterrows()
        ],
    }

    _append_selection_log(
        run_dir,
        f"Selected pipelines written: {selected_output_path}",
    )

    return summary