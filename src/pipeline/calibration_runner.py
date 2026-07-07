from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.gait.gait_signal import GaitSignalConfig
from src.io.manifest_loader import load_trial_manifest
from src.io.result_writer import (
    CALIBRATION_PIPELINE_DIAGNOSTIC_COLUMNS,
    MAIN_TRIAL_RESULTS_COLUMNS,
    PIPELINE_SUMMARY_COLUMNS,
    write_records_csv,
)
from src.io.split_loader import attach_split_to_manifest, load_split_definition
from src.pipeline.config_builder import build_all_preprocessing_configs
from src.pipeline.full_pipeline import (
    FullPipelineRuntimeConfig,
    run_single_trial_pipeline,
)
from src.pipeline.run_manager import (
    RunContext,
    append_run_log,
    load_yaml_file,
    resolve_project_path,
    write_json_file,
)
from src.preprocessing.spatial_filter import SpatialRoiConfig
from src.trajectory.trajectory_builder import TrajectoryConfig


def _load_manifest_with_split(context: RunContext) -> pd.DataFrame:
    metadata_root = resolve_project_path(
        context.project_root,
        context.paths_config["metadata_root"],
    )

    manifest_path = metadata_root / "trial_reference_manifest.csv"
    split_path = metadata_root / "split_definition.csv"

    manifest_df = load_trial_manifest(manifest_path)
    split_df = load_split_definition(split_path)

    return attach_split_to_manifest(manifest_df, split_df)


def _build_runtime_config(context: RunContext) -> FullPipelineRuntimeConfig:
    roi_config_dict = load_yaml_file(
        context.project_root / "configs" / "spatial_filter.yaml"
    )
    gait_config_dict = load_yaml_file(
        context.project_root / "configs" / "gait_extraction.yaml"
    )
    signal_modes_dict = load_yaml_file(
        context.project_root / "configs" / "signal_modes.yaml"
    )

    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)
    trajectory_config = TrajectoryConfig.from_dict(gait_config_dict)
    gait_signal_config = GaitSignalConfig.from_dict(
        gait_config=gait_config_dict,
        signal_modes_config=signal_modes_dict,
    )

    return FullPipelineRuntimeConfig(
        roi_config=roi_config,
        trajectory_config=trajectory_config,
        gait_signal_config=gait_signal_config,
    )


def _build_preprocessing_configs(context: RunContext):
    gmf_grid_yaml = load_yaml_file(
        context.project_root / "configs" / "gmf_grid.yaml"
    )
    dbscan_grid_yaml = load_yaml_file(
        context.project_root / "configs" / "dbscan_grid.yaml"
    )

    return build_all_preprocessing_configs(
        gmf_grid_yaml=gmf_grid_yaml,
        dbscan_grid_yaml=dbscan_grid_yaml,
    )


def _metric_mae(series: pd.Series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return pd.NA

    return float(values.mean())


def _metric_rmse(error_series: pd.Series):
    values = pd.to_numeric(error_series, errors="coerce").dropna()

    if len(values) == 0:
        return pd.NA

    return float(np.sqrt(np.mean(np.square(values.to_numpy(dtype=float)))))


def _safe_mean(series: pd.Series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) == 0:
        return pd.NA

    return float(values.mean())


def _build_pipeline_summary(
    run_id: str,
    split_name: str,
    main_df: pd.DataFrame,
    diagnostics_df: pd.DataFrame,
) -> list[dict]:
    """
    Build pipeline summary from calibration main results and diagnostics.
    """
    keys = ["method", "config_id", "signal_mode"]

    diagnostic_group_map = {
        key: group.copy()
        for key, group in diagnostics_df.groupby(keys, dropna=False)
    }

    records: list[dict] = []

    for key, group in main_df.groupby(keys, dropna=False):
        method, config_id, signal_mode = key

        n_trials = int(len(group))
        success_group = group.loc[group["status"] == "success"].copy()

        n_success = int(len(success_group))
        n_failed = int(n_trials - n_success)
        failure_rate = float(n_failed / n_trials) if n_trials > 0 else pd.NA

        diag_group = diagnostic_group_map.get(key, pd.DataFrame())

        record = {
            "run_id": run_id,
            "split": split_name,
            "method": method,
            "config_id": config_id,
            "signal_mode": signal_mode,

            "n_trials": n_trials,
            "n_success": n_success,
            "n_failed": n_failed,
            "failure_rate": failure_rate,

            "step_count_MAE": _metric_mae(
                success_group["step_count_abs_error"]
            ),
            "step_count_RMSE": _metric_rmse(
                success_group["step_count_error"]
            ),

            "walking_speed_MAE": _metric_mae(
                success_group["walking_speed_abs_error_mps"]
            ),
            "walking_speed_RMSE": _metric_rmse(
                success_group["walking_speed_error_mps"]
            ),

            "mean_step_length_MAE": _metric_mae(
                success_group["mean_step_length_abs_error_m"]
            ),
            "mean_step_length_RMSE": _metric_rmse(
                success_group["mean_step_length_error_m"]
            ),

            "valid_frame_rate_mean": _safe_mean(
                diag_group.get("valid_frame_rate", pd.Series(dtype=float))
            ),
            "mid_gap_ratio_mean": _safe_mean(
                diag_group.get("mid_gap_ratio", pd.Series(dtype=float))
            ),
            "retained_point_ratio_mean": _safe_mean(
                diag_group.get("retained_point_ratio_mean", pd.Series(dtype=float))
            ),
            "dmu_p95_mean": _safe_mean(
                diag_group.get("dmu_p95", pd.Series(dtype=float))
            ),
            "noise_ratio_mean": _safe_mean(
                diag_group.get("noise_ratio_mean", pd.Series(dtype=float))
            ),

            "selection_note": "",
        }

        records.append(record)

    return records


def run_calibration(context: RunContext) -> dict:
    """
    Run full calibration benchmark.

    Scope:
    - split = calibration
    - path_group = primary
    - all GMF/DBSCAN preprocessing configs
    - all signal modes
    """
    append_run_log(context, "Calibration run started.")

    manifest_with_split_df = _load_manifest_with_split(context)

    calibration_df = manifest_with_split_df.loc[
        (manifest_with_split_df["split"] == "calibration")
        & (manifest_with_split_df["path_group"] == "primary")
    ].copy()

    calibration_df = calibration_df.sort_values(
        ["subject_id", "eval_no", "trial_id"]
    ).reset_index(drop=True)

    runtime_config = _build_runtime_config(context)
    preprocessing_configs = _build_preprocessing_configs(context)
    signal_modes = runtime_config.gait_signal_config.signal_modes

    total_tasks = (
        len(calibration_df)
        * len(preprocessing_configs)
        * len(signal_modes)
    )

    append_run_log(context, f"Calibration trials: {len(calibration_df)}")
    append_run_log(context, f"Preprocessing configs: {len(preprocessing_configs)}")
    append_run_log(context, f"Signal modes: {len(signal_modes)}")
    append_run_log(context, f"Total calibration tasks: {total_tasks}")

    main_records: list[dict] = []
    diagnostic_records: list[dict] = []

    task_counter = 0

    with tqdm(
        total=total_tasks,
        desc="Running calibration pipelines",
        unit="task",
    ) as pbar:
        for row in calibration_df.itertuples(index=False):
            for preprocessing_config in preprocessing_configs:
                for signal_mode in signal_modes:
                    main_record, diagnostic_record = run_single_trial_pipeline(
                        run_id=context.run_id,
                        row=row,
                        preprocessing_config=preprocessing_config,
                        signal_mode=signal_mode,
                        runtime_config=runtime_config,
                    )

                    main_records.append(main_record)
                    diagnostic_records.append(diagnostic_record)

                    task_counter += 1

                    if task_counter % 500 == 0:
                        append_run_log(
                            context,
                            f"Calibration progress: {task_counter}/{total_tasks}",
                        )

                    pbar.set_postfix(
                        {
                            "trial": str(row.trial_id),
                            "method": preprocessing_config.method,
                            "cfg": preprocessing_config.config_id,
                            "sig": signal_mode,
                        },
                        refresh=False,
                    )
                    pbar.update(1)

    main_output_path = context.run_dir / "01_main_trial_results.csv"

    main_df = write_records_csv(
        records=main_records,
        output_path=main_output_path,
        columns=MAIN_TRIAL_RESULTS_COLUMNS,
    )

    diagnostics_dir = context.run_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    diagnostic_output_path = diagnostics_dir / "calibration_pipeline_diagnostics.csv"

    diagnostics_df = write_records_csv(
        records=diagnostic_records,
        output_path=diagnostic_output_path,
        columns=CALIBRATION_PIPELINE_DIAGNOSTIC_COLUMNS,
    )

    summary_records = _build_pipeline_summary(
        run_id=context.run_id,
        split_name="calibration",
        main_df=main_df,
        diagnostics_df=diagnostics_df,
    )

    summary_output_path = context.run_dir / "02_pipeline_summary.csv"

    summary_df = write_records_csv(
        records=summary_records,
        output_path=summary_output_path,
        columns=PIPELINE_SUMMARY_COLUMNS,
    )

    status_counts = {
        str(k): int(v)
        for k, v in main_df["status"].value_counts().to_dict().items()
    }

    calibration_summary = {
        "run_id": context.run_id,
        "split": "calibration",
        "path_group": "primary",
        "n_trials": int(len(calibration_df)),
        "n_preprocessing_configs": int(len(preprocessing_configs)),
        "n_signal_modes": int(len(signal_modes)),
        "n_total_tasks": int(total_tasks),
        "status_counts": status_counts,
        "main_trial_results_file": str(main_output_path),
        "pipeline_summary_file": str(summary_output_path),
        "diagnostics_file": str(diagnostic_output_path),
    }

    write_json_file(
        context.metadata_dir / "calibration_summary.json",
        calibration_summary,
    )

    append_run_log(context, f"Main trial results written: {main_output_path}")
    append_run_log(context, f"Pipeline summary written: {summary_output_path}")
    append_run_log(context, f"Diagnostics written: {diagnostic_output_path}")
    append_run_log(context, f"Calibration status counts: {status_counts}")
    append_run_log(context, "Calibration run completed.")

    return calibration_summary