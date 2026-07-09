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
    load_yaml_file,
    resolve_project_path,
    write_json_file,
)
from src.preprocessing.spatial_filter import SpatialRoiConfig
from src.trajectory.trajectory_builder import TrajectoryConfig


def _append_test_log(run_dir: Path, message: str) -> None:
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "run_log.txt"

    with log_path.open("a", encoding="utf-8") as file:
        file.write(f"{message}\n")


def _load_paths_config(project_root: Path) -> dict:
    local_path = project_root / "configs" / "paths.local.yaml"
    example_path = project_root / "configs" / "paths.example.yaml"

    if local_path.exists():
        return load_yaml_file(local_path)

    if example_path.exists():
        return load_yaml_file(example_path)

    raise FileNotFoundError(
        "Could not find configs/paths.local.yaml or configs/paths.example.yaml"
    )


def _load_manifest_with_split(project_root: Path) -> pd.DataFrame:
    paths_config = _load_paths_config(project_root)

    metadata_root = resolve_project_path(
        project_root,
        paths_config.get("metadata_root", "data/metadata"),
    )

    manifest_path = metadata_root / "trial_reference_manifest.csv"
    split_path = metadata_root / "split_definition.csv"

    manifest_df = load_trial_manifest(manifest_path)
    split_df = load_split_definition(split_path)

    return attach_split_to_manifest(manifest_df, split_df)


def _build_runtime_config(project_root: Path) -> FullPipelineRuntimeConfig:
    roi_config_dict = load_yaml_file(
        project_root / "configs" / "spatial_filter.yaml"
    )
    gait_config_dict = load_yaml_file(
        project_root / "configs" / "gait_extraction.yaml"
    )
    signal_modes_dict = load_yaml_file(
        project_root / "configs" / "signal_modes.yaml"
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


def _build_preprocessing_config_lookup(project_root: Path) -> dict[tuple[str, str], object]:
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


def _load_selected_pipeline_specs(run_dir: Path) -> list[dict]:
    selected_path = run_dir / "03_selected_pipelines.csv"

    if not selected_path.exists():
        raise FileNotFoundError(
            f"Selected pipelines file not found: {selected_path}. "
            "Run select mode first."
        )

    selected_df = pd.read_csv(selected_path)

    required_columns = [
        "run_id",
        "selection_scope",
        "method",
        "config_id",
        "signal_mode",
        "selected_from_split",
    ]

    missing_columns = [
        col for col in required_columns if col not in selected_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required column(s) in selected pipelines file: {missing_columns}"
        )

    if len(selected_df) == 0:
        raise ValueError("03_selected_pipelines.csv is empty.")

    selected_from_values = set(selected_df["selected_from_split"].astype(str).tolist())

    if selected_from_values != {"calibration"}:
        raise ValueError(
            "Selected pipelines must be selected from calibration only. "
            f"Found: {selected_from_values}"
        )

    specs = []

    for _, row in selected_df.iterrows():
        specs.append(
            {
                "run_id": str(row["run_id"]),
                "selection_scope": str(row["selection_scope"]),
                "method": str(row["method"]),
                "config_id": str(row["config_id"]),
                "signal_mode": str(row["signal_mode"]),
            }
        )

    return specs


def _build_selected_pipeline_configs(
    project_root: Path,
    selected_specs: list[dict],
) -> list[dict]:
    preprocessing_lookup = _build_preprocessing_config_lookup(project_root)

    selected_configs = []

    for spec in selected_specs:
        key = (spec["method"], spec["config_id"])

        if key not in preprocessing_lookup:
            raise ValueError(
                "Selected preprocessing config not found in config grid: "
                f"{key}"
            )

        selected_configs.append(
            {
                "selection_scope": spec["selection_scope"],
                "preprocessing_config": preprocessing_lookup[key],
                "signal_mode": spec["signal_mode"],
            }
        )

    return selected_configs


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

            "selection_note": "locked_test_from_03_selected_pipelines",
        }

        records.append(record)

    return records


def run_locked_test(run_dir: str | Path, project_root: str | Path | None = None) -> dict:
    """
    Run Phase 8 locked test.

    Scope:
    - Reads selected pipelines from 03_selected_pipelines.csv
    - Uses split = test
    - Uses path_group = primary
    - Runs only selected pipelines
    - Does not tune or select new pipelines
    """
    run_dir = Path(run_dir)

    if project_root is None:
        project_root = Path.cwd()
    else:
        project_root = Path(project_root)

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    selected_specs = _load_selected_pipeline_specs(run_dir)

    selected_run_ids = sorted(set(spec["run_id"] for spec in selected_specs))

    if len(selected_run_ids) != 1:
        raise ValueError(
            f"Selected pipelines contain multiple run_id values: {selected_run_ids}"
        )

    run_id = selected_run_ids[0]

    _append_test_log(run_dir, "Locked test run started.")
    _append_test_log(run_dir, f"Using selected pipelines from: {run_dir / '03_selected_pipelines.csv'}")

    manifest_with_split_df = _load_manifest_with_split(project_root)

    test_df = manifest_with_split_df.loc[
        (manifest_with_split_df["split"] == "test")
        & (manifest_with_split_df["path_group"] == "primary")
    ].copy()

    test_df = test_df.sort_values(
        ["subject_id", "eval_no", "trial_id"]
    ).reset_index(drop=True)

    if len(test_df) == 0:
        raise ValueError("No test trials found for split='test' and path_group='primary'.")

    runtime_config = _build_runtime_config(project_root)
    selected_pipeline_configs = _build_selected_pipeline_configs(
        project_root=project_root,
        selected_specs=selected_specs,
    )

    total_tasks = len(test_df) * len(selected_pipeline_configs)

    _append_test_log(run_dir, f"Test trials: {len(test_df)}")
    _append_test_log(run_dir, f"Selected pipelines: {len(selected_pipeline_configs)}")
    _append_test_log(run_dir, f"Total locked test tasks: {total_tasks}")

    main_records: list[dict] = []
    diagnostic_records: list[dict] = []

    task_counter = 0

    with tqdm(
        total=total_tasks,
        desc="Running locked test pipelines",
        unit="task",
    ) as pbar:
        for row in test_df.itertuples(index=False):
            for selected_config in selected_pipeline_configs:
                preprocessing_config = selected_config["preprocessing_config"]
                signal_mode = selected_config["signal_mode"]

                main_record, diagnostic_record = run_single_trial_pipeline(
                    run_id=run_id,
                    row=row,
                    preprocessing_config=preprocessing_config,
                    signal_mode=signal_mode,
                    runtime_config=runtime_config,
                )

                main_records.append(main_record)
                diagnostic_records.append(diagnostic_record)

                task_counter += 1

                if task_counter % 100 == 0:
                    _append_test_log(
                        run_dir,
                        f"Locked test progress: {task_counter}/{total_tasks}",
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

    main_output_path = run_dir / "04_test_trial_results.csv"

    main_df = write_records_csv(
        records=main_records,
        output_path=main_output_path,
        columns=MAIN_TRIAL_RESULTS_COLUMNS,
    )

    diagnostics_dir = run_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    diagnostic_output_path = diagnostics_dir / "test_pipeline_diagnostics.csv"

    diagnostics_df = write_records_csv(
        records=diagnostic_records,
        output_path=diagnostic_output_path,
        columns=CALIBRATION_PIPELINE_DIAGNOSTIC_COLUMNS,
    )

    summary_records = _build_pipeline_summary(
        run_id=run_id,
        split_name="test",
        main_df=main_df,
        diagnostics_df=diagnostics_df,
    )

    summary_output_path = run_dir / "05_test_pipeline_summary.csv"

    summary_df = write_records_csv(
        records=summary_records,
        output_path=summary_output_path,
        columns=PIPELINE_SUMMARY_COLUMNS,
    )

    status_counts = {
        str(k): int(v)
        for k, v in main_df["status"].value_counts().to_dict().items()
    }

    metadata_dir = run_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)

    test_summary = {
        "run_id": run_id,
        "split": "test",
        "path_group": "primary",
        "n_trials": int(len(test_df)),
        "n_selected_pipelines": int(len(selected_pipeline_configs)),
        "n_total_tasks": int(total_tasks),
        "status_counts": status_counts,
        "selected_pipelines_file": str(run_dir / "03_selected_pipelines.csv"),
        "test_trial_results_file": str(main_output_path),
        "test_pipeline_summary_file": str(summary_output_path),
        "diagnostics_file": str(diagnostic_output_path),
        "selected_pipelines": [
            {
                "selection_scope": item["selection_scope"],
                "method": item["preprocessing_config"].method,
                "config_id": item["preprocessing_config"].config_id,
                "signal_mode": item["signal_mode"],
            }
            for item in selected_pipeline_configs
        ],
    }

    write_json_file(
        metadata_dir / "test_summary.json",
        test_summary,
    )

    _append_test_log(run_dir, f"Test trial results written: {main_output_path}")
    _append_test_log(run_dir, f"Test pipeline summary written: {summary_output_path}")
    _append_test_log(run_dir, f"Test diagnostics written: {diagnostic_output_path}")
    _append_test_log(run_dir, f"Locked test status counts: {status_counts}")
    _append_test_log(run_dir, "Locked test run completed.")

    return test_summary