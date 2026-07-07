from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.io.manifest_loader import load_trial_manifest, summarize_manifest
from src.io.radar_csv_loader import audit_radar_csv, load_radar_csv

from src.io.result_writer import (
    AUDIT_FILE_AVAILABILITY_COLUMNS,
    DBSCAN_AUDIT_SAMPLE_COLUMNS,
    GAIT_FEATURE_AUDIT_SAMPLE_COLUMNS,
    GAIT_SIGNAL_AUDIT_SAMPLE_COLUMNS,
    GMF_AUDIT_SAMPLE_COLUMNS,
    PREPROCESSING_GRID_AUDIT_SAMPLE_COLUMNS,
    ROI_AUDIT_SAMPLE_COLUMNS,
    TRAJECTORY_AUDIT_SAMPLE_COLUMNS,
    write_records_csv,
)
from src.io.split_loader import (
    attach_split_to_manifest,
    load_split_definition,
    summarize_split,
)
from src.pipeline.run_manager import (
    RunContext,
    append_run_log,
    load_yaml_file,
    resolve_project_path,
    write_json_file,
)
from src.pipeline.config_builder import (
    PreprocessingConfig,
    build_all_preprocessing_configs,
)
from src.preprocessing.dbscan_filter import DbscanConfig, apply_dbscan_to_trial
from src.preprocessing.gmf import GmfConfig, apply_gmf_to_trial
from src.preprocessing.spatial_filter import (
    SpatialRoiConfig,
    apply_spatial_roi_filter,
)

from src.gait.feature_extractor import extract_gait_features_from_signal
from src.gait.gait_signal import (
    GaitSignalConfig,
    build_gait_signal_from_trajectory,
)

from src.trajectory.trajectory_builder import (
    TrajectoryConfig,
    build_trajectory_from_retained_points,
)

def _load_manifest_and_split(
    context: RunContext,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load manifest and split definition, then attach split to manifest.
    """
    metadata_root = resolve_project_path(
        context.project_root,
        context.paths_config["metadata_root"],
    )

    manifest_path = metadata_root / "trial_reference_manifest.csv"
    split_path = metadata_root / "split_definition.csv"

    manifest_df = load_trial_manifest(manifest_path)
    split_df = load_split_definition(split_path)
    manifest_with_split_df = attach_split_to_manifest(manifest_df, split_df)

    summary = {
        "run_id": context.run_id,
        "manifest_path": str(manifest_path),
        "split_path": str(split_path),
        "manifest": summarize_manifest(manifest_df),
        "split": summarize_split(split_df),
        "manifest_rows_by_split": {
            str(k): int(v)
            for k, v in manifest_with_split_df["split"]
            .value_counts()
            .to_dict()
            .items()
        },
        "manifest_rows_by_split_and_path_group": {
            f"{split_name}__{path_group}": int(count)
            for (split_name, path_group), count in manifest_with_split_df.groupby(
                ["split", "path_group"]
            ).size().to_dict().items()
        },
    }

    write_json_file(
        context.metadata_dir / "manifest_split_summary.json",
        summary,
    )

    return manifest_df, split_df, manifest_with_split_df


def _run_roi_audit_sample(
    context: RunContext,
    audit_df: pd.DataFrame,
    sample_size: int = 5,
) -> Path:
    """
    Run a small ROI filtering smoke test on the first successful audited files.

    This does not modify raw dataset files.
    It only reads raw CSVs, applies ROI in memory, and writes a small diagnostic CSV.
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    success_df = audit_df.loc[audit_df["status"] == "success"].head(sample_size)

    records: list[dict] = []

    for row in success_df.itertuples(index=False):
        base_record = {
            "run_id": context.run_id,
            "trial_id": row.trial_id,
            "subject_id": row.subject_id,
            "raw_trial_no": row.raw_trial_no,
            "raw_file_path": row.raw_file_path,
        }

        try:
            raw_df = load_radar_csv(row.raw_file_path)
            roi_result = apply_spatial_roi_filter(raw_df, roi_config)

            record = {
                **base_record,
                "status": "success",
                "error_message": "",
                **asdict(roi_result.diagnostics),
            }

        except Exception as exc:
            record = {
                **base_record,
                "status": "roi_audit_failed",
                "error_message": f"{type(exc).__name__}: {exc}",
                "N_raw_total": 0,
                "N_finite_total": 0,
                "N_roi_total": 0,
                "roi_retention_ratio": pd.NA,
                "frames_total": 0,
                "frames_with_raw_points": 0,
                "frames_with_finite_points": 0,
                "frames_with_roi_points": 0,
                "roi_valid_frame_rate": pd.NA,
                "x_min_observed": pd.NA,
                "x_max_observed": pd.NA,
                "y_min_observed": pd.NA,
                "y_max_observed": pd.NA,
                "z_min_observed": pd.NA,
                "z_max_observed": pd.NA,
            }

        records.append(record)

    output_path = context.metadata_dir / "roi_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=ROI_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(context, f"ROI audit sample written: {output_path}")

    return output_path


def _build_baseline_gmf_config(context: RunContext) -> GmfConfig:
    """
    Build baseline GMF config for smoke test.

    Baseline follows the previous experiment style:
    N_min = 5
    alpha = 0.99
    """
    gmf_config_path = context.project_root / "configs" / "gmf_grid.yaml"
    gmf_config_dict = load_yaml_file(gmf_config_path)

    return GmfConfig.from_dict(
        config=gmf_config_dict,
        N_min=5,
        alpha=0.99,
    )

def _build_baseline_dbscan_config(context: RunContext) -> DbscanConfig:
    """
    Build baseline DBSCAN config for smoke test.

    Baseline:
    eps = 0.25
    min_samples = 5
    """
    dbscan_config_path = context.project_root / "configs" / "dbscan_grid.yaml"
    dbscan_config_dict = load_yaml_file(dbscan_config_path)

    return DbscanConfig.from_dict(
        config=dbscan_config_dict,
        eps=0.25,
        min_samples=5,
    )

def _build_all_preprocessing_grid_configs(context: RunContext) -> list[PreprocessingConfig]:
    """
    Build all GMF and DBSCAN preprocessing grid configs.
    """
    gmf_config_path = context.project_root / "configs" / "gmf_grid.yaml"
    dbscan_config_path = context.project_root / "configs" / "dbscan_grid.yaml"

    gmf_grid_yaml = load_yaml_file(gmf_config_path)
    dbscan_grid_yaml = load_yaml_file(dbscan_config_path)

    configs = build_all_preprocessing_configs(
        gmf_grid_yaml=gmf_grid_yaml,
        dbscan_grid_yaml=dbscan_grid_yaml,
    )

    return configs

def _build_trajectory_config(context: RunContext) -> TrajectoryConfig:
    """
    Build trajectory config from configs/gait_extraction.yaml.
    """
    gait_config_path = context.project_root / "configs" / "gait_extraction.yaml"
    gait_config_dict = load_yaml_file(gait_config_path)

    return TrajectoryConfig.from_dict(gait_config_dict)

def _build_gait_signal_config(context: RunContext) -> GaitSignalConfig:
    """
    Build gait signal config from:
    - configs/gait_extraction.yaml
    - configs/signal_modes.yaml
    """
    gait_config_path = context.project_root / "configs" / "gait_extraction.yaml"
    signal_modes_path = context.project_root / "configs" / "signal_modes.yaml"

    gait_config_dict = load_yaml_file(gait_config_path)
    signal_modes_dict = load_yaml_file(signal_modes_path)

    return GaitSignalConfig.from_dict(
        gait_config=gait_config_dict,
        signal_modes_config=signal_modes_dict,
    )

def _make_trajectory_failure_record(
    context: RunContext,
    row,
    method: str,
    config_id: str,
    trajectory_config: TrajectoryConfig,
    exc: Exception,
) -> dict:
    """
    Build trajectory audit failure record.
    """
    return {
        "run_id": context.run_id,
        "trial_id": row.trial_id,
        "subject_id": row.subject_id,
        "raw_trial_no": row.raw_trial_no,
        "raw_file_path": row.raw_file_path,

        "method": method,
        "config_id": config_id,

        "centroid_method": trajectory_config.centroid_method,
        "miss_fill_max": trajectory_config.miss_fill_max,
        "miss_break_min": trajectory_config.miss_break_min,

        "status": "trajectory_failed",
        "error_message": f"{type(exc).__name__}: {exc}",

        "frames_total": 0,
        "frames_with_centroid": 0,
        "frames_interpolated": 0,
        "frames_valid_after_gap_handling": 0,

        "n_segments": 0,
        "valid_duration_s": pd.NA,

        "dt_median_s": pd.NA,
        "dt_iqr_s": pd.NA,

        "leading_invalid_frames": 0,
        "trailing_invalid_frames": 0,
        "mid_gap_frames": 0,
        "mid_gap_ratio": pd.NA,

        "segment_duration_mean_s": pd.NA,
        "segment_duration_max_s": pd.NA,
    }

def _make_gait_signal_failure_record(
    context: RunContext,
    row,
    method: str,
    config_id: str,
    signal_mode: str,
    gait_signal_config: GaitSignalConfig,
    exc: Exception,
) -> dict:
    """
    Build gait signal audit failure record.
    """
    return {
        "run_id": context.run_id,
        "trial_id": row.trial_id,
        "subject_id": row.subject_id,
        "raw_trial_no": row.raw_trial_no,
        "raw_file_path": row.raw_file_path,

        "method": method,
        "config_id": config_id,
        "signal_mode": signal_mode,

        "status": "gait_signal_failed",
        "error_message": f"{type(exc).__name__}: {exc}",

        "t_step_min_sec": gait_signal_config.t_step_min_sec,
        "prominence_iqr_factor": gait_signal_config.prominence_iqr_factor,

        "n_segments": 0,
        "n_segments_processed": 0,
        "n_valid_signal_samples": 0,

        "dt_median_s": pd.NA,
        "eps_move": pd.NA,

        "v_parallel_mean": pd.NA,
        "v_parallel_time_weighted": pd.NA,
        "v_xy_magnitude_mean": pd.NA,
        "v_xyz_magnitude_mean": pd.NA,

        "v_sig_mean": pd.NA,
        "v_sig_median": pd.NA,
        "v_sig_iqr": pd.NA,

        "prominence_threshold_mean": pd.NA,
        "min_peak_distance_samples_mean": pd.NA,

        "n_peak_candidates": 0,
        "n_detected_steps_total": 0,
    }

def _compute_error_pair(estimated_value, reference_value) -> tuple:
    """
    Compute signed error and absolute error.

    Returns pd.NA when either value is not finite.
    """
    try:
        estimated_float = float(estimated_value)
        reference_float = float(reference_value)
    except Exception:
        return pd.NA, pd.NA

    if not pd.notna(estimated_float) or not pd.notna(reference_float):
        return pd.NA, pd.NA

    if not pd.Series([estimated_float, reference_float]).map(pd.notna).all():
        return pd.NA, pd.NA

    error = estimated_float - reference_float
    abs_error = abs(error)

    return error, abs_error

def _make_gait_feature_failure_record(
    context: RunContext,
    row,
    method: str,
    config_id: str,
    signal_mode: str,
    exc: Exception,
) -> dict:
    """
    Build gait feature audit failure record.
    """
    ref_step_count = int(row.manual_step_count)
    ref_walking_speed_mps = float(row.ref_walking_speed_mps)
    ref_mean_step_length_m = float(row.ref_mean_step_length_m)

    return {
        "run_id": context.run_id,
        "trial_id": row.trial_id,
        "subject_id": row.subject_id,
        "raw_trial_no": row.raw_trial_no,
        "raw_file_path": row.raw_file_path,

        "path_group": row.path_group,
        "path_name": row.path_name,
        "speed_label": row.speed_label,

        "method": method,
        "config_id": config_id,
        "signal_mode": signal_mode,

        "status": "gait_feature_failed",
        "error_message": f"{type(exc).__name__}: {exc}",

        "estimated_step_count": pd.NA,
        "ref_step_count": ref_step_count,
        "step_count_error": pd.NA,
        "step_count_abs_error": pd.NA,

        "estimated_walking_speed_mps": pd.NA,
        "ref_walking_speed_mps": ref_walking_speed_mps,
        "walking_speed_error_mps": pd.NA,
        "walking_speed_abs_error_mps": pd.NA,

        "estimated_mean_step_length_m": pd.NA,
        "ref_mean_step_length_m": ref_mean_step_length_m,
        "mean_step_length_error_m": pd.NA,
        "mean_step_length_abs_error_m": pd.NA,

        "n_segments": 0,
        "n_detected_steps_total": 0,
        "n_step_intervals_total": 0,
        "valid_duration_s": pd.NA,
    }

def _get_success_manifest_sample(
    manifest_with_split_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    sample_size: int,
) -> pd.DataFrame:
    """
    Get manifest rows corresponding to the first successful audited files.

    This keeps the same sample ordering used by previous audit samples.
    """
    success_order_df = audit_df.loc[
        audit_df["status"] == "success",
        ["trial_id"],
    ].head(sample_size).copy()

    success_order_df["_sample_order"] = range(len(success_order_df))

    sample_df = success_order_df.merge(
        manifest_with_split_df,
        on="trial_id",
        how="left",
    )

    sample_df = sample_df.sort_values("_sample_order").drop(
        columns=["_sample_order"]
    )

    return sample_df

def _make_preprocessing_grid_record(
    context: RunContext,
    row,
    preprocessing_config: PreprocessingConfig,
    roi_df: pd.DataFrame,
) -> dict:
    """
    Apply one preprocessing config to one ROI-filtered trial and return
    one unified diagnostic record.
    """
    base_record = {
        "run_id": context.run_id,
        "trial_id": row.trial_id,
        "subject_id": row.subject_id,
        "raw_trial_no": row.raw_trial_no,
        "raw_file_path": row.raw_file_path,
        "method": preprocessing_config.method,
        "config_id": preprocessing_config.config_id,
    }

    try:
        if preprocessing_config.method == "GMF":
            if preprocessing_config.gmf_config is None:
                raise ValueError("Missing GMF config.")

            gmf_result = apply_gmf_to_trial(
                roi_df=roi_df,
                config=preprocessing_config.gmf_config,
            )

            diag = gmf_result.diagnostics

            return {
                **base_record,

                "gmf_N_min": diag.gmf_N_min,
                "gmf_alpha": diag.gmf_alpha,
                "gmf_chi2_threshold": diag.gmf_chi2_threshold,

                "dbscan_eps": pd.NA,
                "dbscan_min_samples": pd.NA,

                "status": "success",
                "error_message": "",

                "frames_total": diag.frames_total,
                "frames_roi_valid": diag.frames_roi_valid,
                "frames_method_valid": diag.frames_gmf_valid,

                "N_roi_total": diag.N_roi_total,
                "N_retained_total": diag.N_retained_total,

                "retained_point_ratio_mean": diag.retained_point_ratio_mean,
                "retained_point_ratio_median": diag.retained_point_ratio_median,

                "dmu_med": diag.dmu_med,
                "dmu_p95": diag.dmu_p95,

                "gmf_conf_mean": diag.gmf_conf_mean,
                "gmf_conf_median": diag.gmf_conf_median,

                "noise_ratio_mean": pd.NA,
                "noise_ratio_median": pd.NA,
                "n_clusters_mean": pd.NA,
                "n_clusters_median": pd.NA,
                "dbscan_selected_cluster_size_mean": pd.NA,
            }

        if preprocessing_config.method == "DBSCAN":
            if preprocessing_config.dbscan_config is None:
                raise ValueError("Missing DBSCAN config.")

            dbscan_result = apply_dbscan_to_trial(
                roi_df=roi_df,
                config=preprocessing_config.dbscan_config,
            )

            diag = dbscan_result.diagnostics

            return {
                **base_record,

                "gmf_N_min": pd.NA,
                "gmf_alpha": pd.NA,
                "gmf_chi2_threshold": pd.NA,

                "dbscan_eps": diag.dbscan_eps,
                "dbscan_min_samples": diag.dbscan_min_samples,

                "status": "success",
                "error_message": "",

                "frames_total": diag.frames_total,
                "frames_roi_valid": diag.frames_roi_valid,
                "frames_method_valid": diag.frames_dbscan_valid,

                "N_roi_total": diag.N_roi_total,
                "N_retained_total": diag.N_retained_total,

                "retained_point_ratio_mean": diag.retained_point_ratio_mean,
                "retained_point_ratio_median": diag.retained_point_ratio_median,

                "dmu_med": diag.dmu_med,
                "dmu_p95": diag.dmu_p95,

                "gmf_conf_mean": pd.NA,
                "gmf_conf_median": pd.NA,

                "noise_ratio_mean": diag.noise_ratio_mean,
                "noise_ratio_median": diag.noise_ratio_median,
                "n_clusters_mean": diag.n_clusters_mean,
                "n_clusters_median": diag.n_clusters_median,
                "dbscan_selected_cluster_size_mean": (
                    diag.dbscan_selected_cluster_size_mean
                ),
            }

        raise ValueError(f"Unsupported method: {preprocessing_config.method}")

    except Exception as exc:
        return {
            **base_record,

            "gmf_N_min": (
                preprocessing_config.gmf_config.N_min
                if preprocessing_config.gmf_config is not None
                else pd.NA
            ),
            "gmf_alpha": (
                preprocessing_config.gmf_config.alpha
                if preprocessing_config.gmf_config is not None
                else pd.NA
            ),
            "gmf_chi2_threshold": (
                preprocessing_config.gmf_config.chi2_threshold
                if preprocessing_config.gmf_config is not None
                else pd.NA
            ),

            "dbscan_eps": (
                preprocessing_config.dbscan_config.eps
                if preprocessing_config.dbscan_config is not None
                else pd.NA
            ),
            "dbscan_min_samples": (
                preprocessing_config.dbscan_config.min_samples
                if preprocessing_config.dbscan_config is not None
                else pd.NA
            ),

            "status": "preprocessing_grid_failed",
            "error_message": f"{type(exc).__name__}: {exc}",

            "frames_total": 0,
            "frames_roi_valid": 0,
            "frames_method_valid": 0,

            "N_roi_total": 0,
            "N_retained_total": 0,

            "retained_point_ratio_mean": pd.NA,
            "retained_point_ratio_median": pd.NA,

            "dmu_med": pd.NA,
            "dmu_p95": pd.NA,

            "gmf_conf_mean": pd.NA,
            "gmf_conf_median": pd.NA,

            "noise_ratio_mean": pd.NA,
            "noise_ratio_median": pd.NA,
            "n_clusters_mean": pd.NA,
            "n_clusters_median": pd.NA,
            "dbscan_selected_cluster_size_mean": pd.NA,
        }

def _run_preprocessing_grid_audit_sample(
    context: RunContext,
    audit_df: pd.DataFrame,
    sample_size: int = 2,
) -> Path:
    """
    Run all preprocessing grid configs on a small sample of successful files.

    Expected rows:
    sample_size × 18 preprocessing configs

    With sample_size=2:
    2 trials × 18 configs = 36 rows
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    preprocessing_configs = _build_all_preprocessing_grid_configs(context)

    success_df = audit_df.loc[audit_df["status"] == "success"].head(sample_size)

    records: list[dict] = []

    for row in success_df.itertuples(index=False):
        raw_df = load_radar_csv(row.raw_file_path)
        roi_result = apply_spatial_roi_filter(raw_df, roi_config)

        for preprocessing_config in preprocessing_configs:
            record = _make_preprocessing_grid_record(
                context=context,
                row=row,
                preprocessing_config=preprocessing_config,
                roi_df=roi_result.roi_df,
            )
            records.append(record)

    output_path = context.metadata_dir / "preprocessing_grid_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=PREPROCESSING_GRID_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(
        context,
        (
            f"Preprocessing grid audit sample written: {output_path} "
            f"({len(records)} rows)."
        ),
    )

    return output_path

def _run_trajectory_audit_sample(
    context: RunContext,
    audit_df: pd.DataFrame,
    sample_size: int = 5,
) -> Path:
    """
    Run trajectory construction smoke test on baseline GMF and DBSCAN.

    Expected rows:
    sample_size × 2 baseline methods

    With sample_size=5:
    5 trials × 2 methods = 10 rows
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    gmf_config = _build_baseline_gmf_config(context)
    dbscan_config = _build_baseline_dbscan_config(context)
    trajectory_config = _build_trajectory_config(context)

    success_df = audit_df.loc[audit_df["status"] == "success"].head(sample_size)

    records: list[dict] = []

    for row in success_df.itertuples(index=False):
        raw_df = load_radar_csv(row.raw_file_path)
        roi_result = apply_spatial_roi_filter(raw_df, roi_config)

        # Baseline GMF trajectory
        try:
            gmf_result = apply_gmf_to_trial(
                roi_df=roi_result.roi_df,
                config=gmf_config,
            )

            trajectory_result = build_trajectory_from_retained_points(
                raw_df=raw_df,
                retained_df=gmf_result.retained_df,
                config=trajectory_config,
            )

            records.append(
                {
                    "run_id": context.run_id,
                    "trial_id": row.trial_id,
                    "subject_id": row.subject_id,
                    "raw_trial_no": row.raw_trial_no,
                    "raw_file_path": row.raw_file_path,

                    "method": "GMF",
                    "config_id": gmf_config.config_id,

                    "status": "success",
                    "error_message": "",

                    **asdict(trajectory_result.diagnostics),
                }
            )

        except Exception as exc:
            records.append(
                _make_trajectory_failure_record(
                    context=context,
                    row=row,
                    method="GMF",
                    config_id=gmf_config.config_id,
                    trajectory_config=trajectory_config,
                    exc=exc,
                )
            )

        # Baseline DBSCAN trajectory
        try:
            dbscan_result = apply_dbscan_to_trial(
                roi_df=roi_result.roi_df,
                config=dbscan_config,
            )

            trajectory_result = build_trajectory_from_retained_points(
                raw_df=raw_df,
                retained_df=dbscan_result.retained_df,
                config=trajectory_config,
            )

            records.append(
                {
                    "run_id": context.run_id,
                    "trial_id": row.trial_id,
                    "subject_id": row.subject_id,
                    "raw_trial_no": row.raw_trial_no,
                    "raw_file_path": row.raw_file_path,

                    "method": "DBSCAN",
                    "config_id": dbscan_config.config_id,

                    "status": "success",
                    "error_message": "",

                    **asdict(trajectory_result.diagnostics),
                }
            )

        except Exception as exc:
            records.append(
                _make_trajectory_failure_record(
                    context=context,
                    row=row,
                    method="DBSCAN",
                    config_id=dbscan_config.config_id,
                    trajectory_config=trajectory_config,
                    exc=exc,
                )
            )

    output_path = context.metadata_dir / "trajectory_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=TRAJECTORY_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(
        context,
        (
            f"Trajectory audit sample written: {output_path} "
            f"({len(records)} rows)."
        ),
    )

    return output_path

def _run_gait_signal_audit_sample(
    context: RunContext,
    audit_df: pd.DataFrame,
    sample_size: int = 5,
) -> Path:
    """
    Run gait signal and step detection smoke test.

    Expected rows:
    sample_size × 2 baseline methods × 2 signal modes

    With sample_size=5:
    5 trials × 2 methods × 2 signal modes = 20 rows
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    gmf_config = _build_baseline_gmf_config(context)
    dbscan_config = _build_baseline_dbscan_config(context)

    trajectory_config = _build_trajectory_config(context)
    gait_signal_config = _build_gait_signal_config(context)

    success_df = audit_df.loc[audit_df["status"] == "success"].head(sample_size)

    records: list[dict] = []

    for row in success_df.itertuples(index=False):
        raw_df = load_radar_csv(row.raw_file_path)
        roi_result = apply_spatial_roi_filter(raw_df, roi_config)

        method_inputs = []

        # Baseline GMF retained points
        try:
            gmf_result = apply_gmf_to_trial(
                roi_df=roi_result.roi_df,
                config=gmf_config,
            )

            gmf_trajectory = build_trajectory_from_retained_points(
                raw_df=raw_df,
                retained_df=gmf_result.retained_df,
                config=trajectory_config,
            )

            method_inputs.append(
                {
                    "method": "GMF",
                    "config_id": gmf_config.config_id,
                    "trajectory_df": gmf_trajectory.trajectory_df,
                }
            )

        except Exception as exc:
            for signal_mode in gait_signal_config.signal_modes:
                records.append(
                    _make_gait_signal_failure_record(
                        context=context,
                        row=row,
                        method="GMF",
                        config_id=gmf_config.config_id,
                        signal_mode=signal_mode,
                        gait_signal_config=gait_signal_config,
                        exc=exc,
                    )
                )

        # Baseline DBSCAN retained points
        try:
            dbscan_result = apply_dbscan_to_trial(
                roi_df=roi_result.roi_df,
                config=dbscan_config,
            )

            dbscan_trajectory = build_trajectory_from_retained_points(
                raw_df=raw_df,
                retained_df=dbscan_result.retained_df,
                config=trajectory_config,
            )

            method_inputs.append(
                {
                    "method": "DBSCAN",
                    "config_id": dbscan_config.config_id,
                    "trajectory_df": dbscan_trajectory.trajectory_df,
                }
            )

        except Exception as exc:
            for signal_mode in gait_signal_config.signal_modes:
                records.append(
                    _make_gait_signal_failure_record(
                        context=context,
                        row=row,
                        method="DBSCAN",
                        config_id=dbscan_config.config_id,
                        signal_mode=signal_mode,
                        gait_signal_config=gait_signal_config,
                        exc=exc,
                    )
                )

        for method_input in method_inputs:
            for signal_mode in gait_signal_config.signal_modes:
                try:
                    gait_signal_result = build_gait_signal_from_trajectory(
                        trajectory_df=method_input["trajectory_df"],
                        signal_mode=signal_mode,
                        config=gait_signal_config,
                    )

                    records.append(
                        {
                            "run_id": context.run_id,
                            "trial_id": row.trial_id,
                            "subject_id": row.subject_id,
                            "raw_trial_no": row.raw_trial_no,
                            "raw_file_path": row.raw_file_path,

                            "method": method_input["method"],
                            "config_id": method_input["config_id"],
                            "signal_mode": signal_mode,

                            "status": "success",
                            "error_message": "",

                            **asdict(gait_signal_result.diagnostics),
                        }
                    )

                except Exception as exc:
                    records.append(
                        _make_gait_signal_failure_record(
                            context=context,
                            row=row,
                            method=method_input["method"],
                            config_id=method_input["config_id"],
                            signal_mode=signal_mode,
                            gait_signal_config=gait_signal_config,
                            exc=exc,
                        )
                    )

    output_path = context.metadata_dir / "gait_signal_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=GAIT_SIGNAL_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(
        context,
        (
            f"Gait signal audit sample written: {output_path} "
            f"({len(records)} rows)."
        ),
    )

    return output_path

def _run_gait_feature_audit_sample(
    context: RunContext,
    manifest_with_split_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    sample_size: int = 5,
) -> Path:
    """
    Run trial-level gait feature extraction smoke test.

    Expected rows:
    sample_size × 2 baseline methods × 2 signal modes

    With sample_size=5:
    5 trials × 2 methods × 2 signal modes = 20 rows
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    gmf_config = _build_baseline_gmf_config(context)
    dbscan_config = _build_baseline_dbscan_config(context)

    trajectory_config = _build_trajectory_config(context)
    gait_signal_config = _build_gait_signal_config(context)

    sample_df = _get_success_manifest_sample(
        manifest_with_split_df=manifest_with_split_df,
        audit_df=audit_df,
        sample_size=sample_size,
    )

    records: list[dict] = []

    for row in sample_df.itertuples(index=False):
        raw_df = load_radar_csv(row.raw_file_path)
        roi_result = apply_spatial_roi_filter(raw_df, roi_config)

        method_inputs = []

        # Baseline GMF
        try:
            gmf_result = apply_gmf_to_trial(
                roi_df=roi_result.roi_df,
                config=gmf_config,
            )

            gmf_trajectory = build_trajectory_from_retained_points(
                raw_df=raw_df,
                retained_df=gmf_result.retained_df,
                config=trajectory_config,
            )

            method_inputs.append(
                {
                    "method": "GMF",
                    "config_id": gmf_config.config_id,
                    "trajectory_df": gmf_trajectory.trajectory_df,
                }
            )

        except Exception as exc:
            for signal_mode in gait_signal_config.signal_modes:
                records.append(
                    _make_gait_feature_failure_record(
                        context=context,
                        row=row,
                        method="GMF",
                        config_id=gmf_config.config_id,
                        signal_mode=signal_mode,
                        exc=exc,
                    )
                )

        # Baseline DBSCAN
        try:
            dbscan_result = apply_dbscan_to_trial(
                roi_df=roi_result.roi_df,
                config=dbscan_config,
            )

            dbscan_trajectory = build_trajectory_from_retained_points(
                raw_df=raw_df,
                retained_df=dbscan_result.retained_df,
                config=trajectory_config,
            )

            method_inputs.append(
                {
                    "method": "DBSCAN",
                    "config_id": dbscan_config.config_id,
                    "trajectory_df": dbscan_trajectory.trajectory_df,
                }
            )

        except Exception as exc:
            for signal_mode in gait_signal_config.signal_modes:
                records.append(
                    _make_gait_feature_failure_record(
                        context=context,
                        row=row,
                        method="DBSCAN",
                        config_id=dbscan_config.config_id,
                        signal_mode=signal_mode,
                        exc=exc,
                    )
                )

        ref_step_count = int(row.manual_step_count)
        ref_walking_speed_mps = float(row.ref_walking_speed_mps)
        ref_mean_step_length_m = float(row.ref_mean_step_length_m)

        for method_input in method_inputs:
            for signal_mode in gait_signal_config.signal_modes:
                try:
                    gait_signal_result = build_gait_signal_from_trajectory(
                        trajectory_df=method_input["trajectory_df"],
                        signal_mode=signal_mode,
                        config=gait_signal_config,
                    )

                    gait_feature_result = extract_gait_features_from_signal(
                        trajectory_df=method_input["trajectory_df"],
                        gait_signal_result=gait_signal_result,
                    )

                    estimate = gait_feature_result.estimate

                    step_count_error, step_count_abs_error = _compute_error_pair(
                        estimate.estimated_step_count,
                        ref_step_count,
                    )

                    walking_speed_error_mps, walking_speed_abs_error_mps = (
                        _compute_error_pair(
                            estimate.estimated_walking_speed_mps,
                            ref_walking_speed_mps,
                        )
                    )

                    mean_step_length_error_m, mean_step_length_abs_error_m = (
                        _compute_error_pair(
                            estimate.estimated_mean_step_length_m,
                            ref_mean_step_length_m,
                        )
                    )

                    records.append(
                        {
                            "run_id": context.run_id,
                            "trial_id": row.trial_id,
                            "subject_id": row.subject_id,
                            "raw_trial_no": row.raw_trial_no,
                            "raw_file_path": row.raw_file_path,

                            "path_group": row.path_group,
                            "path_name": row.path_name,
                            "speed_label": row.speed_label,

                            "method": method_input["method"],
                            "config_id": method_input["config_id"],
                            "signal_mode": signal_mode,

                            "status": estimate.status,
                            "error_message": estimate.error_message,

                            "estimated_step_count": estimate.estimated_step_count,
                            "ref_step_count": ref_step_count,
                            "step_count_error": step_count_error,
                            "step_count_abs_error": step_count_abs_error,

                            "estimated_walking_speed_mps": (
                                estimate.estimated_walking_speed_mps
                            ),
                            "ref_walking_speed_mps": ref_walking_speed_mps,
                            "walking_speed_error_mps": walking_speed_error_mps,
                            "walking_speed_abs_error_mps": walking_speed_abs_error_mps,

                            "estimated_mean_step_length_m": (
                                estimate.estimated_mean_step_length_m
                            ),
                            "ref_mean_step_length_m": ref_mean_step_length_m,
                            "mean_step_length_error_m": mean_step_length_error_m,
                            "mean_step_length_abs_error_m": (
                                mean_step_length_abs_error_m
                            ),

                            "n_segments": estimate.n_segments,
                            "n_detected_steps_total": (
                                estimate.n_detected_steps_total
                            ),
                            "n_step_intervals_total": (
                                estimate.n_step_intervals_total
                            ),
                            "valid_duration_s": estimate.valid_duration_s,
                        }
                    )

                except Exception as exc:
                    records.append(
                        _make_gait_feature_failure_record(
                            context=context,
                            row=row,
                            method=method_input["method"],
                            config_id=method_input["config_id"],
                            signal_mode=signal_mode,
                            exc=exc,
                        )
                    )

    output_path = context.metadata_dir / "gait_feature_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=GAIT_FEATURE_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(
        context,
        (
            f"Gait feature audit sample written: {output_path} "
            f"({len(records)} rows)."
        ),
    )

    return output_path

def _run_gmf_audit_sample(
    context: RunContext,
    audit_df: pd.DataFrame,
    sample_size: int = 5,
) -> Path:
    """
    Run GMF smoke test on the first successful audited files.

    This test verifies:
    raw CSV -> ROI -> GMF inliers

    It does not compute trajectory or gait features.
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    gmf_config = _build_baseline_gmf_config(context)

    success_df = audit_df.loc[audit_df["status"] == "success"].head(sample_size)

    records: list[dict] = []

    for row in success_df.itertuples(index=False):
        base_record = {
            "run_id": context.run_id,
            "trial_id": row.trial_id,
            "subject_id": row.subject_id,
            "raw_trial_no": row.raw_trial_no,
            "raw_file_path": row.raw_file_path,
            "method": "GMF",
            "config_id": gmf_config.config_id,
            "gmf_N_min": gmf_config.N_min,
            "gmf_alpha": gmf_config.alpha,
            "gmf_chi2_threshold": gmf_config.chi2_threshold,
        }

        try:
            raw_df = load_radar_csv(row.raw_file_path)
            roi_result = apply_spatial_roi_filter(raw_df, roi_config)
            gmf_result = apply_gmf_to_trial(
                roi_df=roi_result.roi_df,
                config=gmf_config,
            )

            record = {
                **base_record,
                "status": "success",
                "error_message": "",
                **asdict(gmf_result.diagnostics),
            }

        except Exception as exc:
            record = {
                **base_record,
                "status": "gmf_audit_failed",
                "error_message": f"{type(exc).__name__}: {exc}",
                "frames_total": 0,
                "frames_roi_valid": 0,
                "frames_gmf_valid": 0,
                "N_roi_total": 0,
                "N_retained_total": 0,
                "retained_point_ratio_mean": pd.NA,
                "retained_point_ratio_median": pd.NA,
                "gmf_conf_mean": pd.NA,
                "gmf_conf_median": pd.NA,
                "dmu_med": pd.NA,
                "dmu_p95": pd.NA,
            }

        records.append(record)

    output_path = context.metadata_dir / "gmf_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=GMF_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(context, f"GMF audit sample written: {output_path}")

    return output_path

def _run_dbscan_audit_sample(
    context: RunContext,
    audit_df: pd.DataFrame,
    sample_size: int = 5,
) -> Path:
    """
    Run DBSCAN smoke test on the first successful audited files.

    This test verifies:
    raw CSV -> ROI -> DBSCAN selected cluster

    It does not compute trajectory or gait features.
    """
    roi_config_path = context.project_root / "configs" / "spatial_filter.yaml"
    roi_config_dict = load_yaml_file(roi_config_path)
    roi_config = SpatialRoiConfig.from_dict(roi_config_dict)

    dbscan_config = _build_baseline_dbscan_config(context)

    success_df = audit_df.loc[audit_df["status"] == "success"].head(sample_size)

    records: list[dict] = []

    for row in success_df.itertuples(index=False):
        base_record = {
            "run_id": context.run_id,
            "trial_id": row.trial_id,
            "subject_id": row.subject_id,
            "raw_trial_no": row.raw_trial_no,
            "raw_file_path": row.raw_file_path,
            "method": "DBSCAN",
            "config_id": dbscan_config.config_id,
            "dbscan_eps": dbscan_config.eps,
            "dbscan_min_samples": dbscan_config.min_samples,
        }

        try:
            raw_df = load_radar_csv(row.raw_file_path)
            roi_result = apply_spatial_roi_filter(raw_df, roi_config)
            dbscan_result = apply_dbscan_to_trial(
                roi_df=roi_result.roi_df,
                config=dbscan_config,
            )

            record = {
                **base_record,
                "status": "success",
                "error_message": "",
                **asdict(dbscan_result.diagnostics),
            }

        except Exception as exc:
            record = {
                **base_record,
                "status": "dbscan_audit_failed",
                "error_message": f"{type(exc).__name__}: {exc}",
                "frames_total": 0,
                "frames_roi_valid": 0,
                "frames_dbscan_valid": 0,
                "N_roi_total": 0,
                "N_retained_total": 0,
                "retained_point_ratio_mean": pd.NA,
                "retained_point_ratio_median": pd.NA,
                "noise_ratio_mean": pd.NA,
                "noise_ratio_median": pd.NA,
                "n_clusters_mean": pd.NA,
                "n_clusters_median": pd.NA,
                "dbscan_selected_cluster_size_mean": pd.NA,
                "dmu_med": pd.NA,
                "dmu_p95": pd.NA,
            }

        records.append(record)

    output_path = context.metadata_dir / "dbscan_audit_sample.csv"

    write_records_csv(
        records=records,
        output_path=output_path,
        columns=DBSCAN_AUDIT_SAMPLE_COLUMNS,
    )

    append_run_log(context, f"DBSCAN audit sample written: {output_path}")

    return output_path

def run_dataset_audit(context: RunContext) -> dict:
    """
    Run full dataset audit.

    Current Phase 3A scope:
    - load manifest
    - load split
    - check every raw radar CSV in manifest
    - write audit_file_availability.csv
    - write ROI audit sample
    - write GMF audit sample
    """
    append_run_log(context, "Dataset audit started.")
    append_run_log(context, "Loading manifest and split definition.")

    manifest_df, split_df, manifest_with_split_df = _load_manifest_and_split(context)

    append_run_log(context, f"Manifest loaded: {len(manifest_df)} rows.")
    append_run_log(context, f"Split definition loaded: {len(split_df)} subjects.")

    audit_records = []

    for row in tqdm(
        manifest_with_split_df.itertuples(index=False),
        total=len(manifest_with_split_df),
        desc="Auditing raw CSV files",
    ):
        record = audit_radar_csv(
            run_id=context.run_id,
            trial_id=row.trial_id,
            subject_id=row.subject_id,
            eval_no=row.eval_no,
            raw_trial_no=row.raw_trial_no,
            raw_file_path=row.raw_file_path,
        )
        audit_records.append(record)

    audit_output_path = context.metadata_dir / "audit_file_availability.csv"

    audit_df = write_records_csv(
        records=audit_records,
        output_path=audit_output_path,
        columns=AUDIT_FILE_AVAILABILITY_COLUMNS,
    )

    roi_audit_sample_path = _run_roi_audit_sample(
        context=context,
        audit_df=audit_df,
        sample_size=5,
    )

    gmf_audit_sample_path = _run_gmf_audit_sample(
        context=context,
        audit_df=audit_df,
        sample_size=5,
    )

    dbscan_audit_sample_path = _run_dbscan_audit_sample(
        context=context,
        audit_df=audit_df,
        sample_size=5,
    )

    preprocessing_grid_audit_sample_path = _run_preprocessing_grid_audit_sample(
        context=context,
        audit_df=audit_df,
        sample_size=2,
    )

    trajectory_audit_sample_path = _run_trajectory_audit_sample(
        context=context,
        audit_df=audit_df,
        sample_size=5,
    )

    gait_signal_audit_sample_path = _run_gait_signal_audit_sample(
        context=context,
        audit_df=audit_df,
        sample_size=5,
    )

    gait_feature_audit_sample_path = _run_gait_feature_audit_sample(
        context=context,
        manifest_with_split_df=manifest_with_split_df,
        audit_df=audit_df,
        sample_size=5,
    )

    status_counts = {
        str(k): int(v) for k, v in audit_df["status"].value_counts().to_dict().items()
    }

    audit_summary = {
        "run_id": context.run_id,
        "n_manifest_rows": int(len(manifest_with_split_df)),
        "n_audited_files": int(len(audit_df)),
        "status_counts": status_counts,
        "n_success": int((audit_df["status"] == "success").sum()),
        "n_failed": int((audit_df["status"] != "success").sum()),
        "audit_file": str(audit_output_path),
        "roi_audit_sample_file": str(roi_audit_sample_path),
        "gmf_audit_sample_file": str(gmf_audit_sample_path),
        "dbscan_audit_sample_file": str(dbscan_audit_sample_path),
        "preprocessing_grid_audit_sample_file": str(preprocessing_grid_audit_sample_path),
        "trajectory_audit_sample_file": str(trajectory_audit_sample_path),
        "gait_signal_audit_sample_file": str(gait_signal_audit_sample_path),
        "gait_feature_audit_sample_file": str(gait_feature_audit_sample_path),
    }

    write_json_file(
        context.metadata_dir / "audit_summary.json",
        audit_summary,
    )

    append_run_log(context, f"Audit file written: {audit_output_path}")
    append_run_log(context, f"Audit status counts: {status_counts}")
    append_run_log(context, "Dataset audit completed.")

    return audit_summary