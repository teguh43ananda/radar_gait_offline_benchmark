from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.gait.feature_extractor import extract_gait_features_from_signal
from src.gait.gait_signal import GaitSignalConfig, build_gait_signal_from_trajectory
from src.io.radar_csv_loader import load_radar_csv
from src.pipeline.config_builder import PreprocessingConfig
from src.preprocessing.dbscan_filter import apply_dbscan_to_trial
from src.preprocessing.gmf import apply_gmf_to_trial
from src.preprocessing.spatial_filter import SpatialRoiConfig, apply_spatial_roi_filter
from src.trajectory.trajectory_builder import (
    TrajectoryConfig,
    build_trajectory_from_retained_points,
)


@dataclass(frozen=True)
class FullPipelineRuntimeConfig:
    """
    Runtime configs needed by one full trial-pipeline execution.
    """

    roi_config: SpatialRoiConfig
    trajectory_config: TrajectoryConfig
    gait_signal_config: GaitSignalConfig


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

    if not np.isfinite(estimated_float) or not np.isfinite(reference_float):
        return pd.NA, pd.NA

    error = estimated_float - reference_float
    abs_error = abs(error)

    return error, abs_error


def _safe_ratio(numerator: float, denominator: float):
    try:
        numerator = float(numerator)
        denominator = float(denominator)
    except Exception:
        return pd.NA

    if denominator <= 0:
        return pd.NA

    return float(numerator / denominator)


def _build_failure_records(
    run_id: str,
    row,
    preprocessing_config: PreprocessingConfig,
    signal_mode: str,
    status: str,
    error_message: str,
) -> tuple[dict, dict]:
    """
    Build main result and diagnostic records when one trial-pipeline fails.
    """
    ref_step_count = int(row.manual_step_count)
    ref_walking_speed_mps = float(row.ref_walking_speed_mps)
    ref_mean_step_length_m = float(row.ref_mean_step_length_m)

    main_record = {
        "run_id": run_id,
        "split": row.split,
        "trial_id": row.trial_id,
        "subject_id": row.subject_id,
        "eval_no": row.eval_no,
        "raw_trial_no": row.raw_trial_no,
        "path_group": row.path_group,
        "path_name": row.path_name,
        "speed_label": row.speed_label,

        "method": preprocessing_config.method,
        "config_id": preprocessing_config.config_id,
        "signal_mode": signal_mode,

        "status": status,
        "error_message": error_message,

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
        "n_valid_segments": 0,
        "n_detected_steps_total": 0,
        "n_step_intervals_total": 0,
        "valid_duration_s": pd.NA,
    }

    diagnostic_record = {
        "run_id": run_id,
        "split": row.split,
        "trial_id": row.trial_id,
        "subject_id": row.subject_id,
        "eval_no": row.eval_no,
        "raw_trial_no": row.raw_trial_no,
        "path_group": row.path_group,
        "path_name": row.path_name,
        "speed_label": row.speed_label,

        "method": preprocessing_config.method,
        "config_id": preprocessing_config.config_id,
        "signal_mode": signal_mode,

        "status": status,

        "frames_total": 0,
        "frames_method_valid": 0,
        "valid_frame_rate": pd.NA,

        "N_roi_total": 0,
        "N_retained_total": 0,
        "retained_point_ratio_mean": pd.NA,

        "mid_gap_ratio": pd.NA,
        "dmu_p95": pd.NA,
        "noise_ratio_mean": pd.NA,
    }

    return main_record, diagnostic_record


def _apply_preprocessing(
    roi_df: pd.DataFrame,
    preprocessing_config: PreprocessingConfig,
):
    """
    Apply GMF or DBSCAN preprocessing to one ROI-filtered trial.
    """
    if preprocessing_config.method == "GMF":
        if preprocessing_config.gmf_config is None:
            raise ValueError("Missing GMF config.")

        result = apply_gmf_to_trial(
            roi_df=roi_df,
            config=preprocessing_config.gmf_config,
        )

        diag = result.diagnostics

        preprocessing_diagnostics = {
            "frames_total": diag.frames_total,
            "frames_method_valid": diag.frames_gmf_valid,
            "valid_frame_rate": _safe_ratio(diag.frames_gmf_valid, diag.frames_total),
            "N_roi_total": diag.N_roi_total,
            "N_retained_total": diag.N_retained_total,
            "retained_point_ratio_mean": diag.retained_point_ratio_mean,
            "dmu_p95": diag.dmu_p95,
            "noise_ratio_mean": pd.NA,
        }

        return result.retained_df, preprocessing_diagnostics

    if preprocessing_config.method == "DBSCAN":
        if preprocessing_config.dbscan_config is None:
            raise ValueError("Missing DBSCAN config.")

        result = apply_dbscan_to_trial(
            roi_df=roi_df,
            config=preprocessing_config.dbscan_config,
        )

        diag = result.diagnostics

        preprocessing_diagnostics = {
            "frames_total": diag.frames_total,
            "frames_method_valid": diag.frames_dbscan_valid,
            "valid_frame_rate": _safe_ratio(
                diag.frames_dbscan_valid,
                diag.frames_total,
            ),
            "N_roi_total": diag.N_roi_total,
            "N_retained_total": diag.N_retained_total,
            "retained_point_ratio_mean": diag.retained_point_ratio_mean,
            "dmu_p95": diag.dmu_p95,
            "noise_ratio_mean": diag.noise_ratio_mean,
        }

        return result.retained_df, preprocessing_diagnostics

    raise ValueError(f"Unsupported preprocessing method: {preprocessing_config.method}")


def run_single_trial_pipeline(
    run_id: str,
    row,
    preprocessing_config: PreprocessingConfig,
    signal_mode: str,
    runtime_config: FullPipelineRuntimeConfig,
) -> tuple[dict, dict]:
    """
    Run one full trial-pipeline combination.

    Unit of work:
    one trial × one preprocessing config × one signal mode

    Returns:
    - main trial result record
    - diagnostic record
    """
    try:
        ref_step_count = int(row.manual_step_count)
        ref_walking_speed_mps = float(row.ref_walking_speed_mps)
        ref_mean_step_length_m = float(row.ref_mean_step_length_m)

        raw_df = load_radar_csv(row.raw_file_path)

        roi_result = apply_spatial_roi_filter(
            raw_df,
            runtime_config.roi_config,
        )

        retained_df, preprocessing_diagnostics = _apply_preprocessing(
            roi_df=roi_result.roi_df,
            preprocessing_config=preprocessing_config,
        )

        trajectory_result = build_trajectory_from_retained_points(
            raw_df=raw_df,
            retained_df=retained_df,
            config=runtime_config.trajectory_config,
        )

        gait_signal_result = build_gait_signal_from_trajectory(
            trajectory_df=trajectory_result.trajectory_df,
            signal_mode=signal_mode,
            config=runtime_config.gait_signal_config,
        )

        gait_feature_result = extract_gait_features_from_signal(
            trajectory_df=trajectory_result.trajectory_df,
            gait_signal_result=gait_signal_result,
        )

        estimate = gait_feature_result.estimate

        step_count_error, step_count_abs_error = _compute_error_pair(
            estimate.estimated_step_count,
            ref_step_count,
        )

        walking_speed_error_mps, walking_speed_abs_error_mps = _compute_error_pair(
            estimate.estimated_walking_speed_mps,
            ref_walking_speed_mps,
        )

        mean_step_length_error_m, mean_step_length_abs_error_m = _compute_error_pair(
            estimate.estimated_mean_step_length_m,
            ref_mean_step_length_m,
        )

        main_record = {
            "run_id": run_id,
            "split": row.split,
            "trial_id": row.trial_id,
            "subject_id": row.subject_id,
            "eval_no": row.eval_no,
            "raw_trial_no": row.raw_trial_no,
            "path_group": row.path_group,
            "path_name": row.path_name,
            "speed_label": row.speed_label,

            "method": preprocessing_config.method,
            "config_id": preprocessing_config.config_id,
            "signal_mode": signal_mode,

            "status": estimate.status,
            "error_message": estimate.error_message,

            "estimated_step_count": estimate.estimated_step_count,
            "ref_step_count": ref_step_count,
            "step_count_error": step_count_error,
            "step_count_abs_error": step_count_abs_error,

            "estimated_walking_speed_mps": estimate.estimated_walking_speed_mps,
            "ref_walking_speed_mps": ref_walking_speed_mps,
            "walking_speed_error_mps": walking_speed_error_mps,
            "walking_speed_abs_error_mps": walking_speed_abs_error_mps,

            "estimated_mean_step_length_m": estimate.estimated_mean_step_length_m,
            "ref_mean_step_length_m": ref_mean_step_length_m,
            "mean_step_length_error_m": mean_step_length_error_m,
            "mean_step_length_abs_error_m": mean_step_length_abs_error_m,

            "n_segments": estimate.n_segments,
            "n_valid_segments": gait_signal_result.diagnostics.n_segments_processed,
            "n_detected_steps_total": estimate.n_detected_steps_total,
            "n_step_intervals_total": estimate.n_step_intervals_total,
            "valid_duration_s": estimate.valid_duration_s,
        }

        diagnostic_record = {
            "run_id": run_id,
            "split": row.split,
            "trial_id": row.trial_id,
            "subject_id": row.subject_id,
            "eval_no": row.eval_no,
            "raw_trial_no": row.raw_trial_no,
            "path_group": row.path_group,
            "path_name": row.path_name,
            "speed_label": row.speed_label,

            "method": preprocessing_config.method,
            "config_id": preprocessing_config.config_id,
            "signal_mode": signal_mode,

            "status": estimate.status,

            "frames_total": preprocessing_diagnostics["frames_total"],
            "frames_method_valid": preprocessing_diagnostics["frames_method_valid"],
            "valid_frame_rate": preprocessing_diagnostics["valid_frame_rate"],

            "N_roi_total": preprocessing_diagnostics["N_roi_total"],
            "N_retained_total": preprocessing_diagnostics["N_retained_total"],
            "retained_point_ratio_mean": preprocessing_diagnostics[
                "retained_point_ratio_mean"
            ],

            "mid_gap_ratio": trajectory_result.diagnostics.mid_gap_ratio,
            "dmu_p95": preprocessing_diagnostics["dmu_p95"],
            "noise_ratio_mean": preprocessing_diagnostics["noise_ratio_mean"],
        }

        return main_record, diagnostic_record

    except Exception as exc:
        return _build_failure_records(
            run_id=run_id,
            row=row,
            preprocessing_config=preprocessing_config,
            signal_mode=signal_mode,
            status="unexpected_error",
            error_message=f"{type(exc).__name__}: {exc}",
        )