from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


AUDIT_FILE_AVAILABILITY_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "eval_no",
    "raw_trial_no",
    "raw_file_path",
    "file_exists",
    "file_size_bytes",
    "has_required_columns",
    "n_rows",
    "n_frames",
    "timestamp_parse_ok",
    "status",
    "error_message",
]

ROI_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",
    "status",
    "error_message",
    "N_raw_total",
    "N_finite_total",
    "N_roi_total",
    "roi_retention_ratio",
    "frames_total",
    "frames_with_raw_points",
    "frames_with_finite_points",
    "frames_with_roi_points",
    "roi_valid_frame_rate",
    "x_min_observed",
    "x_max_observed",
    "y_min_observed",
    "y_max_observed",
    "z_min_observed",
    "z_max_observed",
]

GMF_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",
    "method",
    "config_id",
    "gmf_N_min",
    "gmf_alpha",
    "gmf_chi2_threshold",
    "status",
    "error_message",
    "frames_total",
    "frames_roi_valid",
    "frames_gmf_valid",
    "N_roi_total",
    "N_retained_total",
    "retained_point_ratio_mean",
    "retained_point_ratio_median",
    "gmf_conf_mean",
    "gmf_conf_median",
    "dmu_med",
    "dmu_p95",
]

DBSCAN_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",
    "method",
    "config_id",
    "dbscan_eps",
    "dbscan_min_samples",
    "status",
    "error_message",
    "frames_total",
    "frames_roi_valid",
    "frames_dbscan_valid",
    "N_roi_total",
    "N_retained_total",
    "retained_point_ratio_mean",
    "retained_point_ratio_median",
    "noise_ratio_mean",
    "noise_ratio_median",
    "n_clusters_mean",
    "n_clusters_median",
    "dbscan_selected_cluster_size_mean",
    "dmu_med",
    "dmu_p95",
]

PREPROCESSING_GRID_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",

    "method",
    "config_id",

    "gmf_N_min",
    "gmf_alpha",
    "gmf_chi2_threshold",

    "dbscan_eps",
    "dbscan_min_samples",

    "status",
    "error_message",

    "frames_total",
    "frames_roi_valid",
    "frames_method_valid",

    "N_roi_total",
    "N_retained_total",

    "retained_point_ratio_mean",
    "retained_point_ratio_median",

    "dmu_med",
    "dmu_p95",

    "gmf_conf_mean",
    "gmf_conf_median",

    "noise_ratio_mean",
    "noise_ratio_median",
    "n_clusters_mean",
    "n_clusters_median",
    "dbscan_selected_cluster_size_mean",
]

TRAJECTORY_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",

    "method",
    "config_id",

    "centroid_method",
    "miss_fill_max",
    "miss_break_min",

    "status",
    "error_message",

    "frames_total",
    "frames_with_centroid",
    "frames_interpolated",
    "frames_valid_after_gap_handling",

    "n_segments",
    "valid_duration_s",

    "dt_median_s",
    "dt_iqr_s",

    "leading_invalid_frames",
    "trailing_invalid_frames",
    "mid_gap_frames",
    "mid_gap_ratio",

    "segment_duration_mean_s",
    "segment_duration_max_s",
]

GAIT_SIGNAL_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",

    "method",
    "config_id",
    "signal_mode",

    "status",
    "error_message",

    "t_step_min_sec",
    "prominence_iqr_factor",

    "n_segments",
    "n_segments_processed",
    "n_valid_signal_samples",

    "dt_median_s",
    "eps_move",

    "v_parallel_mean",
    "v_parallel_time_weighted",
    "v_xy_magnitude_mean",
    "v_xyz_magnitude_mean",

    "v_sig_mean",
    "v_sig_median",
    "v_sig_iqr",

    "prominence_threshold_mean",
    "min_peak_distance_samples_mean",

    "n_peak_candidates",
    "n_detected_steps_total",
]

GAIT_FEATURE_AUDIT_SAMPLE_COLUMNS = [
    "run_id",
    "trial_id",
    "subject_id",
    "raw_trial_no",
    "raw_file_path",

    "path_group",
    "path_name",
    "speed_label",

    "method",
    "config_id",
    "signal_mode",

    "status",
    "error_message",

    "estimated_step_count",
    "ref_step_count",
    "step_count_error",
    "step_count_abs_error",

    "estimated_walking_speed_mps",
    "ref_walking_speed_mps",
    "walking_speed_error_mps",
    "walking_speed_abs_error_mps",

    "estimated_mean_step_length_m",
    "ref_mean_step_length_m",
    "mean_step_length_error_m",
    "mean_step_length_abs_error_m",

    "n_segments",
    "n_detected_steps_total",
    "n_step_intervals_total",
    "valid_duration_s",
]

MAIN_TRIAL_RESULTS_COLUMNS = [
    "run_id",
    "split",
    "trial_id",
    "subject_id",
    "eval_no",
    "raw_trial_no",
    "path_group",
    "path_name",
    "speed_label",

    "method",
    "config_id",
    "signal_mode",

    "status",
    "error_message",

    "estimated_step_count",
    "ref_step_count",
    "step_count_error",
    "step_count_abs_error",

    "estimated_walking_speed_mps",
    "ref_walking_speed_mps",
    "walking_speed_error_mps",
    "walking_speed_abs_error_mps",

    "estimated_mean_step_length_m",
    "ref_mean_step_length_m",
    "mean_step_length_error_m",
    "mean_step_length_abs_error_m",

    "n_segments",
    "n_valid_segments",
    "n_detected_steps_total",
    "n_step_intervals_total",
    "valid_duration_s",
]


CALIBRATION_PIPELINE_DIAGNOSTIC_COLUMNS = [
    "run_id",
    "split",
    "trial_id",
    "subject_id",
    "eval_no",
    "raw_trial_no",
    "path_group",
    "path_name",
    "speed_label",

    "method",
    "config_id",
    "signal_mode",

    "status",

    "frames_total",
    "frames_method_valid",
    "valid_frame_rate",

    "N_roi_total",
    "N_retained_total",
    "retained_point_ratio_mean",

    "mid_gap_ratio",
    "dmu_p95",
    "noise_ratio_mean",
]


PIPELINE_SUMMARY_COLUMNS = [
    "run_id",
    "split",
    "method",
    "config_id",
    "signal_mode",

    "n_trials",
    "n_success",
    "n_failed",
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
    "dmu_p95_mean",
    "noise_ratio_mean",

    "selection_note",
]

SELECTED_PIPELINES_COLUMNS = [
    "run_id",
    "selection_scope",
    "method",
    "config_id",
    "signal_mode",
    "selected_from_split",
    "selection_reason",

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

FINAL_OFFLINE_SUMMARY_COLUMNS = [
    "run_id",
    "final_role",
    "selection_scope",
    "method",
    "config_id",
    "signal_mode",

    "calibration_n_trials",
    "calibration_n_success",
    "calibration_failure_rate",
    "calibration_step_count_MAE",
    "calibration_step_count_RMSE",
    "calibration_walking_speed_MAE",
    "calibration_walking_speed_RMSE",
    "calibration_mean_step_length_MAE",
    "calibration_mean_step_length_RMSE",

    "test_n_trials",
    "test_n_success",
    "test_failure_rate",
    "test_step_count_MAE",
    "test_step_count_RMSE",
    "test_walking_speed_MAE",
    "test_walking_speed_RMSE",
    "test_mean_step_length_MAE",
    "test_mean_step_length_RMSE",

    "calibration_valid_frame_rate_mean",
    "test_valid_frame_rate_mean",
    "calibration_mid_gap_ratio_mean",
    "test_mid_gap_ratio_mean",
    "calibration_retained_point_ratio_mean",
    "test_retained_point_ratio_mean",

    "final_decision_note",
]

def _record_to_dict(record: Any) -> dict[str, Any]:
    """
    Convert dataclass or dict-like record to dictionary.
    """
    if is_dataclass(record):
        return asdict(record)

    if isinstance(record, dict):
        return record

    raise TypeError(
        f"Unsupported record type: {type(record).__name__}. "
        "Expected dataclass or dict."
    )


def write_records_csv(
    records: Iterable[Any],
    output_path: Path,
    columns: list[str],
) -> pd.DataFrame:
    """
    Write records to CSV using a fixed column order.

    Returns the DataFrame that was written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [_record_to_dict(record) for record in records]
    df = pd.DataFrame(rows)

    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA

    df = df[columns]
    df.to_csv(output_path, index=False, encoding="utf-8")

    return df