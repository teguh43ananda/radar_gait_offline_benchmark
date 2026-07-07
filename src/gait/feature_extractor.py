from __future__ import annotations

from dataclasses import dataclass
from math import nan

import numpy as np
import pandas as pd

from src.gait.gait_signal import GaitSignalResult


class GaitFeatureError(ValueError):
    """Raised when gait feature extraction cannot be performed."""


STATUS_SUCCESS = "success"
STATUS_NO_STEPS_DETECTED = "no_steps_detected"
STATUS_INSUFFICIENT_STEP_INTERVALS = "insufficient_step_intervals"
STATUS_INVALID_WALKING_SPEED = "invalid_walking_speed"
STATUS_INVALID_MEAN_STEP_LENGTH = "invalid_mean_step_length"


@dataclass(frozen=True)
class GaitFeatureEstimate:
    """
    Trial-level gait feature estimate.

    Important:
    - estimated_step_count comes from detected step events.
    - estimated_walking_speed_mps comes from time-weighted v_parallel.
    - estimated_mean_step_length_m comes from XY distance between consecutive
      step events within the same segment.
    """

    status: str
    error_message: str

    estimated_step_count: int
    estimated_walking_speed_mps: float
    estimated_mean_step_length_m: float

    n_segments: int
    n_detected_steps_total: int
    n_step_intervals_total: int
    valid_duration_s: float


@dataclass
class GaitFeatureResult:
    """
    Output of gait feature extraction.
    """

    estimate: GaitFeatureEstimate
    step_positions_df: pd.DataFrame
    step_intervals_df: pd.DataFrame


def _require_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    context: str,
) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise GaitFeatureError(
            f"Missing required column(s) for {context}: {missing}"
        )


def _safe_mean(values: list[float] | np.ndarray) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    return float(np.mean(clean))


def _safe_time_weighted_mean(
    values: list[float] | np.ndarray,
    dt_values: list[float] | np.ndarray,
) -> float:
    values_arr = np.asarray(values, dtype=float)
    dt_arr = np.asarray(dt_values, dtype=float)

    mask = (
        np.isfinite(values_arr)
        & np.isfinite(dt_arr)
        & (dt_arr > 0)
    )

    if mask.sum() == 0:
        return nan

    denominator = float(np.sum(dt_arr[mask]))

    if denominator <= 0:
        return nan

    return float(np.sum(values_arr[mask] * dt_arr[mask]) / denominator)


def _compute_valid_duration(signal_df: pd.DataFrame) -> float:
    if signal_df.empty or "dt_s" not in signal_df.columns:
        return 0.0

    dt_values = pd.to_numeric(signal_df["dt_s"], errors="coerce").to_numpy(dtype=float)
    dt_values = dt_values[np.isfinite(dt_values)]
    dt_values = dt_values[dt_values > 0]

    if len(dt_values) == 0:
        return 0.0

    return float(np.sum(dt_values))


def _prepare_valid_trajectory(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare valid trajectory rows for step-position interpolation.
    """
    _require_columns(
        trajectory_df,
        ["time_s", "x", "y", "z", "valid", "segment_id"],
        context="trajectory for gait feature extraction",
    )

    working_df = trajectory_df.copy()

    for col in ["time_s", "x", "y", "z"]:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")

    working_df = working_df.loc[working_df["valid"] == True].copy()
    working_df = working_df.dropna(subset=["segment_id"]).copy()

    finite_mask = (
        np.isfinite(working_df["time_s"].to_numpy())
        & np.isfinite(working_df["x"].to_numpy())
        & np.isfinite(working_df["y"].to_numpy())
        & np.isfinite(working_df["z"].to_numpy())
    )

    working_df = working_df.loc[finite_mask].copy()
    working_df = working_df.sort_values(["segment_id", "time_s"]).reset_index(drop=True)

    return working_df


def _interpolate_step_positions(
    trajectory_df: pd.DataFrame,
    step_events_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Interpolate XY/Z positions at detected step-event times.

    Step positions are interpolated within the same segment only.
    No interpolation is done across segment breaks.
    """
    if step_events_df.empty:
        return pd.DataFrame(
            columns=[
                "segment_id",
                "step_index_in_segment",
                "time_s",
                "x",
                "y",
                "z",
                "v_sig",
                "prominence",
            ]
        )

    _require_columns(
        step_events_df,
        ["segment_id", "time_s", "v_sig"],
        context="step events for gait feature extraction",
    )

    valid_trajectory_df = _prepare_valid_trajectory(trajectory_df)

    if valid_trajectory_df.empty:
        return pd.DataFrame(
            columns=[
                "segment_id",
                "step_index_in_segment",
                "time_s",
                "x",
                "y",
                "z",
                "v_sig",
                "prominence",
            ]
        )

    records: list[dict] = []

    for segment_id, segment_steps_df in step_events_df.groupby("segment_id", sort=True):
        segment_traj_df = valid_trajectory_df.loc[
            valid_trajectory_df["segment_id"] == segment_id
        ].copy()

        if len(segment_traj_df) < 2:
            continue

        segment_traj_df = segment_traj_df.sort_values("time_s")
        segment_steps_df = segment_steps_df.sort_values("time_s")

        traj_time = segment_traj_df["time_s"].to_numpy(dtype=float)

        if len(traj_time) < 2:
            continue

        t_min = float(np.min(traj_time))
        t_max = float(np.max(traj_time))

        traj_x = segment_traj_df["x"].to_numpy(dtype=float)
        traj_y = segment_traj_df["y"].to_numpy(dtype=float)
        traj_z = segment_traj_df["z"].to_numpy(dtype=float)

        step_index = 0

        for step_row in segment_steps_df.itertuples(index=False):
            step_time = float(step_row.time_s)

            if not np.isfinite(step_time):
                continue

            if step_time < t_min or step_time > t_max:
                continue

            step_x = float(np.interp(step_time, traj_time, traj_x))
            step_y = float(np.interp(step_time, traj_time, traj_y))
            step_z = float(np.interp(step_time, traj_time, traj_z))

            prominence = getattr(step_row, "prominence", pd.NA)

            records.append(
                {
                    "segment_id": segment_id,
                    "step_index_in_segment": step_index,
                    "time_s": step_time,
                    "x": step_x,
                    "y": step_y,
                    "z": step_z,
                    "v_sig": float(step_row.v_sig),
                    "prominence": prominence,
                }
            )

            step_index += 1

    return pd.DataFrame.from_records(
        records,
        columns=[
            "segment_id",
            "step_index_in_segment",
            "time_s",
            "x",
            "y",
            "z",
            "v_sig",
            "prominence",
        ],
    )


def _compute_step_intervals(step_positions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute XY step interval distances within each segment.

    No interval is computed across segment breaks.
    """
    if step_positions_df.empty:
        return pd.DataFrame(
            columns=[
                "segment_id",
                "from_step_index",
                "to_step_index",
                "from_time_s",
                "to_time_s",
                "step_interval_distance_m",
            ]
        )

    records: list[dict] = []

    for segment_id, segment_steps_df in step_positions_df.groupby("segment_id", sort=True):
        segment_steps_df = segment_steps_df.sort_values("time_s").reset_index(drop=True)

        if len(segment_steps_df) < 2:
            continue

        xy = segment_steps_df[["x", "y"]].to_numpy(dtype=float)
        times = segment_steps_df["time_s"].to_numpy(dtype=float)

        dxy = np.diff(xy, axis=0)
        distances = np.linalg.norm(dxy, axis=1)

        for interval_index, distance in enumerate(distances):
            if not np.isfinite(distance):
                continue

            records.append(
                {
                    "segment_id": segment_id,
                    "from_step_index": int(interval_index),
                    "to_step_index": int(interval_index + 1),
                    "from_time_s": float(times[interval_index]),
                    "to_time_s": float(times[interval_index + 1]),
                    "step_interval_distance_m": float(distance),
                }
            )

    return pd.DataFrame.from_records(
        records,
        columns=[
            "segment_id",
            "from_step_index",
            "to_step_index",
            "from_time_s",
            "to_time_s",
            "step_interval_distance_m",
        ],
    )


def _compute_walking_speed_from_signal(signal_df: pd.DataFrame) -> float:
    """
    Compute final walking speed estimate.

    Contract:
    walking speed must use time-weighted v_parallel, not v_sig.
    """
    if signal_df.empty:
        return nan

    _require_columns(
        signal_df,
        ["v_parallel", "dt_s"],
        context="signal dataframe for walking speed estimation",
    )

    v_parallel = pd.to_numeric(signal_df["v_parallel"], errors="coerce").to_numpy(dtype=float)
    dt_values = pd.to_numeric(signal_df["dt_s"], errors="coerce").to_numpy(dtype=float)

    return _safe_time_weighted_mean(v_parallel, dt_values)


def extract_gait_features_from_signal(
    trajectory_df: pd.DataFrame,
    gait_signal_result: GaitSignalResult,
) -> GaitFeatureResult:
    """
    Extract trial-level gait features from trajectory and gait signal result.

    Final estimates:
    - step count: number of detected step events
    - walking speed: time-weighted mean of v_parallel
    - mean step length: mean XY distance between consecutive detected step events
      within the same segment
    """
    signal_df = gait_signal_result.signal_df.copy()
    step_events_df = gait_signal_result.step_events_df.copy()

    n_segments = int(
        trajectory_df.dropna(subset=["segment_id"])["segment_id"].nunique()
        if "segment_id" in trajectory_df.columns
        else 0
    )

    n_detected_steps_total = int(len(step_events_df))
    estimated_step_count = int(n_detected_steps_total)

    estimated_walking_speed_mps = _compute_walking_speed_from_signal(signal_df)

    step_positions_df = _interpolate_step_positions(
        trajectory_df=trajectory_df,
        step_events_df=step_events_df,
    )

    step_intervals_df = _compute_step_intervals(step_positions_df)

    n_step_intervals_total = int(len(step_intervals_df))

    if n_step_intervals_total > 0:
        estimated_mean_step_length_m = _safe_mean(
            step_intervals_df["step_interval_distance_m"].to_numpy(dtype=float)
        )
    else:
        estimated_mean_step_length_m = nan

    valid_duration_s = _compute_valid_duration(signal_df)

    status = STATUS_SUCCESS
    error_message = ""

    if estimated_step_count <= 0:
        status = STATUS_NO_STEPS_DETECTED
        error_message = "No step events were detected."
    elif n_step_intervals_total < 1:
        status = STATUS_INSUFFICIENT_STEP_INTERVALS
        error_message = (
            "At least two detected step events within the same segment are required "
            "to compute mean step length."
        )
    elif not np.isfinite(estimated_walking_speed_mps):
        status = STATUS_INVALID_WALKING_SPEED
        error_message = "Estimated walking speed is not finite."
    elif not np.isfinite(estimated_mean_step_length_m):
        status = STATUS_INVALID_MEAN_STEP_LENGTH
        error_message = "Estimated mean step length is not finite."

    estimate = GaitFeatureEstimate(
        status=status,
        error_message=error_message,
        estimated_step_count=estimated_step_count,
        estimated_walking_speed_mps=estimated_walking_speed_mps,
        estimated_mean_step_length_m=estimated_mean_step_length_m,
        n_segments=n_segments,
        n_detected_steps_total=n_detected_steps_total,
        n_step_intervals_total=n_step_intervals_total,
        valid_duration_s=valid_duration_s,
    )

    return GaitFeatureResult(
        estimate=estimate,
        step_positions_df=step_positions_df,
        step_intervals_df=step_intervals_df,
    )