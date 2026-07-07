from __future__ import annotations

from dataclasses import dataclass
from math import nan
from typing import Any

import numpy as np
import pandas as pd


class TrajectoryError(ValueError):
    """Raised when trajectory construction cannot be performed."""


@dataclass(frozen=True)
class TrajectoryConfig:
    """
    Trajectory construction configuration.

    Project decision:
    - centroid_method defaults to median, consistent with the previous experiment.
    - short gaps are linearly interpolated.
    - longer gaps create segment breaks.
    """

    centroid_method: str = "median"
    miss_fill_max: int = 2
    miss_break_min: int = 3

    @staticmethod
    def from_dict(config: dict[str, Any]) -> "TrajectoryConfig":
        """
        Build trajectory config from YAML dictionary.

        Supports either:
        trajectory:
          centroid_method: median
          miss_fill_max: 2
          miss_break_min: 3

        or direct dictionary with those keys.
        """
        trajectory_config = config.get("trajectory", config)

        centroid_method = str(
            trajectory_config.get("centroid_method", "median")
        ).lower()

        if centroid_method not in {"median", "mean"}:
            raise TrajectoryError(
                f"Unsupported centroid_method: {centroid_method}. "
                "Supported: median, mean."
            )

        miss_fill_max = int(trajectory_config.get("miss_fill_max", 2))
        miss_break_min = int(trajectory_config.get("miss_break_min", 3))

        if miss_fill_max < 0:
            raise TrajectoryError("miss_fill_max must be >= 0.")

        if miss_break_min <= miss_fill_max:
            raise TrajectoryError(
                "miss_break_min must be larger than miss_fill_max."
            )

        return TrajectoryConfig(
            centroid_method=centroid_method,
            miss_fill_max=miss_fill_max,
            miss_break_min=miss_break_min,
        )


@dataclass(frozen=True)
class TrajectoryDiagnostics:
    """
    Trial-level trajectory diagnostic.

    frames_with_centroid:
        frames with original centroid from retained points.

    frames_interpolated:
        frames filled by short-gap interpolation.

    frames_valid_after_gap_handling:
        original centroid frames + interpolated frames.

    mid_gap_frames:
        remaining invalid frames between valid segments after short-gap interpolation.
    """

    centroid_method: str
    miss_fill_max: int
    miss_break_min: int

    frames_total: int
    frames_with_centroid: int
    frames_interpolated: int
    frames_valid_after_gap_handling: int

    n_segments: int
    valid_duration_s: float

    dt_median_s: float
    dt_iqr_s: float

    leading_invalid_frames: int
    trailing_invalid_frames: int
    mid_gap_frames: int
    mid_gap_ratio: float

    segment_duration_mean_s: float
    segment_duration_max_s: float


@dataclass
class TrajectoryResult:
    """
    Output of trajectory construction.
    """

    trajectory_df: pd.DataFrame
    diagnostics: TrajectoryDiagnostics


def _require_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    context: str,
) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise TrajectoryError(
            f"Missing required column(s) for {context}: {missing}"
        )


def _safe_mean(values: list[float]) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    return float(np.mean(clean))


def _safe_max(values: list[float]) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    return float(np.max(clean))


def _safe_median(values: np.ndarray | list[float]) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    return float(np.median(clean))


def _safe_iqr(values: np.ndarray | list[float]) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    q75 = np.percentile(clean, 75)
    q25 = np.percentile(clean, 25)

    return float(q75 - q25)


def _parse_timestamp_to_seconds(timestamp_series: pd.Series) -> np.ndarray:
    """
    Parse timestamp column into absolute seconds.

    Primary parser supports time strings such as:
    15:14:33.558471

    Fallback parser uses pandas datetime parsing.
    """
    timestamp_text = timestamp_series.astype(str).str.strip()

    timedelta_values = pd.to_timedelta(timestamp_text, errors="coerce")

    if timedelta_values.notna().sum() > 0:
        return timedelta_values.dt.total_seconds().to_numpy(dtype=float)

    datetime_values = pd.to_datetime(timestamp_text, errors="coerce")
    valid_mask = datetime_values.notna().to_numpy()

    if valid_mask.sum() == 0:
        raise TrajectoryError("Timestamp parsing failed for all rows.")

    seconds = np.full(len(datetime_values), np.nan, dtype=float)
    seconds[valid_mask] = (
        datetime_values.loc[valid_mask].astype("int64").to_numpy(dtype=float)
        / 1e9
    )

    return seconds


def _build_full_frame_time_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build full frame table from min frame to max frame and attach relative time_s.

    Full frame range is used so missing centroid frames can be handled explicitly.
    """
    _require_columns(
        raw_df,
        ["timestamp", "frame"],
        context="raw dataframe for trajectory time map",
    )

    working_df = raw_df.copy()
    working_df["frame"] = pd.to_numeric(working_df["frame"], errors="coerce")
    working_df = working_df.dropna(subset=["frame"]).copy()

    if working_df.empty:
        raise TrajectoryError("Raw dataframe has no valid frame values.")

    working_df["frame"] = working_df["frame"].astype(int)
    working_df["_timestamp_seconds_abs"] = _parse_timestamp_to_seconds(
        working_df["timestamp"]
    )

    time_by_frame = (
        working_df.dropna(subset=["_timestamp_seconds_abs"])
        .groupby("frame")["_timestamp_seconds_abs"]
        .median()
        .reset_index()
    )

    if time_by_frame.empty:
        raise TrajectoryError("No valid timestamp values after parsing.")

    min_frame = int(working_df["frame"].min())
    max_frame = int(working_df["frame"].max())

    full_frame_df = pd.DataFrame(
        {
            "frame": np.arange(min_frame, max_frame + 1, dtype=int),
        }
    )

    full_frame_df = full_frame_df.merge(
        time_by_frame,
        on="frame",
        how="left",
    )

    full_frame_df["_timestamp_seconds_abs"] = full_frame_df[
        "_timestamp_seconds_abs"
    ].interpolate(method="linear", limit_direction="both")

    first_time = float(full_frame_df["_timestamp_seconds_abs"].min())

    full_frame_df["time_s"] = (
        full_frame_df["_timestamp_seconds_abs"] - first_time
    )

    full_frame_df = full_frame_df.drop(columns=["_timestamp_seconds_abs"])

    return full_frame_df


def _build_centroid_table(
    retained_df: pd.DataFrame,
    centroid_method: str,
) -> pd.DataFrame:
    """
    Build frame-level centroid table from retained points.

    Centroid method:
    - median: previous experiment compatible default.
    - mean: supported only for comparison/debug.
    """
    _require_columns(
        retained_df,
        ["frame", "x", "y", "z"],
        context="retained dataframe for centroid extraction",
    )

    working_df = retained_df.copy()

    for col in ["frame", "x", "y", "z"]:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")

    finite_mask = (
        np.isfinite(working_df["frame"].to_numpy())
        & np.isfinite(working_df["x"].to_numpy())
        & np.isfinite(working_df["y"].to_numpy())
        & np.isfinite(working_df["z"].to_numpy())
    )

    working_df = working_df.loc[finite_mask].copy()

    if working_df.empty:
        return pd.DataFrame(
            columns=["frame", "x", "y", "z", "n_retained_frame"]
        )

    working_df["frame"] = working_df["frame"].astype(int)

    grouped = working_df.groupby("frame")

    if centroid_method == "median":
        centroid_df = grouped[["x", "y", "z"]].median().reset_index()
    elif centroid_method == "mean":
        centroid_df = grouped[["x", "y", "z"]].mean().reset_index()
    else:
        raise TrajectoryError(f"Unsupported centroid_method: {centroid_method}")

    point_count_df = grouped.size().reset_index(name="n_retained_frame")

    centroid_df = centroid_df.merge(
        point_count_df,
        on="frame",
        how="left",
    )

    return centroid_df


def _fill_short_gaps(
    trajectory_df: pd.DataFrame,
    config: TrajectoryConfig,
) -> pd.DataFrame:
    """
    Fill short invalid centroid gaps with linear interpolation.

    Gaps with length <= miss_fill_max are filled.
    Gaps with length >= miss_break_min remain invalid and become segment breaks.
    """
    working_df = trajectory_df.copy().reset_index(drop=True)

    valid = working_df["valid"].to_numpy(dtype=bool)
    interpolated = np.zeros(len(working_df), dtype=bool)

    n = len(working_df)
    i = 0

    while i < n:
        if valid[i]:
            i += 1
            continue

        gap_start = i

        while i < n and not valid[i]:
            i += 1

        gap_end = i - 1
        gap_len = gap_end - gap_start + 1

        prev_idx = gap_start - 1
        next_idx = gap_end + 1

        has_left_anchor = prev_idx >= 0 and valid[prev_idx]
        has_right_anchor = next_idx < n and valid[next_idx]

        should_fill = (
            has_left_anchor
            and has_right_anchor
            and gap_len <= config.miss_fill_max
        )

        if should_fill:
            for col in ["x", "y", "z"]:
                left_value = float(working_df.loc[prev_idx, col])
                right_value = float(working_df.loc[next_idx, col])

                fill_values = np.linspace(
                    left_value,
                    right_value,
                    gap_len + 2,
                )[1:-1]

                working_df.loc[gap_start:gap_end, col] = fill_values

            valid[gap_start : gap_end + 1] = True
            interpolated[gap_start : gap_end + 1] = True

    working_df["valid"] = valid
    working_df["interpolated"] = interpolated

    return working_df


def _assign_segments(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign segment IDs to consecutive valid frames.
    """
    working_df = trajectory_df.copy().reset_index(drop=True)

    segment_ids: list[int | None] = []
    current_segment_id = 0
    in_segment = False

    for is_valid in working_df["valid"].to_numpy(dtype=bool):
        if is_valid and not in_segment:
            current_segment_id += 1
            in_segment = True
            segment_ids.append(current_segment_id)
        elif is_valid and in_segment:
            segment_ids.append(current_segment_id)
        else:
            in_segment = False
            segment_ids.append(None)

    working_df["segment_id"] = segment_ids

    return working_df


def _count_leading_invalid(valid_mask: np.ndarray) -> int:
    count = 0

    for value in valid_mask:
        if value:
            break
        count += 1

    return int(count)


def _count_trailing_invalid(valid_mask: np.ndarray) -> int:
    count = 0

    for value in valid_mask[::-1]:
        if value:
            break
        count += 1

    return int(count)


def _count_mid_gap_frames(valid_mask: np.ndarray) -> int:
    """
    Count invalid frames between first and last valid frame.
    """
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) < 2:
        return 0

    first_valid = int(valid_indices[0])
    last_valid = int(valid_indices[-1])

    middle = valid_mask[first_valid : last_valid + 1]

    return int(np.sum(~middle))


def _compute_segment_durations(trajectory_df: pd.DataFrame) -> list[float]:
    """
    Compute duration of each valid segment.
    """
    durations: list[float] = []

    valid_segment_df = trajectory_df.dropna(subset=["segment_id"]).copy()

    if valid_segment_df.empty:
        return durations

    for _, segment_df in valid_segment_df.groupby("segment_id"):
        times = segment_df["time_s"].to_numpy(dtype=float)
        times = times[np.isfinite(times)]

        if len(times) < 2:
            durations.append(0.0)
        else:
            durations.append(float(np.max(times) - np.min(times)))

    return durations


def _build_diagnostics(
    trajectory_df: pd.DataFrame,
    config: TrajectoryConfig,
) -> TrajectoryDiagnostics:
    valid_mask = trajectory_df["valid"].to_numpy(dtype=bool)

    frames_total = int(len(trajectory_df))
    frames_with_centroid = int(trajectory_df["has_original_centroid"].sum())
    frames_interpolated = int(trajectory_df["interpolated"].sum())
    frames_valid_after_gap_handling = int(valid_mask.sum())

    segment_ids = trajectory_df["segment_id"].dropna()
    n_segments = int(segment_ids.nunique())

    time_s = trajectory_df["time_s"].to_numpy(dtype=float)
    dt_values = np.diff(time_s)
    dt_values = dt_values[np.isfinite(dt_values)]
    dt_values = dt_values[dt_values > 0]

    leading_invalid_frames = _count_leading_invalid(valid_mask)
    trailing_invalid_frames = _count_trailing_invalid(valid_mask)
    mid_gap_frames = _count_mid_gap_frames(valid_mask)

    mid_gap_ratio = (
        float(mid_gap_frames / frames_total) if frames_total > 0 else nan
    )

    segment_durations = _compute_segment_durations(trajectory_df)
    valid_duration_s = float(np.sum(segment_durations)) if segment_durations else 0.0

    return TrajectoryDiagnostics(
        centroid_method=config.centroid_method,
        miss_fill_max=config.miss_fill_max,
        miss_break_min=config.miss_break_min,
        frames_total=frames_total,
        frames_with_centroid=frames_with_centroid,
        frames_interpolated=frames_interpolated,
        frames_valid_after_gap_handling=frames_valid_after_gap_handling,
        n_segments=n_segments,
        valid_duration_s=valid_duration_s,
        dt_median_s=_safe_median(dt_values),
        dt_iqr_s=_safe_iqr(dt_values),
        leading_invalid_frames=leading_invalid_frames,
        trailing_invalid_frames=trailing_invalid_frames,
        mid_gap_frames=mid_gap_frames,
        mid_gap_ratio=mid_gap_ratio,
        segment_duration_mean_s=_safe_mean(segment_durations),
        segment_duration_max_s=_safe_max(segment_durations),
    )


def build_trajectory_from_retained_points(
    raw_df: pd.DataFrame,
    retained_df: pd.DataFrame,
    config: TrajectoryConfig,
) -> TrajectoryResult:
    """
    Build trajectory from preprocessing-retained points.

    Important:
    - retained_df must be output from GMF or DBSCAN.
    - raw_df is used only to construct frame/time reference.
    - raw dataset files are never modified.
    """
    frame_time_df = _build_full_frame_time_table(raw_df)
    centroid_df = _build_centroid_table(
        retained_df=retained_df,
        centroid_method=config.centroid_method,
    )

    trajectory_df = frame_time_df.merge(
        centroid_df,
        on="frame",
        how="left",
    )

    for col in ["x", "y", "z"]:
        trajectory_df[col] = pd.to_numeric(
            trajectory_df[col],
            errors="coerce",
        )

    has_original_centroid = (
        np.isfinite(trajectory_df["x"].to_numpy())
        & np.isfinite(trajectory_df["y"].to_numpy())
        & np.isfinite(trajectory_df["z"].to_numpy())
    )

    trajectory_df["has_original_centroid"] = has_original_centroid
    trajectory_df["valid"] = has_original_centroid
    trajectory_df["interpolated"] = False

    if "n_retained_frame" not in trajectory_df.columns:
        trajectory_df["n_retained_frame"] = 0

    trajectory_df["n_retained_frame"] = trajectory_df[
        "n_retained_frame"
    ].fillna(0).astype(int)

    trajectory_df = _fill_short_gaps(
        trajectory_df=trajectory_df,
        config=config,
    )

    trajectory_df = _assign_segments(trajectory_df)

    diagnostics = _build_diagnostics(
        trajectory_df=trajectory_df,
        config=config,
    )

    output_columns = [
        "frame",
        "time_s",
        "x",
        "y",
        "z",
        "n_retained_frame",
        "has_original_centroid",
        "valid",
        "interpolated",
        "segment_id",
    ]

    trajectory_df = trajectory_df[output_columns].copy()

    return TrajectoryResult(
        trajectory_df=trajectory_df,
        diagnostics=diagnostics,
    )