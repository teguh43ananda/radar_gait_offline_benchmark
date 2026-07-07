from __future__ import annotations

from dataclasses import dataclass
from math import ceil, nan
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


SUPPORTED_SIGNAL_MODES = {
    "legacy_max_vparallel_vz",
    "xyz_velocity_magnitude",
}


class GaitSignalError(ValueError):
    """Raised when gait signal construction cannot be performed."""


@dataclass(frozen=True)
class GaitSignalConfig:
    """
    Gait signal and step detection configuration.

    Project decision:
    - Two signal modes are evaluated:
      1. legacy_max_vparallel_vz
      2. xyz_velocity_magnitude
    - Step peak detection uses scipy find_peaks.
    """

    signal_modes: list[str]
    t_step_min_sec: float = 0.25
    prominence_iqr_factor: float = 0.5

    @staticmethod
    def from_dict(
        gait_config: dict[str, Any],
        signal_modes_config: dict[str, Any],
    ) -> "GaitSignalConfig":
        """
        Build gait signal config from:
        - configs/gait_extraction.yaml
        - configs/signal_modes.yaml
        """
        gait_signal_config = gait_config.get("gait_signal", gait_config)

        signal_modes = signal_modes_config.get("signal_modes")

        if signal_modes is None:
            raise GaitSignalError("Missing key in signal_modes.yaml: signal_modes")

        signal_modes = [str(mode).strip() for mode in signal_modes]

        unsupported = [
            mode for mode in signal_modes if mode not in SUPPORTED_SIGNAL_MODES
        ]

        if unsupported:
            raise GaitSignalError(f"Unsupported signal mode(s): {unsupported}")

        t_step_min_sec = float(gait_signal_config.get("t_step_min_sec", 0.25))
        prominence_iqr_factor = float(
            gait_signal_config.get("prominence_iqr_factor", 0.5)
        )

        if t_step_min_sec <= 0:
            raise GaitSignalError("t_step_min_sec must be > 0.")

        if prominence_iqr_factor < 0:
            raise GaitSignalError("prominence_iqr_factor must be >= 0.")

        return GaitSignalConfig(
            signal_modes=signal_modes,
            t_step_min_sec=t_step_min_sec,
            prominence_iqr_factor=prominence_iqr_factor,
        )


@dataclass(frozen=True)
class GaitSignalDiagnostics:
    """
    Trial-level diagnostic for gait signal construction and step detection.
    """

    signal_mode: str
    t_step_min_sec: float
    prominence_iqr_factor: float

    n_segments: int
    n_segments_processed: int

    n_valid_signal_samples: int
    dt_median_s: float
    eps_move: float

    v_parallel_mean: float
    v_parallel_time_weighted: float
    v_xy_magnitude_mean: float
    v_xyz_magnitude_mean: float

    v_sig_mean: float
    v_sig_median: float
    v_sig_iqr: float

    prominence_threshold_mean: float
    min_peak_distance_samples_mean: float

    n_peak_candidates: int
    n_detected_steps_total: int


@dataclass
class GaitSignalResult:
    """
    Output of gait signal construction.
    """

    signal_df: pd.DataFrame
    step_events_df: pd.DataFrame
    diagnostics: GaitSignalDiagnostics


def _require_columns(
    df: pd.DataFrame,
    required_columns: list[str],
    context: str,
) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise GaitSignalError(
            f"Missing required column(s) for {context}: {missing}"
        )


def _safe_mean(values: list[float] | np.ndarray) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    return float(np.mean(clean))


def _safe_median(values: list[float] | np.ndarray) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    return float(np.median(clean))


def _safe_iqr(values: list[float] | np.ndarray) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]

    if clean.size == 0:
        return nan

    q75 = np.percentile(clean, 75)
    q25 = np.percentile(clean, 25)

    return float(q75 - q25)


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


def _compute_global_eps_move(trajectory_df: pd.DataFrame) -> float:
    """
    Compute small-motion threshold from horizontal displacement percentile.

    eps_move = P2(horizontal displacement)

    Used as a diagnostic and fallback threshold when segment direction is too small.
    """
    valid_df = trajectory_df.loc[trajectory_df["valid"] == True].copy()

    if valid_df.empty:
        return nan

    displacements: list[float] = []

    for _, segment_df in valid_df.dropna(subset=["segment_id"]).groupby("segment_id"):
        segment_df = segment_df.sort_values("time_s")

        if len(segment_df) < 2:
            continue

        xy = segment_df[["x", "y"]].to_numpy(dtype=float)
        dxy = np.diff(xy, axis=0)
        distance = np.linalg.norm(dxy, axis=1)

        distance = distance[np.isfinite(distance)]
        distance = distance[distance >= 0]

        displacements.extend(distance.tolist())

    if len(displacements) == 0:
        return nan

    return float(np.percentile(np.asarray(displacements, dtype=float), 2))


def _prepare_valid_trajectory(trajectory_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep valid trajectory rows with finite time and coordinates.
    """
    _require_columns(
        trajectory_df,
        ["time_s", "x", "y", "z", "valid", "segment_id"],
        context="gait signal trajectory input",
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


def _compute_segment_signal(
    segment_df: pd.DataFrame,
    segment_id: int | float,
    signal_mode: str,
    config: GaitSignalConfig,
    eps_move: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Build signal and detect peaks for one trajectory segment.

    Velocity is computed only within the segment, never across segment breaks.
    """
    segment_df = segment_df.sort_values("time_s").copy()

    if len(segment_df) < 2:
        empty_signal = pd.DataFrame()
        empty_steps = pd.DataFrame()

        segment_stats = {
            "n_signal_samples": 0,
            "dt_median_s": nan,
            "prominence_threshold": nan,
            "min_peak_distance_samples": nan,
            "n_peak_candidates": 0,
            "n_detected_steps": 0,
        }

        return empty_signal, empty_steps, segment_stats

    t = segment_df["time_s"].to_numpy(dtype=float)
    xyz = segment_df[["x", "y", "z"]].to_numpy(dtype=float)

    dt = np.diff(t)
    dxyz = np.diff(xyz, axis=0)

    valid_dt_mask = np.isfinite(dt) & (dt > 0)

    if valid_dt_mask.sum() == 0:
        empty_signal = pd.DataFrame()
        empty_steps = pd.DataFrame()

        segment_stats = {
            "n_signal_samples": 0,
            "dt_median_s": nan,
            "prominence_threshold": nan,
            "min_peak_distance_samples": nan,
            "n_peak_candidates": 0,
            "n_detected_steps": 0,
        }

        return empty_signal, empty_steps, segment_stats

    dt = dt[valid_dt_mask]
    dxyz = dxyz[valid_dt_mask]
    t_mid = (t[:-1] + t[1:]) / 2
    t_mid = t_mid[valid_dt_mask]

    velocity = dxyz / dt[:, None]

    vx = velocity[:, 0]
    vy = velocity[:, 1]
    vz = velocity[:, 2]

    v_xy_magnitude = np.sqrt(vx**2 + vy**2)
    v_xyz_magnitude = np.sqrt(vx**2 + vy**2 + vz**2)

    segment_delta_xy = xyz[-1, :2] - xyz[0, :2]
    segment_direction_norm = float(np.linalg.norm(segment_delta_xy))

    use_direction_projection = (
        np.isfinite(segment_direction_norm)
        and segment_direction_norm > 0
        and (
            not np.isfinite(eps_move)
            or segment_direction_norm > eps_move
        )
    )

    if use_direction_projection:
        direction_unit = segment_delta_xy / segment_direction_norm
        v_parallel = np.abs(vx * direction_unit[0] + vy * direction_unit[1])
    else:
        # Fallback when segment displacement is too small.
        v_parallel = v_xy_magnitude

    if signal_mode == "legacy_max_vparallel_vz":
        v_sig = np.maximum(v_parallel, np.abs(vz))
    elif signal_mode == "xyz_velocity_magnitude":
        v_sig = v_xyz_magnitude
    else:
        raise GaitSignalError(f"Unsupported signal mode: {signal_mode}")

    finite_signal_mask = (
        np.isfinite(t_mid)
        & np.isfinite(dt)
        & np.isfinite(v_parallel)
        & np.isfinite(v_xy_magnitude)
        & np.isfinite(v_xyz_magnitude)
        & np.isfinite(v_sig)
    )

    t_mid = t_mid[finite_signal_mask]
    dt = dt[finite_signal_mask]
    vx = vx[finite_signal_mask]
    vy = vy[finite_signal_mask]
    vz = vz[finite_signal_mask]
    v_parallel = v_parallel[finite_signal_mask]
    v_xy_magnitude = v_xy_magnitude[finite_signal_mask]
    v_xyz_magnitude = v_xyz_magnitude[finite_signal_mask]
    v_sig = v_sig[finite_signal_mask]

    if len(v_sig) == 0:
        empty_signal = pd.DataFrame()
        empty_steps = pd.DataFrame()

        segment_stats = {
            "n_signal_samples": 0,
            "dt_median_s": nan,
            "prominence_threshold": nan,
            "min_peak_distance_samples": nan,
            "n_peak_candidates": 0,
            "n_detected_steps": 0,
        }

        return empty_signal, empty_steps, segment_stats

    dt_median = _safe_median(dt)
    v_sig_iqr = _safe_iqr(v_sig)

    if not np.isfinite(dt_median) or dt_median <= 0:
        min_peak_distance_samples = 1
    else:
        min_peak_distance_samples = max(
            1,
            int(ceil(config.t_step_min_sec / dt_median)),
        )

    if not np.isfinite(v_sig_iqr):
        prominence_threshold = nan
    else:
        prominence_threshold = float(config.prominence_iqr_factor * v_sig_iqr)

    candidate_peaks, _ = find_peaks(
        v_sig,
        distance=min_peak_distance_samples,
    )

    if np.isfinite(prominence_threshold):
        detected_peaks, peak_properties = find_peaks(
            v_sig,
            distance=min_peak_distance_samples,
            prominence=prominence_threshold,
        )
    else:
        detected_peaks = np.asarray([], dtype=int)
        peak_properties = {}

    signal_df = pd.DataFrame(
        {
            "segment_id": segment_id,
            "sample_index": np.arange(len(v_sig), dtype=int),
            "time_s": t_mid,
            "dt_s": dt,
            "vx": vx,
            "vy": vy,
            "vz": vz,
            "v_parallel": v_parallel,
            "v_xy_magnitude": v_xy_magnitude,
            "v_xyz_magnitude": v_xyz_magnitude,
            "v_sig": v_sig,
            "is_peak_candidate": False,
            "is_detected_step": False,
        }
    )

    signal_df.loc[candidate_peaks, "is_peak_candidate"] = True
    signal_df.loc[detected_peaks, "is_detected_step"] = True

    step_events_df = signal_df.loc[detected_peaks, [
        "segment_id",
        "sample_index",
        "time_s",
        "v_sig",
    ]].copy()

    if len(step_events_df) > 0:
        prominences = peak_properties.get("prominences")

        if prominences is not None and len(prominences) == len(step_events_df):
            step_events_df["prominence"] = prominences
        else:
            step_events_df["prominence"] = pd.NA

    segment_stats = {
        "n_signal_samples": int(len(signal_df)),
        "dt_median_s": dt_median,
        "prominence_threshold": prominence_threshold,
        "min_peak_distance_samples": float(min_peak_distance_samples),
        "n_peak_candidates": int(len(candidate_peaks)),
        "n_detected_steps": int(len(detected_peaks)),
    }

    return signal_df, step_events_df, segment_stats


def build_gait_signal_from_trajectory(
    trajectory_df: pd.DataFrame,
    signal_mode: str,
    config: GaitSignalConfig,
) -> GaitSignalResult:
    """
    Build gait signal and detect step events from trajectory.

    Important:
    - Input is trajectory from Phase 4.
    - Velocity is computed per segment.
    - No velocity is computed across segment breaks.
    - This phase is still diagnostic, not final metric evaluation.
    """
    if signal_mode not in SUPPORTED_SIGNAL_MODES:
        raise GaitSignalError(f"Unsupported signal mode: {signal_mode}")

    valid_df = _prepare_valid_trajectory(trajectory_df)
    eps_move = _compute_global_eps_move(trajectory_df)

    n_segments = int(valid_df["segment_id"].nunique()) if not valid_df.empty else 0

    signal_frames: list[pd.DataFrame] = []
    step_event_frames: list[pd.DataFrame] = []
    segment_stats_list: list[dict] = []

    if not valid_df.empty:
        for segment_id, segment_df in valid_df.groupby("segment_id", sort=True):
            signal_df, step_events_df, segment_stats = _compute_segment_signal(
                segment_df=segment_df,
                segment_id=segment_id,
                signal_mode=signal_mode,
                config=config,
                eps_move=eps_move,
            )

            if not signal_df.empty:
                signal_frames.append(signal_df)

            if not step_events_df.empty:
                step_event_frames.append(step_events_df)

            segment_stats_list.append(segment_stats)

    if signal_frames:
        full_signal_df = pd.concat(signal_frames, ignore_index=True)
    else:
        full_signal_df = pd.DataFrame(
            columns=[
                "segment_id",
                "sample_index",
                "time_s",
                "dt_s",
                "vx",
                "vy",
                "vz",
                "v_parallel",
                "v_xy_magnitude",
                "v_xyz_magnitude",
                "v_sig",
                "is_peak_candidate",
                "is_detected_step",
            ]
        )

    if step_event_frames:
        step_events_df = pd.concat(step_event_frames, ignore_index=True)
    else:
        step_events_df = pd.DataFrame(
            columns=[
                "segment_id",
                "sample_index",
                "time_s",
                "v_sig",
                "prominence",
            ]
        )

    n_segments_processed = int(
        sum(stats["n_signal_samples"] > 0 for stats in segment_stats_list)
    )

    n_valid_signal_samples = int(len(full_signal_df))

    dt_values = (
        full_signal_df["dt_s"].to_numpy(dtype=float)
        if n_valid_signal_samples > 0
        else np.asarray([], dtype=float)
    )

    prominence_threshold_values = [
        float(stats["prominence_threshold"])
        for stats in segment_stats_list
        if np.isfinite(stats["prominence_threshold"])
    ]

    min_peak_distance_values = [
        float(stats["min_peak_distance_samples"])
        for stats in segment_stats_list
        if np.isfinite(stats["min_peak_distance_samples"])
    ]

    if n_valid_signal_samples > 0:
        v_parallel = full_signal_df["v_parallel"].to_numpy(dtype=float)
        v_xy_magnitude = full_signal_df["v_xy_magnitude"].to_numpy(dtype=float)
        v_xyz_magnitude = full_signal_df["v_xyz_magnitude"].to_numpy(dtype=float)
        v_sig = full_signal_df["v_sig"].to_numpy(dtype=float)
    else:
        v_parallel = np.asarray([], dtype=float)
        v_xy_magnitude = np.asarray([], dtype=float)
        v_xyz_magnitude = np.asarray([], dtype=float)
        v_sig = np.asarray([], dtype=float)

    diagnostics = GaitSignalDiagnostics(
        signal_mode=signal_mode,
        t_step_min_sec=config.t_step_min_sec,
        prominence_iqr_factor=config.prominence_iqr_factor,
        n_segments=n_segments,
        n_segments_processed=n_segments_processed,
        n_valid_signal_samples=n_valid_signal_samples,
        dt_median_s=_safe_median(dt_values),
        eps_move=eps_move,
        v_parallel_mean=_safe_mean(v_parallel),
        v_parallel_time_weighted=_safe_time_weighted_mean(v_parallel, dt_values),
        v_xy_magnitude_mean=_safe_mean(v_xy_magnitude),
        v_xyz_magnitude_mean=_safe_mean(v_xyz_magnitude),
        v_sig_mean=_safe_mean(v_sig),
        v_sig_median=_safe_median(v_sig),
        v_sig_iqr=_safe_iqr(v_sig),
        prominence_threshold_mean=_safe_mean(prominence_threshold_values),
        min_peak_distance_samples_mean=_safe_mean(min_peak_distance_values),
        n_peak_candidates=int(
            full_signal_df["is_peak_candidate"].sum()
            if n_valid_signal_samples > 0
            else 0
        ),
        n_detected_steps_total=int(len(step_events_df)),
    )

    return GaitSignalResult(
        signal_df=full_signal_df,
        step_events_df=step_events_df,
        diagnostics=diagnostics,
    )