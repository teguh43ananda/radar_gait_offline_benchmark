from __future__ import annotations

from dataclasses import dataclass
from math import nan
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_SPATIAL_COLUMNS = [
    "frame",
    "x",
    "y",
    "z",
]


class SpatialFilterError(ValueError):
    """Raised when spatial ROI filtering cannot be applied."""


@dataclass(frozen=True)
class SpatialRoiConfig:
    """
    Spatial ROI configuration.

    Current project decision:
    - Use X/Y ROI.
    - Do not filter Z by default.
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_filter_enabled: bool = False
    z_min: float | None = None
    z_max: float | None = None

    @staticmethod
    def from_dict(config: dict[str, Any]) -> "SpatialRoiConfig":
        """
        Build SpatialRoiConfig from YAML dictionary.
        """
        required_keys = [
            "x_min",
            "x_max",
            "y_min",
            "y_max",
            "z_filter_enabled",
        ]

        missing = [key for key in required_keys if key not in config]
        if missing:
            raise SpatialFilterError(
                f"Missing spatial ROI config key(s): {missing}"
            )

        z_filter_enabled = bool(config["z_filter_enabled"])

        z_min = config.get("z_min")
        z_max = config.get("z_max")

        if z_filter_enabled and (z_min is None or z_max is None):
            raise SpatialFilterError(
                "z_filter_enabled is true, but z_min or z_max is missing."
            )

        return SpatialRoiConfig(
            x_min=float(config["x_min"]),
            x_max=float(config["x_max"]),
            y_min=float(config["y_min"]),
            y_max=float(config["y_max"]),
            z_filter_enabled=z_filter_enabled,
            z_min=float(z_min) if z_min is not None else None,
            z_max=float(z_max) if z_max is not None else None,
        )


@dataclass(frozen=True)
class SpatialRoiDiagnostics:
    """
    Trial-level diagnostic for spatial ROI filtering.

    Important terminology:
    - N_raw_total: all raw points loaded from CSV.
    - N_finite_total: raw points with finite x/y/z.
    - N_roi_total: points remaining after ROI filtering.
    - N_retained is NOT used here. It belongs to GMF/DBSCAN output.
    """

    N_raw_total: int
    N_finite_total: int
    N_roi_total: int
    roi_retention_ratio: float

    frames_total: int
    frames_with_raw_points: int
    frames_with_finite_points: int
    frames_with_roi_points: int
    roi_valid_frame_rate: float

    x_min_observed: float
    x_max_observed: float
    y_min_observed: float
    y_max_observed: float
    z_min_observed: float
    z_max_observed: float


@dataclass
class SpatialRoiResult:
    """
    Output of spatial ROI filtering.
    """

    roi_df: pd.DataFrame
    diagnostics: SpatialRoiDiagnostics


def _require_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """
    Validate required columns.
    """
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise SpatialFilterError(
            f"Missing required column(s) for spatial ROI filtering: {missing}"
        )


def _safe_min(series: pd.Series) -> float:
    """
    Safe min for possibly empty numeric series.
    """
    clean = series.dropna()
    if clean.empty:
        return nan
    return float(clean.min())


def _safe_max(series: pd.Series) -> float:
    """
    Safe max for possibly empty numeric series.
    """
    clean = series.dropna()
    if clean.empty:
        return nan
    return float(clean.max())


def _count_unique_frames(frame_series: pd.Series) -> int:
    """
    Count unique valid frame IDs.
    """
    frame_numeric = pd.to_numeric(frame_series, errors="coerce")
    return int(frame_numeric.dropna().nunique())


def apply_spatial_roi_filter(
    df: pd.DataFrame,
    roi_config: SpatialRoiConfig,
) -> SpatialRoiResult:
    """
    Apply spatial ROI filtering to raw radar point cloud dataframe.

    This function:
    - does not mutate the input dataframe,
    - does not write to raw dataset files,
    - returns ROI dataframe and diagnostics.
    """
    _require_columns(df, REQUIRED_SPATIAL_COLUMNS)

    working_df = df.copy()

    for col in ["frame", "x", "y", "z"]:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")

    N_raw_total = int(len(working_df))
    frames_total = _count_unique_frames(working_df["frame"])
    frames_with_raw_points = frames_total

    finite_mask = (
        np.isfinite(working_df["x"].to_numpy())
        & np.isfinite(working_df["y"].to_numpy())
        & np.isfinite(working_df["z"].to_numpy())
    )

    finite_df = working_df.loc[finite_mask].copy()

    N_finite_total = int(len(finite_df))
    frames_with_finite_points = _count_unique_frames(finite_df["frame"])

    roi_mask = (
        (finite_df["x"] >= roi_config.x_min)
        & (finite_df["x"] <= roi_config.x_max)
        & (finite_df["y"] >= roi_config.y_min)
        & (finite_df["y"] <= roi_config.y_max)
    )

    if roi_config.z_filter_enabled:
        assert roi_config.z_min is not None
        assert roi_config.z_max is not None

        roi_mask = (
            roi_mask
            & (finite_df["z"] >= roi_config.z_min)
            & (finite_df["z"] <= roi_config.z_max)
        )

    roi_df = finite_df.loc[roi_mask].copy()

    N_roi_total = int(len(roi_df))
    frames_with_roi_points = _count_unique_frames(roi_df["frame"])

    roi_retention_ratio = (
        float(N_roi_total / N_raw_total) if N_raw_total > 0 else nan
    )

    roi_valid_frame_rate = (
        float(frames_with_roi_points / frames_total) if frames_total > 0 else nan
    )

    diagnostics = SpatialRoiDiagnostics(
        N_raw_total=N_raw_total,
        N_finite_total=N_finite_total,
        N_roi_total=N_roi_total,
        roi_retention_ratio=roi_retention_ratio,
        frames_total=frames_total,
        frames_with_raw_points=frames_with_raw_points,
        frames_with_finite_points=frames_with_finite_points,
        frames_with_roi_points=frames_with_roi_points,
        roi_valid_frame_rate=roi_valid_frame_rate,
        x_min_observed=_safe_min(finite_df["x"]),
        x_max_observed=_safe_max(finite_df["x"]),
        y_min_observed=_safe_min(finite_df["y"]),
        y_max_observed=_safe_max(finite_df["y"]),
        z_min_observed=_safe_min(finite_df["z"]),
        z_max_observed=_safe_max(finite_df["z"]),
    )

    return SpatialRoiResult(
        roi_df=roi_df,
        diagnostics=diagnostics,
    )