from __future__ import annotations

from dataclasses import dataclass
from math import nan
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


class DbscanError(ValueError):
    """Raised when DBSCAN preprocessing cannot be applied."""


@dataclass(frozen=True)
class DbscanConfig:
    """
    DBSCAN configuration.

    DBSCAN is used as a density-based non-parametric counterpart to GMF.
    """

    eps: float
    min_samples: int
    cluster_selection: str = "largest_cluster"

    @property
    def config_id(self) -> str:
        """
        Stable config ID for reporting.

        Examples:
        eps=0.15 -> E015
        eps=0.25 -> E025
        eps=0.35 -> E035
        """
        eps_tag = f"{int(round(self.eps * 100)):03d}"
        return f"DBSCAN_E{eps_tag}_MS{self.min_samples:03d}"

    @staticmethod
    def from_dict(
        config: dict[str, Any],
        eps: float,
        min_samples: int,
    ) -> "DbscanConfig":
        """
        Build DBSCAN config from YAML dictionary and selected grid values.
        """
        cluster_selection = config.get("cluster_selection", "largest_cluster")

        if cluster_selection != "largest_cluster":
            raise DbscanError(
                f"Unsupported DBSCAN cluster_selection: {cluster_selection}. "
                "Current benchmark supports only 'largest_cluster'."
            )

        return DbscanConfig(
            eps=float(eps),
            min_samples=int(min_samples),
            cluster_selection=str(cluster_selection),
        )


@dataclass
class DbscanFrameResult:
    """
    Result of DBSCAN on one frame.
    """

    frame: int
    valid: bool
    status: str
    error_message: str

    N_roi: int
    N_retained: int
    retained_point_ratio: float

    noise_ratio: float
    n_clusters: int
    selected_cluster_size: int

    centroid_x: float
    centroid_y: float
    centroid_z: float

    retained_df: pd.DataFrame


@dataclass(frozen=True)
class DbscanTrialDiagnostics:
    """
    Trial-level diagnostic for DBSCAN preprocessing.

    Important terminology:
    - N_roi_total: points after spatial ROI.
    - N_retained_total: points inside the selected/largest DBSCAN cluster.
    - retained_point_ratio: N_retained / N_roi.
    """

    config_id: str
    dbscan_eps: float
    dbscan_min_samples: int

    frames_total: int
    frames_roi_valid: int
    frames_dbscan_valid: int

    N_roi_total: int
    N_retained_total: int

    retained_point_ratio_mean: float
    retained_point_ratio_median: float

    noise_ratio_mean: float
    noise_ratio_median: float

    n_clusters_mean: float
    n_clusters_median: float

    dbscan_selected_cluster_size_mean: float

    dmu_med: float
    dmu_p95: float


@dataclass
class DbscanTrialResult:
    """
    Result of DBSCAN applied to one trial.
    """

    retained_df: pd.DataFrame
    frame_results: list[DbscanFrameResult]
    diagnostics: DbscanTrialDiagnostics


def _require_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise DbscanError(f"Missing required DBSCAN column(s): {missing}")


def _safe_mean(values: list[float]) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return nan
    return float(np.mean(clean))


def _safe_median(values: list[float]) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return nan
    return float(np.median(clean))


def _safe_percentile(values: list[float], percentile: float) -> float:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return nan
    return float(np.percentile(clean, percentile))


def apply_dbscan_to_frame(
    frame_df: pd.DataFrame,
    config: DbscanConfig,
) -> DbscanFrameResult:
    """
    Apply DBSCAN to one frame.

    Input must already be spatial-ROI-filtered points.
    """
    required_columns = [
        "frame",
        "x",
        "y",
        "z",
    ]
    _require_columns(frame_df, required_columns)

    if frame_df.empty:
        return DbscanFrameResult(
            frame=-1,
            valid=False,
            status="empty_frame",
            error_message="Frame dataframe is empty.",
            N_roi=0,
            N_retained=0,
            retained_point_ratio=nan,
            noise_ratio=nan,
            n_clusters=0,
            selected_cluster_size=0,
            centroid_x=nan,
            centroid_y=nan,
            centroid_z=nan,
            retained_df=frame_df.copy(),
        )

    frame_id = int(pd.to_numeric(frame_df["frame"], errors="coerce").dropna().iloc[0])
    working_df = frame_df.copy()

    for col in ["x", "y", "z"]:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")

    finite_mask = (
        np.isfinite(working_df["x"].to_numpy())
        & np.isfinite(working_df["y"].to_numpy())
        & np.isfinite(working_df["z"].to_numpy())
    )
    working_df = working_df.loc[finite_mask].copy()

    N_roi = int(len(working_df))

    if N_roi < config.min_samples:
        return DbscanFrameResult(
            frame=frame_id,
            valid=False,
            status="insufficient_roi_points",
            error_message=(
                f"N_roi={N_roi} is smaller than min_samples={config.min_samples}."
            ),
            N_roi=N_roi,
            N_retained=0,
            retained_point_ratio=0.0 if N_roi > 0 else nan,
            noise_ratio=nan,
            n_clusters=0,
            selected_cluster_size=0,
            centroid_x=nan,
            centroid_y=nan,
            centroid_z=nan,
            retained_df=working_df.iloc[0:0].copy(),
        )

    try:
        xyz = working_df[["x", "y", "z"]].to_numpy(dtype=float)

        labels = DBSCAN(
            eps=config.eps,
            min_samples=config.min_samples,
        ).fit_predict(xyz)

        working_df["_dbscan_label"] = labels

        unique_labels = sorted(set(labels.tolist()))
        cluster_labels = [label for label in unique_labels if label != -1]
        n_clusters = int(len(cluster_labels))

        noise_count = int(np.sum(labels == -1))
        noise_ratio = float(noise_count / N_roi) if N_roi > 0 else nan

        if n_clusters == 0:
            return DbscanFrameResult(
                frame=frame_id,
                valid=False,
                status="no_cluster",
                error_message="DBSCAN produced no non-noise cluster.",
                N_roi=N_roi,
                N_retained=0,
                retained_point_ratio=0.0,
                noise_ratio=noise_ratio,
                n_clusters=0,
                selected_cluster_size=0,
                centroid_x=nan,
                centroid_y=nan,
                centroid_z=nan,
                retained_df=working_df.iloc[0:0].copy(),
            )

        cluster_sizes = {
            label: int(np.sum(labels == label))
            for label in cluster_labels
        }

        selected_label = max(cluster_sizes, key=cluster_sizes.get)
        selected_cluster_size = int(cluster_sizes[selected_label])

        retained_df = working_df.loc[working_df["_dbscan_label"] == selected_label].copy()
        N_retained = int(len(retained_df))

        if N_retained < config.min_samples:
            return DbscanFrameResult(
                frame=frame_id,
                valid=False,
                status="insufficient_cluster_size",
                error_message=(
                    f"N_retained={N_retained} is smaller than "
                    f"min_samples={config.min_samples}."
                ),
                N_roi=N_roi,
                N_retained=N_retained,
                retained_point_ratio=float(N_retained / N_roi) if N_roi > 0 else nan,
                noise_ratio=noise_ratio,
                n_clusters=n_clusters,
                selected_cluster_size=selected_cluster_size,
                centroid_x=nan,
                centroid_y=nan,
                centroid_z=nan,
                retained_df=retained_df,
            )

        centroid = retained_df[["x", "y", "z"]].median(axis=0)
        retained_point_ratio = float(N_retained / N_roi) if N_roi > 0 else nan

        return DbscanFrameResult(
            frame=frame_id,
            valid=True,
            status="success",
            error_message="",
            N_roi=N_roi,
            N_retained=N_retained,
            retained_point_ratio=retained_point_ratio,
            noise_ratio=noise_ratio,
            n_clusters=n_clusters,
            selected_cluster_size=selected_cluster_size,
            centroid_x=float(centroid["x"]),
            centroid_y=float(centroid["y"]),
            centroid_z=float(centroid["z"]),
            retained_df=retained_df,
        )

    except Exception as exc:
        return DbscanFrameResult(
            frame=frame_id,
            valid=False,
            status="dbscan_failed",
            error_message=f"{type(exc).__name__}: {exc}",
            N_roi=N_roi,
            N_retained=0,
            retained_point_ratio=0.0 if N_roi > 0 else nan,
            noise_ratio=nan,
            n_clusters=0,
            selected_cluster_size=0,
            centroid_x=nan,
            centroid_y=nan,
            centroid_z=nan,
            retained_df=working_df.iloc[0:0].copy(),
        )


def _compute_centroid_jitter(
    frame_results: list[DbscanFrameResult],
) -> tuple[float, float]:
    """
    Compute dmu diagnostics from consecutive valid DBSCAN centroids.
    """
    valid_results = [
        result
        for result in frame_results
        if result.valid
        and np.isfinite(result.centroid_x)
        and np.isfinite(result.centroid_y)
        and np.isfinite(result.centroid_z)
    ]

    valid_results = sorted(valid_results, key=lambda item: item.frame)

    if len(valid_results) < 2:
        return nan, nan

    centroids = np.asarray(
        [
            [result.centroid_x, result.centroid_y, result.centroid_z]
            for result in valid_results
        ],
        dtype=float,
    )

    diffs = np.diff(centroids, axis=0)
    dmu = np.linalg.norm(diffs, axis=1)

    return float(np.median(dmu)), float(np.percentile(dmu, 95))


def apply_dbscan_to_trial(
    roi_df: pd.DataFrame,
    config: DbscanConfig,
) -> DbscanTrialResult:
    """
    Apply DBSCAN per frame to one ROI-filtered trial dataframe.
    """
    required_columns = [
        "frame",
        "x",
        "y",
        "z",
    ]
    _require_columns(roi_df, required_columns)

    if roi_df.empty:
        diagnostics = DbscanTrialDiagnostics(
            config_id=config.config_id,
            dbscan_eps=config.eps,
            dbscan_min_samples=config.min_samples,
            frames_total=0,
            frames_roi_valid=0,
            frames_dbscan_valid=0,
            N_roi_total=0,
            N_retained_total=0,
            retained_point_ratio_mean=nan,
            retained_point_ratio_median=nan,
            noise_ratio_mean=nan,
            noise_ratio_median=nan,
            n_clusters_mean=nan,
            n_clusters_median=nan,
            dbscan_selected_cluster_size_mean=nan,
            dmu_med=nan,
            dmu_p95=nan,
        )

        return DbscanTrialResult(
            retained_df=roi_df.copy(),
            frame_results=[],
            diagnostics=diagnostics,
        )

    working_df = roi_df.copy()
    working_df["frame"] = pd.to_numeric(working_df["frame"], errors="coerce")
    working_df = working_df.dropna(subset=["frame"]).copy()
    working_df["frame"] = working_df["frame"].astype(int)

    frame_results: list[DbscanFrameResult] = []

    for frame_id, frame_df in working_df.groupby("frame", sort=True):
        result = apply_dbscan_to_frame(frame_df, config)
        frame_results.append(result)

    retained_frames = [
        result.retained_df for result in frame_results if not result.retained_df.empty
    ]

    if retained_frames:
        retained_df = pd.concat(retained_frames, ignore_index=True)
    else:
        retained_df = working_df.iloc[0:0].copy()

    frames_total = int(working_df["frame"].nunique())
    frames_roi_valid = int(
        sum(result.N_roi >= config.min_samples for result in frame_results)
    )
    frames_dbscan_valid = int(sum(result.valid for result in frame_results))

    N_roi_total = int(sum(result.N_roi for result in frame_results))
    N_retained_total = int(sum(result.N_retained for result in frame_results))

    retained_ratios = [
        result.retained_point_ratio
        for result in frame_results
        if np.isfinite(result.retained_point_ratio)
    ]

    noise_ratios = [
        result.noise_ratio
        for result in frame_results
        if np.isfinite(result.noise_ratio)
    ]

    n_clusters_values = [
        result.n_clusters
        for result in frame_results
        if result.N_roi >= config.min_samples
    ]

    selected_cluster_sizes = [
        result.selected_cluster_size
        for result in frame_results
        if result.selected_cluster_size > 0
    ]

    dmu_med, dmu_p95 = _compute_centroid_jitter(frame_results)

    diagnostics = DbscanTrialDiagnostics(
        config_id=config.config_id,
        dbscan_eps=config.eps,
        dbscan_min_samples=config.min_samples,
        frames_total=frames_total,
        frames_roi_valid=frames_roi_valid,
        frames_dbscan_valid=frames_dbscan_valid,
        N_roi_total=N_roi_total,
        N_retained_total=N_retained_total,
        retained_point_ratio_mean=_safe_mean(retained_ratios),
        retained_point_ratio_median=_safe_median(retained_ratios),
        noise_ratio_mean=_safe_mean(noise_ratios),
        noise_ratio_median=_safe_median(noise_ratios),
        n_clusters_mean=_safe_mean(n_clusters_values),
        n_clusters_median=_safe_median(n_clusters_values),
        dbscan_selected_cluster_size_mean=_safe_mean(selected_cluster_sizes),
        dmu_med=dmu_med,
        dmu_p95=dmu_p95,
    )

    return DbscanTrialResult(
        retained_df=retained_df,
        frame_results=frame_results,
        diagnostics=diagnostics,
    )