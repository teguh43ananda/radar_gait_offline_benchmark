from __future__ import annotations

from dataclasses import dataclass
from math import nan
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2


class GmfError(ValueError):
    """Raised when GMF preprocessing cannot be applied."""


@dataclass(frozen=True)
class GmfConfig:
    """
    Gaussian Mahalanobis Filtering configuration.

    GMF is used as a weighted single-Gaussian approximation / elliptical
    inlier gate, not as a claim that radar point clouds are perfectly Gaussian.
    """

    N_min: int
    alpha: float
    snr_ref: float
    weight_min: float
    weight_max: float
    cov_eps: float
    refit: bool

    @property
    def chi2_threshold(self) -> float:
        """
        Chi-square threshold with df=3 because GMF uses x,y,z.
        """
        return float(chi2.ppf(self.alpha, df=3))

    @property
    def config_id(self) -> str:
        """
        Stable config ID for reporting.

        Examples:
        alpha=0.997 -> A0997
        alpha=0.990 -> A0990
        alpha=0.950 -> A0950
        """
        alpha_tag = f"{int(round(self.alpha * 1000)):04d}"
        return f"GMF_N{self.N_min:03d}_A{alpha_tag}"

    @staticmethod
    def from_dict(
        config: dict[str, Any],
        N_min: int,
        alpha: float,
    ) -> "GmfConfig":
        """
        Build GMF config from YAML dictionary and selected grid values.
        """
        required_keys = [
            "snr_ref",
            "weight_min",
            "weight_max",
            "cov_eps",
            "refit",
        ]

        missing = [key for key in required_keys if key not in config]
        if missing:
            raise GmfError(f"Missing GMF config key(s): {missing}")

        return GmfConfig(
            N_min=int(N_min),
            alpha=float(alpha),
            snr_ref=float(config["snr_ref"]),
            weight_min=float(config["weight_min"]),
            weight_max=float(config["weight_max"]),
            cov_eps=float(config["cov_eps"]),
            refit=bool(config["refit"]),
        )


@dataclass
class GmfFrameResult:
    """
    Result of GMF on one frame.
    """

    frame: int
    valid: bool
    status: str
    error_message: str

    N_roi: int
    N_retained: int
    retained_point_ratio: float
    gmf_conf: float

    centroid_x: float
    centroid_y: float
    centroid_z: float

    retained_df: pd.DataFrame


@dataclass(frozen=True)
class GmfTrialDiagnostics:
    """
    Trial-level diagnostic for GMF preprocessing.

    Important terminology:
    - N_roi_total: points after spatial ROI.
    - N_retained_total: GMF inlier points.
    - retained_point_ratio: N_retained / N_roi.
    """

    config_id: str
    gmf_N_min: int
    gmf_alpha: float
    gmf_chi2_threshold: float

    frames_total: int
    frames_roi_valid: int
    frames_gmf_valid: int

    N_roi_total: int
    N_retained_total: int

    retained_point_ratio_mean: float
    retained_point_ratio_median: float

    gmf_conf_mean: float
    gmf_conf_median: float

    dmu_med: float
    dmu_p95: float


@dataclass
class GmfTrialResult:
    """
    Result of GMF applied to one trial.
    """

    retained_df: pd.DataFrame
    frame_results: list[GmfFrameResult]
    diagnostics: GmfTrialDiagnostics


def _require_columns(df: pd.DataFrame, required_columns: list[str]) -> None:
    """
    Validate required columns.
    """
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise GmfError(f"Missing required GMF column(s): {missing}")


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


def _compute_snr_weights(snr_values: np.ndarray, config: GmfConfig) -> np.ndarray:
    """
    Compute clipped SNR soft weights.
    """
    snr = np.asarray(snr_values, dtype=float)

    weights = snr / config.snr_ref
    weights = np.clip(weights, config.weight_min, config.weight_max)

    # If something pathological happens, fall back to equal weights.
    if not np.isfinite(weights).all() or np.sum(weights) <= 0:
        weights = np.ones_like(snr, dtype=float)

    return weights


def _weighted_mean_cov(
    xyz: np.ndarray,
    weights: np.ndarray,
    cov_eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute weighted mean and covariance for xyz points.
    """
    weight_sum = float(np.sum(weights))

    if weight_sum <= 0:
        raise GmfError("Weight sum is zero; cannot fit weighted Gaussian.")

    normalized_weights = weights / weight_sum

    mean = np.sum(xyz * normalized_weights[:, None], axis=0)

    centered = xyz - mean
    cov = (centered * normalized_weights[:, None]).T @ centered

    cov = cov + float(cov_eps) * np.eye(3)

    return mean, cov


def _mahalanobis_squared(
    xyz: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
) -> np.ndarray:
    """
    Compute squared Mahalanobis distance.

    Uses solve when possible, pseudo-inverse fallback if needed.
    """
    centered = xyz - mean

    try:
        solved = np.linalg.solve(cov, centered.T).T
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.pinv(cov)
        solved = centered @ cov_inv.T

    d2 = np.sum(centered * solved, axis=1)

    return d2


def apply_gmf_to_frame(
    frame_df: pd.DataFrame,
    config: GmfConfig,
) -> GmfFrameResult:
    """
    Apply GMF to one frame.

    Input must already be spatial-ROI-filtered points.
    """
    required_columns = [
        "frame",
        "x",
        "y",
        "z",
        "SNR",
    ]
    _require_columns(frame_df, required_columns)

    if frame_df.empty:
        return GmfFrameResult(
            frame=-1,
            valid=False,
            status="empty_frame",
            error_message="Frame dataframe is empty.",
            N_roi=0,
            N_retained=0,
            retained_point_ratio=nan,
            gmf_conf=nan,
            centroid_x=nan,
            centroid_y=nan,
            centroid_z=nan,
            retained_df=frame_df.copy(),
        )

    frame_id = int(pd.to_numeric(frame_df["frame"], errors="coerce").dropna().iloc[0])
    working_df = frame_df.copy()

    for col in ["x", "y", "z", "SNR"]:
        working_df[col] = pd.to_numeric(working_df[col], errors="coerce")

    finite_mask = (
        np.isfinite(working_df["x"].to_numpy())
        & np.isfinite(working_df["y"].to_numpy())
        & np.isfinite(working_df["z"].to_numpy())
        & np.isfinite(working_df["SNR"].to_numpy())
    )
    working_df = working_df.loc[finite_mask].copy()

    N_roi = int(len(working_df))

    if N_roi < config.N_min:
        return GmfFrameResult(
            frame=frame_id,
            valid=False,
            status="insufficient_roi_points",
            error_message=(
                f"N_roi={N_roi} is smaller than N_min={config.N_min}."
            ),
            N_roi=N_roi,
            N_retained=0,
            retained_point_ratio=0.0 if N_roi > 0 else nan,
            gmf_conf=0.0 if N_roi > 0 else nan,
            centroid_x=nan,
            centroid_y=nan,
            centroid_z=nan,
            retained_df=working_df.iloc[0:0].copy(),
        )

    xyz = working_df[["x", "y", "z"]].to_numpy(dtype=float)
    snr = working_df["SNR"].to_numpy(dtype=float)

    try:
        weights = _compute_snr_weights(snr, config)
        mean, cov = _weighted_mean_cov(xyz, weights, config.cov_eps)
        d2 = _mahalanobis_squared(xyz, mean, cov)

        inlier_mask = d2 <= config.chi2_threshold
        retained_df = working_df.loc[inlier_mask].copy()

        N_retained = int(len(retained_df))

        if N_retained < config.N_min:
            return GmfFrameResult(
                frame=frame_id,
                valid=False,
                status="insufficient_inliers",
                error_message=(
                    f"N_retained={N_retained} is smaller than N_min={config.N_min}."
                ),
                N_roi=N_roi,
                N_retained=N_retained,
                retained_point_ratio=float(N_retained / N_roi) if N_roi > 0 else nan,
                gmf_conf=float(N_retained / N_roi) if N_roi > 0 else nan,
                centroid_x=nan,
                centroid_y=nan,
                centroid_z=nan,
                retained_df=retained_df,
            )

        # Optional refit is kept for consistency with the previous GMF design.
        # Retained points remain defined by the first inlier gate.
        if config.refit:
            retained_xyz = retained_df[["x", "y", "z"]].to_numpy(dtype=float)
            retained_snr = retained_df["SNR"].to_numpy(dtype=float)
            retained_weights = _compute_snr_weights(retained_snr, config)
            _mean_refit, _cov_refit = _weighted_mean_cov(
                retained_xyz,
                retained_weights,
                config.cov_eps,
            )

        centroid = retained_df[["x", "y", "z"]].median(axis=0)

        retained_point_ratio = float(N_retained / N_roi) if N_roi > 0 else nan

        return GmfFrameResult(
            frame=frame_id,
            valid=True,
            status="success",
            error_message="",
            N_roi=N_roi,
            N_retained=N_retained,
            retained_point_ratio=retained_point_ratio,
            gmf_conf=retained_point_ratio,
            centroid_x=float(centroid["x"]),
            centroid_y=float(centroid["y"]),
            centroid_z=float(centroid["z"]),
            retained_df=retained_df,
        )

    except Exception as exc:
        return GmfFrameResult(
            frame=frame_id,
            valid=False,
            status="gmf_failed",
            error_message=f"{type(exc).__name__}: {exc}",
            N_roi=N_roi,
            N_retained=0,
            retained_point_ratio=0.0 if N_roi > 0 else nan,
            gmf_conf=0.0 if N_roi > 0 else nan,
            centroid_x=nan,
            centroid_y=nan,
            centroid_z=nan,
            retained_df=working_df.iloc[0:0].copy(),
        )


def _compute_centroid_jitter(frame_results: list[GmfFrameResult]) -> tuple[float, float]:
    """
    Compute dmu diagnostics from consecutive valid GMF centroids.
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


def apply_gmf_to_trial(
    roi_df: pd.DataFrame,
    config: GmfConfig,
) -> GmfTrialResult:
    """
    Apply GMF per frame to one ROI-filtered trial dataframe.
    """
    required_columns = [
        "frame",
        "x",
        "y",
        "z",
        "SNR",
    ]
    _require_columns(roi_df, required_columns)

    if roi_df.empty:
        diagnostics = GmfTrialDiagnostics(
            config_id=config.config_id,
            gmf_N_min=config.N_min,
            gmf_alpha=config.alpha,
            gmf_chi2_threshold=config.chi2_threshold,
            frames_total=0,
            frames_roi_valid=0,
            frames_gmf_valid=0,
            N_roi_total=0,
            N_retained_total=0,
            retained_point_ratio_mean=nan,
            retained_point_ratio_median=nan,
            gmf_conf_mean=nan,
            gmf_conf_median=nan,
            dmu_med=nan,
            dmu_p95=nan,
        )

        return GmfTrialResult(
            retained_df=roi_df.copy(),
            frame_results=[],
            diagnostics=diagnostics,
        )

    working_df = roi_df.copy()
    working_df["frame"] = pd.to_numeric(working_df["frame"], errors="coerce")
    working_df = working_df.dropna(subset=["frame"]).copy()
    working_df["frame"] = working_df["frame"].astype(int)

    frame_results: list[GmfFrameResult] = []

    for frame_id, frame_df in working_df.groupby("frame", sort=True):
        result = apply_gmf_to_frame(frame_df, config)
        frame_results.append(result)

    retained_frames = [
        result.retained_df for result in frame_results if not result.retained_df.empty
    ]

    if retained_frames:
        retained_df = pd.concat(retained_frames, ignore_index=True)
    else:
        retained_df = working_df.iloc[0:0].copy()

    frames_total = int(working_df["frame"].nunique())
    frames_roi_valid = int(sum(result.N_roi >= config.N_min for result in frame_results))
    frames_gmf_valid = int(sum(result.valid for result in frame_results))

    N_roi_total = int(sum(result.N_roi for result in frame_results))
    N_retained_total = int(sum(result.N_retained for result in frame_results))

    retained_ratios = [
        result.retained_point_ratio
        for result in frame_results
        if np.isfinite(result.retained_point_ratio)
    ]

    gmf_conf_values = [
        result.gmf_conf
        for result in frame_results
        if np.isfinite(result.gmf_conf)
    ]

    dmu_med, dmu_p95 = _compute_centroid_jitter(frame_results)

    diagnostics = GmfTrialDiagnostics(
        config_id=config.config_id,
        gmf_N_min=config.N_min,
        gmf_alpha=config.alpha,
        gmf_chi2_threshold=config.chi2_threshold,
        frames_total=frames_total,
        frames_roi_valid=frames_roi_valid,
        frames_gmf_valid=frames_gmf_valid,
        N_roi_total=N_roi_total,
        N_retained_total=N_retained_total,
        retained_point_ratio_mean=_safe_mean(retained_ratios),
        retained_point_ratio_median=_safe_median(retained_ratios),
        gmf_conf_mean=_safe_mean(gmf_conf_values),
        gmf_conf_median=_safe_median(gmf_conf_values),
        dmu_med=dmu_med,
        dmu_p95=dmu_p95,
    )

    return GmfTrialResult(
        retained_df=retained_df,
        frame_results=frame_results,
        diagnostics=diagnostics,
    )