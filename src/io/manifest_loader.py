from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


REQUIRED_MANIFEST_COLUMNS = [
    "trial_id",
    "subject_id",
    "eval_no",
    "raw_trial_no",
    "path_group",
    "path_name",
    "speed_label",
    "raw_file_path",
    "path_length_m",
    "duration_s",
    "manual_step_count",
    "ref_walking_speed_mps",
    "ref_mean_step_length_m",
    "reference_quality",
]

OPTIONAL_MANIFEST_COLUMNS = [
    "notes",
]

NUMERIC_MANIFEST_COLUMNS = [
    "eval_no",
    "raw_trial_no",
    "path_length_m",
    "duration_s",
    "manual_step_count",
    "ref_walking_speed_mps",
    "ref_mean_step_length_m",
]

ALLOWED_PATH_GROUPS = {
    "primary",
    "robustness",
    "excluded",
}


class ManifestValidationError(ValueError):
    """Raised when trial_reference_manifest.csv is invalid."""


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace from column names.
    """
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _require_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    file_name: str,
) -> None:
    """
    Validate that all required columns exist.
    """
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ManifestValidationError(
            f"Missing required column(s) in {file_name}: {missing}"
        )


def _ensure_optional_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add optional columns with empty string if they do not exist.
    """
    df = df.copy()

    for col in OPTIONAL_MANIFEST_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    return df


def _validate_no_missing_values(
    df: pd.DataFrame,
    columns: Iterable[str],
    file_name: str,
) -> None:
    """
    Validate that selected columns do not contain missing values.
    """
    missing_report: dict[str, int] = {}

    for col in columns:
        n_missing = int(df[col].isna().sum())
        n_blank = int((df[col].astype(str).str.strip() == "").sum())
        total_missing = n_missing + n_blank

        if total_missing > 0:
            missing_report[col] = total_missing

    if missing_report:
        raise ManifestValidationError(
            f"Missing/blank value(s) found in {file_name}: {missing_report}"
        )


def _coerce_numeric_columns(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    """
    Convert numeric manifest columns and validate conversion.
    """
    df = df.copy()

    for col in NUMERIC_MANIFEST_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")

        bad_mask = converted.isna()
        if bad_mask.any():
            bad_rows = df.loc[bad_mask, ["trial_id", "subject_id", col]].head(10)
            raise ManifestValidationError(
                f"Invalid numeric value in column '{col}' of {file_name}. "
                f"First problematic rows:\n{bad_rows.to_string(index=False)}"
            )

        df[col] = converted

    df["eval_no"] = df["eval_no"].astype(int)
    df["raw_trial_no"] = df["raw_trial_no"].astype(int)
    df["manual_step_count"] = df["manual_step_count"].astype(int)

    return df


def _validate_positive_references(df: pd.DataFrame, file_name: str) -> None:
    """
    Validate positive reference values.
    """
    positive_columns = [
        "path_length_m",
        "duration_s",
        "manual_step_count",
        "ref_walking_speed_mps",
        "ref_mean_step_length_m",
    ]

    bad_report: dict[str, int] = {}

    for col in positive_columns:
        n_bad = int((df[col] <= 0).sum())
        if n_bad > 0:
            bad_report[col] = n_bad

    if bad_report:
        raise ManifestValidationError(
            f"Non-positive value(s) found in {file_name}: {bad_report}"
        )


def _normalize_manifest_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize selected string values for consistent downstream processing.
    """
    df = df.copy()

    df["trial_id"] = df["trial_id"].astype(str).str.strip()
    df["subject_id"] = df["subject_id"].astype(str).str.strip().str.upper()
    df["path_group"] = df["path_group"].astype(str).str.strip().str.lower()
    df["path_name"] = df["path_name"].astype(str).str.strip()
    df["speed_label"] = df["speed_label"].astype(str).str.strip().str.lower()
    df["raw_file_path"] = df["raw_file_path"].astype(str).str.strip()
    df["reference_quality"] = df["reference_quality"].astype(str).str.strip()

    if "notes" in df.columns:
        df["notes"] = df["notes"].fillna("").astype(str)

    return df


def _validate_manifest_logic(df: pd.DataFrame, file_name: str) -> None:
    """
    Validate manifest-specific logic.
    """
    duplicated_trial_ids = df.loc[df["trial_id"].duplicated(), "trial_id"].unique()

    if len(duplicated_trial_ids) > 0:
        raise ManifestValidationError(
            f"Duplicated trial_id(s) found in {file_name}: "
            f"{duplicated_trial_ids[:10].tolist()}"
        )

    unknown_path_groups = sorted(set(df["path_group"]) - ALLOWED_PATH_GROUPS)

    if unknown_path_groups:
        raise ManifestValidationError(
            f"Unknown path_group value(s) in {file_name}: {unknown_path_groups}. "
            f"Allowed values: {sorted(ALLOWED_PATH_GROUPS)}"
        )


def load_trial_manifest(manifest_path: Path) -> pd.DataFrame:
    """
    Load and validate trial_reference_manifest.csv.

    Returns a cleaned pandas DataFrame.
    """
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    try:
        df = pd.read_csv(manifest_path)
    except pd.errors.EmptyDataError as exc:
        raise ManifestValidationError(
            f"Manifest file is empty: {manifest_path}"
        ) from exc

    df = _normalize_column_names(df)
    _require_columns(df, REQUIRED_MANIFEST_COLUMNS, manifest_path.name)

    df = _ensure_optional_columns(df)
    df = _normalize_manifest_values(df)

    _validate_no_missing_values(
        df=df,
        columns=REQUIRED_MANIFEST_COLUMNS,
        file_name=manifest_path.name,
    )

    df = _coerce_numeric_columns(df, manifest_path.name)

    _validate_positive_references(df, manifest_path.name)
    _validate_manifest_logic(df, manifest_path.name)

    return df


def summarize_manifest(df: pd.DataFrame) -> dict:
    """
    Create a compact summary dictionary for manifest audit.
    """
    return {
        "n_trials": int(len(df)),
        "n_subjects": int(df["subject_id"].nunique()),
        "subjects": sorted(df["subject_id"].unique().tolist()),
        "path_group_counts": {
            str(k): int(v) for k, v in df["path_group"].value_counts().to_dict().items()
        },
        "speed_label_counts": {
            str(k): int(v) for k, v in df["speed_label"].value_counts().to_dict().items()
        },
    }