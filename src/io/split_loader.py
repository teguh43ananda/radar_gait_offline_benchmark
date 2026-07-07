from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_SPLIT_COLUMNS = [
    "subject_id",
    "split",
]

EXPECTED_SPLIT_MAP = {
    "A": "calibration",
    "B": "calibration",
    "C": "calibration",
    "D": "calibration",
    "E": "calibration",
    "F": "calibration",
    "G": "calibration",
    "H": "test",
    "I": "test",
    "J": "test",
}

ALLOWED_SPLITS = {
    "calibration",
    "test",
}


class SplitValidationError(ValueError):
    """Raised when split_definition.csv is invalid."""


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace from column names.
    """
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _require_columns(df: pd.DataFrame, required_columns: list[str], file_name: str) -> None:
    """
    Validate required columns.
    """
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise SplitValidationError(
            f"Missing required column(s) in {file_name}: {missing}"
        )


def load_split_definition(split_path: Path) -> pd.DataFrame:
    """
    Load and validate split_definition.csv.

    Expected fixed split:
    A-G = calibration
    H-J = test
    """
    split_path = Path(split_path)

    if not split_path.exists():
        raise FileNotFoundError(f"Split definition file not found: {split_path}")

    try:
        df = pd.read_csv(split_path)
    except pd.errors.EmptyDataError as exc:
        raise SplitValidationError(
            f"Split definition file is empty: {split_path}"
        ) from exc

    df = _normalize_column_names(df)
    _require_columns(df, REQUIRED_SPLIT_COLUMNS, split_path.name)

    df = df.copy()
    df["subject_id"] = df["subject_id"].astype(str).str.strip().str.upper()
    df["split"] = df["split"].astype(str).str.strip().str.lower()

    missing_values = {
        col: int((df[col].isna() | (df[col].astype(str).str.strip() == "")).sum())
        for col in REQUIRED_SPLIT_COLUMNS
    }
    missing_values = {k: v for k, v in missing_values.items() if v > 0}

    if missing_values:
        raise SplitValidationError(
            f"Missing/blank value(s) found in {split_path.name}: {missing_values}"
        )

    duplicated_subjects = df.loc[df["subject_id"].duplicated(), "subject_id"].unique()

    if len(duplicated_subjects) > 0:
        raise SplitValidationError(
            f"Duplicated subject_id(s) found in {split_path.name}: "
            f"{duplicated_subjects[:10].tolist()}"
        )

    unknown_splits = sorted(set(df["split"]) - ALLOWED_SPLITS)

    if unknown_splits:
        raise SplitValidationError(
            f"Unknown split value(s) in {split_path.name}: {unknown_splits}. "
            f"Allowed values: {sorted(ALLOWED_SPLITS)}"
        )

    actual_map = dict(zip(df["subject_id"], df["split"]))

    missing_subjects = sorted(set(EXPECTED_SPLIT_MAP) - set(actual_map))

    if missing_subjects:
        raise SplitValidationError(
            f"Missing expected subject(s) in {split_path.name}: {missing_subjects}"
        )

    mismatches = {
        subject: {
            "expected": expected_split,
            "actual": actual_map.get(subject),
        }
        for subject, expected_split in EXPECTED_SPLIT_MAP.items()
        if actual_map.get(subject) != expected_split
    }

    if mismatches:
        raise SplitValidationError(
            f"Split mismatch found in {split_path.name}: {mismatches}"
        )

    return df


def attach_split_to_manifest(
    manifest_df: pd.DataFrame,
    split_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach subject-level split information to manifest rows.
    """
    merged = manifest_df.merge(
        split_df,
        on="subject_id",
        how="left",
        validate="many_to_one",
    )

    missing_split_subjects = sorted(
        merged.loc[merged["split"].isna(), "subject_id"].unique().tolist()
    )

    if missing_split_subjects:
        raise SplitValidationError(
            f"Manifest contains subject(s) missing from split definition: "
            f"{missing_split_subjects}"
        )

    return merged


def summarize_split(df: pd.DataFrame) -> dict:
    """
    Create compact split summary.
    """
    return {
        "n_subjects": int(len(df)),
        "split_counts": {
            str(k): int(v) for k, v in df["split"].value_counts().to_dict().items()
        },
        "subjects_by_split": {
            split_name: sorted(df.loc[df["split"] == split_name, "subject_id"].tolist())
            for split_name in sorted(df["split"].unique())
        },
    }