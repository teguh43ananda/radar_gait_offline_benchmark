from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


REQUIRED_RAW_COLUMNS = [
    "timestamp",
    "frame",
    "x",
    "y",
    "z",
    "doppler",
    "SNR",
]


STATUS_SUCCESS = "success"
STATUS_FILE_MISSING = "file_missing"
STATUS_READ_FAILED = "read_failed"
STATUS_MISSING_COLUMNS = "missing_required_columns"
STATUS_EMPTY_FILE = "empty_file"
STATUS_TIMESTAMP_PARSE_FAILED = "timestamp_parse_failed"
STATUS_UNEXPECTED_ERROR = "unexpected_error"


@dataclass(frozen=True)
class RadarCsvAudit:
    """
    One audit record for one raw radar CSV file.
    """

    run_id: str
    trial_id: str
    subject_id: str
    eval_no: int
    raw_trial_no: int
    raw_file_path: str
    file_exists: bool
    file_size_bytes: int
    has_required_columns: bool
    n_rows: int
    n_frames: int
    timestamp_parse_ok: bool
    status: str
    error_message: str


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strip whitespace from raw CSV column names.
    """
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _get_missing_columns(columns: list[str]) -> list[str]:
    """
    Return missing raw radar CSV columns.
    """
    return [col for col in REQUIRED_RAW_COLUMNS if col not in columns]


def _timestamp_parse_ok(timestamp_series: pd.Series) -> tuple[bool, int]:
    """
    Validate timestamp parsing.

    Expected timestamp example:
    15:14:33.558471

    Returns:
    - parse_ok
    - n_failed
    """
    timestamp_str = timestamp_series.astype(str).str.strip()

    parsed = pd.to_datetime(
        timestamp_str,
        format="%H:%M:%S.%f",
        errors="coerce",
    )

    n_failed = int(parsed.isna().sum())

    if n_failed == 0:
        return True, 0

    # Fallback parser for possible minor timestamp format variation.
    parsed_fallback = pd.to_datetime(
        timestamp_str,
        errors="coerce",
    )

    n_failed_fallback = int(parsed_fallback.isna().sum())

    return n_failed_fallback == 0, n_failed_fallback


def audit_radar_csv(
    run_id: str,
    trial_id: str,
    subject_id: str,
    eval_no: int,
    raw_trial_no: int,
    raw_file_path: str | Path,
) -> RadarCsvAudit:
    """
    Audit one raw radar CSV file.

    This function does not perform preprocessing.
    It only checks file existence, required columns, row/frame counts,
    and timestamp parseability.
    """
    path = Path(str(raw_file_path).strip())

    if not path.exists():
        return RadarCsvAudit(
            run_id=run_id,
            trial_id=str(trial_id),
            subject_id=str(subject_id),
            eval_no=int(eval_no),
            raw_trial_no=int(raw_trial_no),
            raw_file_path=str(path),
            file_exists=False,
            file_size_bytes=0,
            has_required_columns=False,
            n_rows=0,
            n_frames=0,
            timestamp_parse_ok=False,
            status=STATUS_FILE_MISSING,
            error_message=f"File not found: {path}",
        )

    file_size_bytes = path.stat().st_size

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return RadarCsvAudit(
            run_id=run_id,
            trial_id=str(trial_id),
            subject_id=str(subject_id),
            eval_no=int(eval_no),
            raw_trial_no=int(raw_trial_no),
            raw_file_path=str(path),
            file_exists=True,
            file_size_bytes=int(file_size_bytes),
            has_required_columns=False,
            n_rows=0,
            n_frames=0,
            timestamp_parse_ok=False,
            status=STATUS_EMPTY_FILE,
            error_message="CSV file is empty.",
        )
    except Exception as exc:
        return RadarCsvAudit(
            run_id=run_id,
            trial_id=str(trial_id),
            subject_id=str(subject_id),
            eval_no=int(eval_no),
            raw_trial_no=int(raw_trial_no),
            raw_file_path=str(path),
            file_exists=True,
            file_size_bytes=int(file_size_bytes),
            has_required_columns=False,
            n_rows=0,
            n_frames=0,
            timestamp_parse_ok=False,
            status=STATUS_READ_FAILED,
            error_message=f"Failed to read CSV: {type(exc).__name__}: {exc}",
        )

    try:
        df = _normalize_column_names(df)

        missing_columns = _get_missing_columns(list(df.columns))
        has_required_columns = len(missing_columns) == 0

        n_rows = int(len(df))

        if not has_required_columns:
            return RadarCsvAudit(
                run_id=run_id,
                trial_id=str(trial_id),
                subject_id=str(subject_id),
                eval_no=int(eval_no),
                raw_trial_no=int(raw_trial_no),
                raw_file_path=str(path),
                file_exists=True,
                file_size_bytes=int(file_size_bytes),
                has_required_columns=False,
                n_rows=n_rows,
                n_frames=0,
                timestamp_parse_ok=False,
                status=STATUS_MISSING_COLUMNS,
                error_message=f"Missing required columns: {missing_columns}",
            )

        if n_rows == 0:
            return RadarCsvAudit(
                run_id=run_id,
                trial_id=str(trial_id),
                subject_id=str(subject_id),
                eval_no=int(eval_no),
                raw_trial_no=int(raw_trial_no),
                raw_file_path=str(path),
                file_exists=True,
                file_size_bytes=int(file_size_bytes),
                has_required_columns=True,
                n_rows=0,
                n_frames=0,
                timestamp_parse_ok=False,
                status=STATUS_EMPTY_FILE,
                error_message="CSV has header but no data rows.",
            )

        frame_numeric = pd.to_numeric(df["frame"], errors="coerce")
        n_frames = int(frame_numeric.dropna().nunique())

        timestamp_ok, n_timestamp_failed = _timestamp_parse_ok(df["timestamp"])

        if not timestamp_ok:
            return RadarCsvAudit(
                run_id=run_id,
                trial_id=str(trial_id),
                subject_id=str(subject_id),
                eval_no=int(eval_no),
                raw_trial_no=int(raw_trial_no),
                raw_file_path=str(path),
                file_exists=True,
                file_size_bytes=int(file_size_bytes),
                has_required_columns=True,
                n_rows=n_rows,
                n_frames=n_frames,
                timestamp_parse_ok=False,
                status=STATUS_TIMESTAMP_PARSE_FAILED,
                error_message=(
                    f"Timestamp parsing failed for {n_timestamp_failed} row(s)."
                ),
            )

        return RadarCsvAudit(
            run_id=run_id,
            trial_id=str(trial_id),
            subject_id=str(subject_id),
            eval_no=int(eval_no),
            raw_trial_no=int(raw_trial_no),
            raw_file_path=str(path),
            file_exists=True,
            file_size_bytes=int(file_size_bytes),
            has_required_columns=True,
            n_rows=n_rows,
            n_frames=n_frames,
            timestamp_parse_ok=True,
            status=STATUS_SUCCESS,
            error_message="",
        )

    except Exception as exc:
        return RadarCsvAudit(
            run_id=run_id,
            trial_id=str(trial_id),
            subject_id=str(subject_id),
            eval_no=int(eval_no),
            raw_trial_no=int(raw_trial_no),
            raw_file_path=str(path),
            file_exists=True,
            file_size_bytes=int(file_size_bytes),
            has_required_columns=False,
            n_rows=0,
            n_frames=0,
            timestamp_parse_ok=False,
            status=STATUS_UNEXPECTED_ERROR,
            error_message=f"Unexpected audit error: {type(exc).__name__}: {exc}",
        )

class RadarCsvLoadError(ValueError):
    """Raised when a raw radar CSV cannot be loaded for processing."""


def load_radar_csv(file_path: str | Path) -> pd.DataFrame:
    """
    Load raw radar CSV for processing.

    This function only reads the raw file and returns a cleaned DataFrame.
    It never modifies the original raw CSV file.

    Required columns:
    timestamp, frame, x, y, z, doppler, SNR
    """
    path = Path(str(file_path).strip())

    if not path.exists():
        raise FileNotFoundError(f"Raw radar CSV file not found: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise RadarCsvLoadError(f"Raw radar CSV is empty: {path}") from exc
    except Exception as exc:
        raise RadarCsvLoadError(
            f"Failed to read raw radar CSV: {path}. "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    df = _normalize_column_names(df)

    missing_columns = _get_missing_columns(list(df.columns))
    if missing_columns:
        raise RadarCsvLoadError(
            f"Missing required raw CSV column(s) in {path}: {missing_columns}"
        )

    if len(df) == 0:
        raise RadarCsvLoadError(f"Raw radar CSV has no data rows: {path}")

    df = df.copy()

    numeric_columns = [
        "frame",
        "x",
        "y",
        "z",
        "doppler",
        "SNR",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = df["timestamp"].astype(str).str.strip()

    return df