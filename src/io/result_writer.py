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