from __future__ import annotations

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.io.manifest_loader import load_trial_manifest, summarize_manifest
from src.io.radar_csv_loader import audit_radar_csv
from src.io.result_writer import (
    AUDIT_FILE_AVAILABILITY_COLUMNS,
    write_records_csv,
)
from src.io.split_loader import (
    attach_split_to_manifest,
    load_split_definition,
    summarize_split,
)
from src.pipeline.run_manager import (
    RunContext,
    append_run_log,
    resolve_project_path,
    write_json_file,
)


def _load_manifest_and_split(context: RunContext) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load manifest and split definition, then attach split to manifest.
    """
    metadata_root = resolve_project_path(
        context.project_root,
        context.paths_config["metadata_root"],
    )

    manifest_path = metadata_root / "trial_reference_manifest.csv"
    split_path = metadata_root / "split_definition.csv"

    manifest_df = load_trial_manifest(manifest_path)
    split_df = load_split_definition(split_path)
    manifest_with_split_df = attach_split_to_manifest(manifest_df, split_df)

    summary = {
        "run_id": context.run_id,
        "manifest_path": str(manifest_path),
        "split_path": str(split_path),
        "manifest": summarize_manifest(manifest_df),
        "split": summarize_split(split_df),
        "manifest_rows_by_split": {
            str(k): int(v)
            for k, v in manifest_with_split_df["split"]
            .value_counts()
            .to_dict()
            .items()
        },
        "manifest_rows_by_split_and_path_group": {
            f"{split_name}__{path_group}": int(count)
            for (split_name, path_group), count in manifest_with_split_df.groupby(
                ["split", "path_group"]
            ).size().to_dict().items()
        },
    }

    write_json_file(
        context.metadata_dir / "manifest_split_summary.json",
        summary,
    )

    return manifest_df, split_df, manifest_with_split_df


def run_dataset_audit(context: RunContext) -> dict:
    """
    Run full dataset audit.

    Current Phase 1C scope:
    - load manifest
    - load split
    - check every raw radar CSV in manifest
    - write audit_file_availability.csv
    """
    append_run_log(context, "Dataset audit started.")
    append_run_log(context, "Loading manifest and split definition.")

    manifest_df, split_df, manifest_with_split_df = _load_manifest_and_split(context)

    append_run_log(context, f"Manifest loaded: {len(manifest_df)} rows.")
    append_run_log(context, f"Split definition loaded: {len(split_df)} subjects.")

    audit_records = []

    for row in tqdm(
        manifest_with_split_df.itertuples(index=False),
        total=len(manifest_with_split_df),
        desc="Auditing raw CSV files",
    ):
        record = audit_radar_csv(
            run_id=context.run_id,
            trial_id=row.trial_id,
            subject_id=row.subject_id,
            eval_no=row.eval_no,
            raw_trial_no=row.raw_trial_no,
            raw_file_path=row.raw_file_path,
        )
        audit_records.append(record)

    audit_output_path = context.metadata_dir / "audit_file_availability.csv"

    audit_df = write_records_csv(
        records=audit_records,
        output_path=audit_output_path,
        columns=AUDIT_FILE_AVAILABILITY_COLUMNS,
    )

    status_counts = {
        str(k): int(v) for k, v in audit_df["status"].value_counts().to_dict().items()
    }

    audit_summary = {
        "run_id": context.run_id,
        "n_manifest_rows": int(len(manifest_with_split_df)),
        "n_audited_files": int(len(audit_df)),
        "status_counts": status_counts,
        "n_success": int((audit_df["status"] == "success").sum()),
        "n_failed": int((audit_df["status"] != "success").sum()),
        "audit_file": str(audit_output_path),
    }

    write_json_file(
        context.metadata_dir / "audit_summary.json",
        audit_summary,
    )

    append_run_log(context, f"Audit file written: {audit_output_path}")
    append_run_log(context, f"Audit status counts: {status_counts}")
    append_run_log(context, "Dataset audit completed.")

    return audit_summary