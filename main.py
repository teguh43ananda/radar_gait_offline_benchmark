from __future__ import annotations

import argparse
from pathlib import Path

from src.io.manifest_loader import load_trial_manifest, summarize_manifest
from src.io.split_loader import (
    attach_split_to_manifest,
    load_split_definition,
    summarize_split,
)
from src.pipeline.run_manager import (
    append_run_log,
    create_run_context,
    resolve_project_path,
    write_json_file,
)


VALID_MODES = [
    "audit",
    "calibration",
    "select",
    "test",
    "robustness",
    "all",
]

MODES_REQUIRING_EXISTING_RUN_DIR = {
    "select",
    "test",
    "robustness",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Radar gait offline benchmark runner."
    )

    parser.add_argument(
        "--mode",
        required=True,
        choices=VALID_MODES,
        help="Execution mode.",
    )

    parser.add_argument(
        "--run-dir",
        default=None,
        help=(
            "Existing run directory. Required for select, test, and robustness modes."
        ),
    )

    return parser.parse_args()


def run_audit_mode(run_dir: str | None = None) -> None:
    """
    Phase 1B audit.

    Current scope:
    - create run folder
    - save config snapshot
    - load trial_reference_manifest.csv
    - load split_definition.csv
    - attach split to manifest
    - save manifest/split summary

    Raw radar CSV audit will be added in Phase 1C.
    """
    context = create_run_context(
        mode="audit",
        run_dir=Path(run_dir) if run_dir else None,
    )

    append_run_log(context, "Audit mode started.")
    append_run_log(context, "Phase 1B: loading manifest and split definition.")

    metadata_root = resolve_project_path(
        context.project_root,
        context.paths_config["metadata_root"],
    )

    manifest_path = metadata_root / "trial_reference_manifest.csv"
    split_path = metadata_root / "split_definition.csv"

    try:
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

        append_run_log(
            context,
            f"Loaded manifest successfully: {len(manifest_df)} rows.",
        )
        append_run_log(
            context,
            f"Loaded split definition successfully: {len(split_df)} subjects.",
        )
        append_run_log(
            context,
            "Phase 1B completed successfully.",
        )

    except Exception as exc:
        append_run_log(context, f"Phase 1B failed: {type(exc).__name__}: {exc}")
        raise

    print("\nAudit Phase 1B completed.")
    print(f"Run ID     : {context.run_id}")
    print(f"Run folder : {context.run_dir}")

    print("\nLoaded metadata:")
    print(f"- Manifest rows : {len(manifest_df)}")
    print(f"- Subjects      : {sorted(manifest_df['subject_id'].unique().tolist())}")
    print(f"- Split subjects: {len(split_df)}")

    print("\nGenerated files:")
    print(f"- {context.metadata_dir / 'run_metadata.json'}")
    print(f"- {context.metadata_dir / 'config_snapshot.yaml'}")
    print(f"- {context.metadata_dir / 'manifest_split_summary.json'}")
    print(f"- {context.logs_dir / 'run_log.txt'}")


def main() -> None:
    args = parse_args()

    if args.mode in MODES_REQUIRING_EXISTING_RUN_DIR and not args.run_dir:
        raise SystemExit(
            f"--mode {args.mode} requires --run-dir because it must use "
            "an existing calibration run folder."
        )

    if args.mode == "audit":
        run_audit_mode(run_dir=args.run_dir)
        return

    raise SystemExit(
        f"Mode '{args.mode}' is not implemented yet. "
        "Current implemented mode: audit."
    )


if __name__ == "__main__":
    main()