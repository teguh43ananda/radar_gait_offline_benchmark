from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline.run_manager import create_run_context, append_run_log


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
    Phase 1A audit skeleton.

    At this stage, audit mode only creates a run folder, config snapshot,
    run metadata, and log file.

    Full dataset audit will be added in the next phase.
    """
    context = create_run_context(
        mode="audit",
        run_dir=Path(run_dir) if run_dir else None,
    )

    append_run_log(context, "Audit mode started.")
    append_run_log(context, "Phase 1A skeleton completed successfully.")

    print("\nAudit skeleton completed.")
    print(f"Run ID     : {context.run_id}")
    print(f"Run folder : {context.run_dir}")
    print("\nGenerated files:")
    print(f"- {context.metadata_dir / 'run_metadata.json'}")
    print(f"- {context.metadata_dir / 'config_snapshot.yaml'}")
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