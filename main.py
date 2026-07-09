from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline.benchmark_runner import run_dataset_audit
from src.pipeline.run_manager import append_run_log, create_run_context
from src.pipeline.calibration_runner import run_calibration
from src.pipeline.selection_runner import run_pipeline_selection
from src.pipeline.test_runner import run_locked_test
from src.pipeline.finalization_runner import run_finalization

VALID_MODES = [
    "audit",
    "calibration",
    "select",
    "test",
    "finalize",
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
        type=str,
        help=(
            "Existing run directory. Required for select, test, and robustness modes."
        ),
    )

    return parser.parse_args()

def run_select_mode(args) -> None:
    if args.run_dir is None:
        raise ValueError(
            "--run-dir is required for select mode. "
            "Example: python main.py --mode select --run-dir results/run_YYYYMMDD_HHMMSS"
        )

    selection_summary = run_pipeline_selection(Path(args.run_dir))

    print("\nPipeline selection completed.")
    print(f"Run directory: {selection_summary['run_dir']}")
    print(f"Selected pipelines file: {selection_summary['selected_pipelines_file']}")
    print(f"Number of selected pipelines: {selection_summary['n_selected_pipelines']}")

    print("\nSelected pipelines:")
    for item in selection_summary["selected_pipelines"]:
        print(
            f"- {item['selection_scope']}: "
            f"{item['method']} | {item['config_id']} | {item['signal_mode']}"
        )

def run_audit_mode(run_dir: str | None = None) -> None:
    """
    Phase 1C audit mode.

    Creates a run folder and audits:
    - manifest
    - split definition
    - raw radar CSV availability and basic structure
    """
    context = create_run_context(
        mode="audit",
        run_dir=Path(run_dir) if run_dir else None,
    )

    append_run_log(context, "Audit mode started.")
    audit_summary = run_dataset_audit(context)
    append_run_log(context, "Audit mode completed successfully.")

    print("\nAudit Phase 1C completed.")
    print(f"Run ID     : {context.run_id}")
    print(f"Run folder : {context.run_dir}")

    print("\nAudit summary:")
    print(f"- Manifest rows : {audit_summary['n_manifest_rows']}")
    print(f"- Audited files  : {audit_summary['n_audited_files']}")
    print(f"- Success        : {audit_summary['n_success']}")
    print(f"- Failed         : {audit_summary['n_failed']}")
    print(f"- Status counts  : {audit_summary['status_counts']}")

    print("\nGenerated files:")
    print(f"- {context.metadata_dir / 'run_metadata.json'}")
    print(f"- {context.metadata_dir / 'config_snapshot.yaml'}")
    print(f"- {context.metadata_dir / 'manifest_split_summary.json'}")
    print(f"- {context.metadata_dir / 'audit_file_availability.csv'}")
    print(f"- {context.metadata_dir / 'audit_summary.json'}")
    print(f"- {context.metadata_dir / 'roi_audit_sample.csv'}")
    print(f"- {context.metadata_dir / 'gmf_audit_sample.csv'}")  
    print(f"- {context.metadata_dir / 'dbscan_audit_sample.csv'}")  
    print(f"- {context.metadata_dir / 'preprocessing_grid_audit_sample.csv'}")
    print(f"- {context.metadata_dir / 'trajectory_audit_sample.csv'}")
    print(f"- {context.metadata_dir / 'gait_signal_audit_sample.csv'}")
    print(f"- {context.metadata_dir / 'gait_feature_audit_sample.csv'}")
    print(f"- {context.logs_dir / 'run_log.txt'}")

def run_calibration_mode(args) -> None:
    context = create_run_context(mode=args.mode)

    calibration_summary = run_calibration(context)

    print("\nCalibration completed.")
    print(f"Run ID: {context.run_id}")
    print(f"Run directory: {context.run_dir}")

    print("\nCalibration summary:")
    print(f"- Trials: {calibration_summary['n_trials']}")
    print(f"- Preprocessing configs: {calibration_summary['n_preprocessing_configs']}")
    print(f"- Signal modes: {calibration_summary['n_signal_modes']}")
    print(f"- Total tasks: {calibration_summary['n_total_tasks']}")
    print(f"- Status counts: {calibration_summary['status_counts']}")

    print("\nGenerated files:")
    print(f"- {context.run_dir / '01_main_trial_results.csv'}")
    print(f"- {context.run_dir / '02_pipeline_summary.csv'}")
    print(f"- {context.run_dir / 'diagnostics' / 'calibration_pipeline_diagnostics.csv'}")
    print(f"- {context.metadata_dir / 'calibration_summary.json'}")
    print(f"- {context.metadata_dir / 'run_metadata.json'}")
    print(f"- {context.metadata_dir / 'config_snapshot.yaml'}")
    print(f"- {context.logs_dir / 'run_log.txt'}")

def run_test_mode(args) -> None:
    if args.run_dir is None:
        raise ValueError(
            "--run-dir is required for test mode. "
            "Example: python main.py --mode test --run-dir results/run_YYYYMMDD_HHMMSS"
        )

    test_summary = run_locked_test(Path(args.run_dir))

    print("\nLocked test completed.")
    print(f"Run ID: {test_summary['run_id']}")
    print(f"Selected pipelines file: {test_summary['selected_pipelines_file']}")

    print("\nTest summary:")
    print(f"- Trials: {test_summary['n_trials']}")
    print(f"- Selected pipelines: {test_summary['n_selected_pipelines']}")
    print(f"- Total tasks: {test_summary['n_total_tasks']}")
    print(f"- Status counts: {test_summary['status_counts']}")

    print("\nSelected pipelines tested:")
    for item in test_summary["selected_pipelines"]:
        print(
            f"- {item['selection_scope']}: "
            f"{item['method']} | {item['config_id']} | {item['signal_mode']}"
        )

    print("\nGenerated files:")
    print(f"- {test_summary['test_trial_results_file']}")
    print(f"- {test_summary['test_pipeline_summary_file']}")
    print(f"- {test_summary['diagnostics_file']}")
    print(f"- {Path(args.run_dir) / 'metadata' / 'test_summary.json'}")

def run_finalize_mode(args) -> None:
    if args.run_dir is None:
        raise ValueError(
            "--run-dir is required for finalize mode. "
            "Example: python main.py --mode finalize --run-dir results/run_YYYYMMDD_HHMMSS"
        )

    finalization_summary = run_finalization(Path(args.run_dir))

    print("\nFinal offline consolidation completed.")
    print(f"Run directory: {finalization_summary['run_dir']}")

    print("\nMain realtime candidate:")
    candidate = finalization_summary["main_realtime_candidate"]
    print(
        f"- {candidate['method']} | "
        f"{candidate['config_id']} | "
        f"{candidate['signal_mode']}"
    )

    print("\nGenerated files:")
    print(f"- {finalization_summary['final_summary_file']}")
    print(f"- {finalization_summary['final_report_file']}")
    print(f"- {finalization_summary['final_locked_config_file']}")
    print(f"- {finalization_summary['realtime_candidate_config_file']}")
    print(f"- {Path(args.run_dir) / 'metadata' / 'finalization_summary.json'}")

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
    
    if args.mode == "calibration":
        run_calibration_mode(args)
        return
    
    if args.mode == "select":
        run_select_mode(args)
        return
    
    if args.mode == "test":
        run_test_mode(args)
        return
    
    if args.mode == "finalize":
        run_finalize_mode(args)
        return

    raise SystemExit(
        f"Mode '{args.mode}' is not implemented yet. "
        "Current implemented mode: audit."
    )


if __name__ == "__main__":
    main()