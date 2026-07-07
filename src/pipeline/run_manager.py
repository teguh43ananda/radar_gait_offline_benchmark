from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunContext:
    """
    Holds all important paths and metadata for a single experiment run.
    """

    run_id: str
    mode: str
    created_at: str
    project_root: Path
    run_dir: Path
    metadata_dir: Path
    logs_dir: Path
    paths_config: dict[str, Any]


def load_yaml_file(path: Path) -> dict[str, Any]:
    """
    Load a YAML file as dictionary.

    Returns an empty dictionary if the file exists but is empty.
    Raises FileNotFoundError if the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"YAML config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return data or {}


def load_paths_config(project_root: Path) -> tuple[dict[str, Any], Path]:
    """
    Load local path config if available. Otherwise, fallback to example config.

    Priority:
    1. configs/paths.local.yaml
    2. configs/paths.example.yaml
    """
    configs_dir = project_root / "configs"
    local_path = configs_dir / "paths.local.yaml"
    example_path = configs_dir / "paths.example.yaml"

    if local_path.exists():
        return load_yaml_file(local_path), local_path

    return load_yaml_file(example_path), example_path


def resolve_project_path(project_root: Path, maybe_relative_path: str | Path) -> Path:
    """
    Resolve a path.

    If the path is relative, resolve it from project root.
    If it is absolute, keep it absolute.
    """
    path = Path(maybe_relative_path)

    if path.is_absolute():
        return path

    return project_root / path


def collect_config_snapshot(project_root: Path, paths_config_source: Path) -> dict[str, Any]:
    """
    Collect all YAML config files into one snapshot dictionary.

    This snapshot is saved inside each run folder so the run remains traceable
    even if config files are edited later.
    """
    configs_dir = project_root / "configs"

    snapshot: dict[str, Any] = {
        "snapshot_created_at": datetime.now().isoformat(timespec="seconds"),
        "paths_config_source": str(paths_config_source),
        "configs": {},
    }

    for config_path in sorted(configs_dir.glob("*.yaml")):
        snapshot["configs"][config_path.name] = load_yaml_file(config_path)

    return snapshot


def write_yaml_file(path: Path, data: dict[str, Any]) -> None:
    """
    Write dictionary to YAML file.
    """
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def write_json_file(path: Path, data: dict[str, Any]) -> None:
    """
    Write dictionary to JSON file.
    """
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def append_run_log(context: RunContext, message: str) -> None:
    """
    Append one line to run log.
    """
    timestamp = datetime.now().isoformat(timespec="seconds")
    log_path = context.logs_dir / "run_log.txt"

    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {message}\n")


def create_run_context(
    mode: str,
    project_root: Path | None = None,
    run_dir: Path | None = None,
) -> RunContext:
    """
    Create a new run context.

    If run_dir is None, a new timestamped run folder is created.
    If run_dir is provided, that folder is used.
    """
    if project_root is None:
        project_root = Path.cwd()

    project_root = project_root.resolve()

    paths_config, paths_config_source = load_paths_config(project_root)

    if "results_root" not in paths_config:
        raise KeyError("Missing required key in paths config: results_root")

    results_root = resolve_project_path(project_root, paths_config["results_root"])

    created_at = datetime.now().isoformat(timespec="seconds")

    if run_dir is None:
        run_id = "run_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = results_root / run_id
    else:
        run_dir = resolve_project_path(project_root, run_dir)
        run_id = run_dir.name

    metadata_dir = run_dir / "metadata"
    logs_dir = run_dir / "logs"

    metadata_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    context = RunContext(
        run_id=run_id,
        mode=mode,
        created_at=created_at,
        project_root=project_root,
        run_dir=run_dir,
        metadata_dir=metadata_dir,
        logs_dir=logs_dir,
        paths_config=paths_config,
    )

    config_snapshot = collect_config_snapshot(project_root, paths_config_source)
    write_yaml_file(metadata_dir / "config_snapshot.yaml", config_snapshot)

    run_metadata = asdict(context)
    run_metadata["project_root"] = str(context.project_root)
    run_metadata["run_dir"] = str(context.run_dir)
    run_metadata["metadata_dir"] = str(context.metadata_dir)
    run_metadata["logs_dir"] = str(context.logs_dir)

    write_json_file(metadata_dir / "run_metadata.json", run_metadata)

    append_run_log(context, f"Created run context for mode={mode}")
    append_run_log(context, f"Run directory: {context.run_dir}")
    append_run_log(context, f"Paths config source: {paths_config_source}")

    return context