from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.preprocessing.dbscan_filter import DbscanConfig
from src.preprocessing.gmf import GmfConfig


PreprocessingMethod = Literal["GMF", "DBSCAN"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """
    Unified preprocessing configuration wrapper.

    This wrapper keeps GMF and DBSCAN configs under one interface
    so the benchmark runner can iterate over all preprocessing configs
    without hardcoding method-specific loops everywhere.
    """

    method: PreprocessingMethod
    config_id: str
    gmf_config: GmfConfig | None = None
    dbscan_config: DbscanConfig | None = None

    def __post_init__(self) -> None:
        if self.method == "GMF" and self.gmf_config is None:
            raise ValueError("GMF preprocessing config requires gmf_config.")

        if self.method == "DBSCAN" and self.dbscan_config is None:
            raise ValueError("DBSCAN preprocessing config requires dbscan_config.")

        if self.method == "GMF" and self.dbscan_config is not None:
            raise ValueError("GMF preprocessing config cannot contain dbscan_config.")

        if self.method == "DBSCAN" and self.gmf_config is not None:
            raise ValueError("DBSCAN preprocessing config cannot contain gmf_config.")


def build_gmf_grid_configs(gmf_grid_yaml: dict) -> list[PreprocessingConfig]:
    """
    Build all GMF grid configs from configs/gmf_grid.yaml.
    """
    if "N_min" not in gmf_grid_yaml:
        raise KeyError("Missing key in gmf_grid.yaml: N_min")

    if "alpha" not in gmf_grid_yaml:
        raise KeyError("Missing key in gmf_grid.yaml: alpha")

    configs: list[PreprocessingConfig] = []

    for N_min in gmf_grid_yaml["N_min"]:
        for alpha in gmf_grid_yaml["alpha"]:
            gmf_config = GmfConfig.from_dict(
                config=gmf_grid_yaml,
                N_min=int(N_min),
                alpha=float(alpha),
            )

            configs.append(
                PreprocessingConfig(
                    method="GMF",
                    config_id=gmf_config.config_id,
                    gmf_config=gmf_config,
                )
            )

    return configs


def build_dbscan_grid_configs(dbscan_grid_yaml: dict) -> list[PreprocessingConfig]:
    """
    Build all DBSCAN grid configs from configs/dbscan_grid.yaml.
    """
    if "eps" not in dbscan_grid_yaml:
        raise KeyError("Missing key in dbscan_grid.yaml: eps")

    if "min_samples" not in dbscan_grid_yaml:
        raise KeyError("Missing key in dbscan_grid.yaml: min_samples")

    configs: list[PreprocessingConfig] = []

    for eps in dbscan_grid_yaml["eps"]:
        for min_samples in dbscan_grid_yaml["min_samples"]:
            dbscan_config = DbscanConfig.from_dict(
                config=dbscan_grid_yaml,
                eps=float(eps),
                min_samples=int(min_samples),
            )

            configs.append(
                PreprocessingConfig(
                    method="DBSCAN",
                    config_id=dbscan_config.config_id,
                    dbscan_config=dbscan_config,
                )
            )

    return configs


def build_all_preprocessing_configs(
    gmf_grid_yaml: dict,
    dbscan_grid_yaml: dict,
) -> list[PreprocessingConfig]:
    """
    Build all preprocessing configs.

    Expected count:
    - GMF    : 3 N_min × 3 alpha = 9
    - DBSCAN : 3 eps × 3 min_samples = 9
    - Total  : 18
    """
    configs = []
    configs.extend(build_gmf_grid_configs(gmf_grid_yaml))
    configs.extend(build_dbscan_grid_configs(dbscan_grid_yaml))

    return configs