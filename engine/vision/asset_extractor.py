"""Vision asset extractor for the optional spatial + CV layer.

Two ways to run:

* ``--mode mock_calibrated`` (default): a seeded NumPy stand-in for a detector. It draws
  synthetic "true" assets per H3 hex, simulates a detector with known recall and false
  positives, measures precision/recall on the grid's ``cv_holdout`` hexes, and calibrates
  the detected totals with a seeded bootstrap 95% CI. No model weights, no network, well
  under 2 s on a CPU. Its numbers are synthetic and must never be cited as real-world
  evidence.
* ``--mode model``: the Prithvi / SAM 3 adapters. They refuse to download anything: you
  pass a local weights path (``--weights`` or the env vars below), and torch and friends are
  imported only at that point. Real inference is not wired in yet, so ``detect`` raises
  NotImplementedError after the checks; the interface is here so an adapter can be filled
  in without touching the contract or the ingest script.

Output is a list of CVAssetInventory entries (aggregated counts, CIs, holdout scores) plus
per-hex calibrated count columns for the GeoParquet layer. No imagery goes into any JSON.

Usage:
    python pipelines/vision/asset_extractor.py [--mode mock_calibrated] [--model sam3] [--seed 7]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "contracts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from c1_world_state import CVAssetInventory, ConfidenceInterval  # noqa: E402

DEFAULT_SEED = 7
BOOTSTRAP_DRAWS = 400
CI_LEVEL = 0.95
MOCK_IMAGERY_VINTAGE = "2025"


# --------------------------------------------------------------------------- adapters
class WeightsUnavailableError(RuntimeError):
    """No local weights path was given or it does not exist. Adapters never download."""


class MissingDependencyError(RuntimeError):
    """An optional heavy dependency (torch, terratorch, sam3, ...) is not installed."""


@dataclass(frozen=True)
class HexDetections:
    """Raw per-hex detector output for one asset class (in memory only, never serialized)."""

    asset_class: str
    detected: Mapping[str, float]
    capacity_per_asset: Optional[float] = None
    capacity_unit: Optional[str] = None


class ModelAdapter(ABC):
    """Interface every vision backend implements."""

    model_name: str = "unnamed"
    weights_env: str = ""
    required_modules: tuple[str, ...] = ()

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        env = os.environ.get(self.weights_env) if self.weights_env else None
        self.weights_path = Path(weights_path) if weights_path else (Path(env) if env else None)
        self._loaded = False

    def load(self) -> None:
        """Check the local weights, force offline mode, then import heavy modules lazily."""
        if self.weights_path is None:
            raise WeightsUnavailableError(
                f"{self.model_name}: no local weights path. Pass --weights or set {self.weights_env}. "
                "This adapter never downloads weights."
            )
        if not self.weights_path.exists():
            raise WeightsUnavailableError(f"{self.model_name}: weights path {self.weights_path} does not exist.")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        for mod in self.required_modules:
            try:
                importlib.import_module(mod)
            except ImportError as e:
                raise MissingDependencyError(
                    f"{self.model_name} needs '{mod}', which is not in requirements.txt. "
                    "Install the vision stack in your own environment first."
                ) from e
        self._loaded = True

    @abstractmethod
    def detect(self, imagery_by_hex: Mapping[str, Path], asset_class: str) -> HexDetections:
        """Run the model over local imagery tiles keyed by H3 cell."""


class PrithviAdapter(ModelAdapter):
    """NASA/IBM Prithvi geospatial foundation model (segmentation head fine-tuned per asset class)."""

    model_name = "prithvi-eo"
    weights_env = "THINK_TANK_PRITHVI_WEIGHTS"
    required_modules = ("torch", "terratorch")

    def detect(self, imagery_by_hex: Mapping[str, Path], asset_class: str) -> HexDetections:
        if not self._loaded:
            self.load()
        raise NotImplementedError("Prithvi inference is not wired in yet; use --mode mock_calibrated.")


class Sam3Adapter(ModelAdapter):
    """Meta SAM 3 promptable concept segmentation (text prompt = asset class)."""

    model_name = "sam3"
    weights_env = "THINK_TANK_SAM3_WEIGHTS"
    required_modules = ("torch", "sam3")

    def detect(self, imagery_by_hex: Mapping[str, Path], asset_class: str) -> HexDetections:
        if not self._loaded:
            self.load()
        raise NotImplementedError("SAM 3 inference is not wired in yet; use --mode mock_calibrated.")


ADAPTERS: dict[str, type[ModelAdapter]] = {"prithvi": PrithviAdapter, "sam3": Sam3Adapter}


# --------------------------------------------------------------------------- mock_calibrated
@dataclass(frozen=True)
class MockAssetProfile:
    asset_class: str
    mean_per_km2: float          # expected true assets per km^2
    dispersion: float            # gamma shape for hex-to-hex heterogeneity
    recall: float                # simulated detector recall
    false_pos_per_km2: float     # simulated false positives per km^2
    capacity_per_asset: Optional[float] = None
    capacity_unit: Optional[str] = None


MOCK_PROFILES: tuple[MockAssetProfile, ...] = (
    MockAssetProfile("residential_building", 300.0, 2.0, 0.93, 12.0),
    MockAssetProfile("rooftop_solar_array", 18.0, 0.8, 0.82, 1.5, 6.5, "kW_dc"),
    MockAssetProfile("surface_parking_lot", 12.0, 1.2, 0.88, 2.0, 85.0, "parking_spaces"),
)


@dataclass
class ExtractionResult:
    inventories: list[CVAssetInventory]
    hex_columns: dict[str, np.ndarray] = field(default_factory=dict)


def count_column(asset_class: str) -> str:
    return f"cv_{asset_class}_count"


def _bootstrap_ratio_ci(tp: np.ndarray, det: np.ndarray, true: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile CI of the calibration factor precision/recall = sum(true)/sum(det) over holdout hexes."""
    n = len(tp)
    idx = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    det_s = det[idx].sum(axis=1)
    true_s = true[idx].sum(axis=1)
    ok = det_s > 0
    ratios = true_s[ok] / det_s[ok]
    alpha = (1.0 - CI_LEVEL) / 2.0
    return float(np.quantile(ratios, alpha)), float(np.quantile(ratios, 1.0 - alpha))


def extract_mock_calibrated(
    cells: Sequence[str],
    area_km2: Sequence[float],
    holdout: Sequence[bool],
    *,
    res: int,
    seed: int = DEFAULT_SEED,
    model: str = "sam3",
    source_id: str = "cv_mock_calibrated",
    aggregation: str = "h3_hex",
    profiles: Sequence[MockAssetProfile] = MOCK_PROFILES,
) -> ExtractionResult:
    """Seeded synthetic detector + holdout calibration. Deterministic for a given seed and grid."""
    if aggregation not in ("h3_hex", "region_total"):
        raise ValueError(f"aggregation must be h3_hex or region_total, got {aggregation}")
    area = np.asarray(area_km2, dtype=float)
    hold = np.asarray(holdout, dtype=bool)
    if not (len(cells) == len(area) == len(hold)):
        raise ValueError("cells, area_km2 and holdout must have the same length")
    if hold.sum() < 5:
        raise ValueError("need at least 5 holdout hexes to calibrate")

    result = ExtractionResult(inventories=[])
    for k, prof in enumerate(profiles):
        rng = np.random.default_rng([seed, k])
        intensity = rng.gamma(prof.dispersion, prof.mean_per_km2 / prof.dispersion, size=len(area)) * area
        true = rng.poisson(intensity).astype(float)
        tp = rng.binomial(true.astype(np.int64), prof.recall).astype(float)
        fp = rng.poisson(prof.false_pos_per_km2 * area).astype(float)
        det = tp + fp

        h_tp, h_det, h_true = tp[hold], det[hold], true[hold]
        precision = float(h_tp.sum() / h_det.sum()) if h_det.sum() else 0.0
        recall = float(h_tp.sum() / h_true.sum()) if h_true.sum() else 0.0
        factor = precision / recall if recall else 0.0
        lo_f, hi_f = _bootstrap_ratio_ci(h_tp, h_det, h_true, rng)

        total_det = float(det.sum())
        est = total_det * factor
        lo, hi = min(total_det * lo_f, est), max(total_det * hi_f, est)
        count_ci = ConfidenceInterval(lower=round(lo, 3), upper=round(hi, 3), level=CI_LEVEL,
                                      method=f"holdout_bootstrap_{BOOTSTRAP_DRAWS}")
        est = round(est, 3)

        cap_kwargs: dict = {}
        if prof.capacity_per_asset is not None:
            cap_kwargs = dict(
                estimated_usable_capacity=round(est * prof.capacity_per_asset, 3),
                capacity_unit=prof.capacity_unit,
                capacity_ci=ConfidenceInterval(
                    lower=round(count_ci.lower * prof.capacity_per_asset, 3),
                    upper=round(count_ci.upper * prof.capacity_per_asset, 3),
                    level=CI_LEVEL,
                    method="count_ci_x_mean_capacity",
                ),
            )

        result.inventories.append(CVAssetInventory(
            asset_class=prof.asset_class,
            detection_model=f"mock_calibrated[{model}]",
            imagery_vintage=MOCK_IMAGERY_VINTAGE,
            spatial_aggregation=aggregation,
            h3_resolution=res if aggregation == "h3_hex" else None,
            estimated_count=est,
            count_ci=count_ci,
            validation_precision=round(precision, 4),
            validation_recall=round(recall, 4),
            source_id=source_id,
            **cap_kwargs,
        ))
        if aggregation == "h3_hex":
            result.hex_columns[count_column(prof.asset_class)] = np.round(det * factor, 4)
    return result


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[list[str]] = None) -> int:
    from pipelines.geo.h3_grid_builder import DEFAULT_SEED as GRID_SEED, SEATTLE_BBOX, build_grid_frame, h3_column

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("mock_calibrated", "model"), default="mock_calibrated")
    ap.add_argument("--model", choices=sorted(ADAPTERS), default="sam3")
    ap.add_argument("--weights", type=Path, default=None, help="local weights path (model mode only)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--res", type=int, default=8)
    ap.add_argument("--aggregation", choices=("h3_hex", "region_total"), default="h3_hex")
    args = ap.parse_args(argv)

    if args.mode == "model":
        adapter = ADAPTERS[args.model](args.weights)
        try:
            adapter.load()
        except (WeightsUnavailableError, MissingDependencyError) as e:
            print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print("[FAIL] model mode needs local imagery tiles and is not wired in yet.", file=sys.stderr)
        return 1

    gdf = build_grid_frame(SEATTLE_BBOX, args.res, GRID_SEED)
    t0 = time.perf_counter()
    res = extract_mock_calibrated(
        gdf[h3_column(args.res)].tolist(), gdf["area_km2"].to_numpy(), gdf["cv_holdout"].to_numpy(),
        res=args.res, seed=args.seed, model=args.model, aggregation=args.aggregation,
    )
    elapsed = time.perf_counter() - t0
    print(json.dumps([inv.model_dump(exclude_none=True) for inv in res.inventories], indent=2))
    print(f"[mock_calibrated] {len(res.inventories)} inventories over {len(gdf)} hexes in {elapsed:.3f}s",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
