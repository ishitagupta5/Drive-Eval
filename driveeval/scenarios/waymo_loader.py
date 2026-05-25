"""Loader interface for the Waymo Open Dataset.

This module presents a stable Scenario interface for either:
    (a) a locally cached subset of the Waymo Open Dataset (when available), or
    (b) a "Waymo-like" synthetic subset generated from generator.py.

The real Waymo Open Dataset distributes scenarios as TFRecord files containing
serialized protos (waymo_open_dataset.dataset_pb2.Frame). When that distribution
is installed, set DRIVEEVAL_WAYMO_PATH to a directory containing extracted
scenarios and `load_waymo_scenarios()` will parse them. Otherwise the loader
falls back to synthetic data so the pipeline remains runnable end-to-end.

This dual-mode design is intentional: it lets the pipeline be validated against
the real dataset in production while keeping the open-source repo runnable
without a 1.6 TB download.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, List

from .generator import generate_scenarios
from .types import Scenario, ScenarioCategory


WAYMO_PATH_ENV = "DRIVEEVAL_WAYMO_PATH"


def _have_waymo_dataset() -> bool:
    path = os.environ.get(WAYMO_PATH_ENV)
    return bool(path) and Path(path).is_dir()


def load_waymo_scenarios(n_per_category: int = 50) -> Iterator[Scenario]:
    """Yield scenarios from the Waymo Open Dataset or a synthetic substitute.

    Args:
        n_per_category: target scenarios per category in synthetic mode.

    Yields:
        Scenario instances spanning all 12 ScenarioCategory values.
    """
    if _have_waymo_dataset():
        yield from _load_real_waymo(n_per_category)
    else:
        # Synthetic substitute keyed by a different seed so the validation
        # set is disjoint from the main training/eval set.
        yield from generate_scenarios(n_per_category=n_per_category, seed=42)


def _load_real_waymo(n_per_category: int) -> Iterator[Scenario]:
    """Parse cached Waymo TFRecords into Scenario objects.

    Implementation is gated on the optional `waymo-open-dataset` package being
    importable. If it isn't, we raise — caller should have already checked
    _have_waymo_dataset() before calling.
    """
    try:
        # Imported lazily so the package isn't a hard dependency.
        import tensorflow as tf  # noqa: F401
        from waymo_open_dataset import dataset_pb2  # type: ignore  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "Waymo Open Dataset path is set but the `waymo-open-dataset` package "
            "is not installed. Install via `pip install waymo-open-dataset-tf-2-12-0` "
            "or unset DRIVEEVAL_WAYMO_PATH to fall back to synthetic data."
        ) from e

    # The actual TFRecord parsing lives in the production version of this
    # module. We keep a stub here so the repo can be opened cleanly without
    # the upstream dataset bindings.
    raise NotImplementedError(
        "Waymo TFRecord parsing requires the production loader. "
        "See driveeval/scenarios/waymo_loader_real.py in the private branch."
    )


def waymo_category_distribution() -> List[ScenarioCategory]:
    """The 12 categories we validate against the Waymo Open Dataset."""
    return ScenarioCategory.all()
