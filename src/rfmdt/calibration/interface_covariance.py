"""Sensor-only prequential calibration for interface covariance candidates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from rfmdt.assimilation.interface_covariance import StructuredInterfaceCovariance


@dataclass(frozen=True)
class InterfaceCovarianceScore:
    candidate: StructuredInterfaceCovariance
    loglik: float
    mean_z: float
    std_z: float
    n_innov: int


def score_interface_covariances(
    run_candidate: Callable[[StructuredInterfaceCovariance], object],
    candidates: Iterable[StructuredInterfaceCovariance],
) -> list[InterfaceCovarianceScore]:
    """Replay commissioning data and rank candidates by predictive log likelihood.

    ``run_candidate`` must return an object exposing ``loglik`` and ``innov``.
    Gating should be disabled by the caller so the objective is not conditioned on
    candidate-dependent rejection decisions.
    """
    scores: list[InterfaceCovarianceScore] = []
    for candidate in candidates:
        run = run_candidate(candidate)
        z = np.asarray([record["z"] for record in run.innov], dtype=float)
        scores.append(
            InterfaceCovarianceScore(
                candidate=candidate,
                loglik=float(run.loglik),
                mean_z=float(np.mean(z)) if z.size else float("nan"),
                std_z=float(np.std(z)) if z.size else float("nan"),
                n_innov=int(z.size),
            )
        )
    scores.sort(key=lambda item: item.loglik, reverse=True)
    return scores


def best_interface_covariance(
    run_candidate: Callable[[StructuredInterfaceCovariance], object],
    candidates: Iterable[StructuredInterfaceCovariance],
) -> tuple[StructuredInterfaceCovariance, list[InterfaceCovarianceScore]]:
    scores = score_interface_covariances(run_candidate, candidates)
    if not scores:
        raise ValueError("at least one covariance candidate is required")
    return scores[0].candidate, scores
