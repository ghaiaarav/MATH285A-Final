"""Learner registry supporting incremental Track A + Track B availability."""

from __future__ import annotations

from typing import Callable

from .base import Learner


def _try_import() -> dict[str, Callable[[], Learner]]:
    factories: dict[str, Callable[[], Learner]] = {}
    specs = [
        ("sfp", ".sfp", "StochasticFictitiousPlayLearner"),
        ("sa", ".sa", "SimulatedAnnealingLearner"),
        ("ga", ".ga", "GeneticAlgorithmLearner"),
        ("sgd", ".sgd", "PolicyGradientSGDLearner"),
        ("mc", ".mc", "MonteCarloSearchLearner"),
        ("mh", ".mh", "MetropolisHastingsLearner"),
        ("cem", ".cem", "CrossEntropyMethodLearner"),
        ("mab", ".mab", "MultiArmedBanditLearner"),
    ]
    for key, mod_name, cls_name in specs:
        try:
            mod = __import__(f"{__package__}{mod_name}", fromlist=[cls_name])
            cls = getattr(mod, cls_name)
            factories[key] = cls
        except (ImportError, AttributeError):
            pass
    return factories


def make_learner(learner_id: str) -> Learner:
    factories = _try_import()
    if learner_id not in factories:
        raise ImportError(f"Learner {learner_id!r} is not available (available: {sorted(factories)})")
    return factories[learner_id]()


def available_learners() -> list[str]:
    return sorted(_try_import().keys())
