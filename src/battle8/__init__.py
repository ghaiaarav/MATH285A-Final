"""Battle of the Eight: Stochastic Learning Under Computational and Information Constraints."""

from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA_VERSION = 1

ALGORITHM_METADATA = {
    "sfp": {"id": "sfp", "name": "Stochastic Fictitious Play", "abbr": "SFP", "color": "blue", "hex": "#2563EB"},
    "sa": {"id": "sa", "name": "Simulated Annealing", "abbr": "SA", "color": "orange", "hex": "#EA580C"},
    "ga": {"id": "ga", "name": "Genetic Algorithm", "abbr": "GA", "color": "green", "hex": "#16A34A"},
    "sgd": {"id": "sgd", "name": "Policy Gradient (SGD)", "abbr": "SGD", "color": "cyan", "hex": "#0891B2"},
    "mc": {"id": "mc", "name": "Monte Carlo Search", "abbr": "MC", "color": "purple", "hex": "#9333EA"},
    "mh": {"id": "mh", "name": "Metropolis-Hastings", "abbr": "MH", "color": "magenta", "hex": "#DB2777"},
    "cem": {"id": "cem", "name": "Cross-Entropy Method", "abbr": "CEM", "color": "gold", "hex": "#CA8A04"},
    "mab": {"id": "mab", "name": "Multi-Armed Bandit", "abbr": "MAB", "color": "teal", "hex": "#0D9488"},
}


def canonical_json(obj: Any) -> str:
    """Serialize any JSON-compatible object deterministically."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_hash(obj: Any) -> str:
    """Compute a stable SHA-256 hex digest for a JSON-serializable object."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:16]
