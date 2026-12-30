"""HR v3: the chosen heart-rate method (docs/DECISIONS.md D90; diagram docs/architecture/hr-final-v3.svg).

Ported from the teammate's pipeline on ``main`` (commit ``a745a78``, package ``facevitals``). The signal code is
unchanged; what was left out is the pull toward a population mean HR and its confidence score, both fitted on
SRMC. References such as "docs/13" or "docs/14" in these modules mean the docs folder on ``main``.
"""

from facevitals.methods.hr_v3.live import LiveHR
from facevitals.methods.hr_v3.pipeline import load_config, run

__all__ = ["LiveHR", "load_config", "run"]
