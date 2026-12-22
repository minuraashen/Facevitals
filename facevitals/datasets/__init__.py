"""Public dataset loaders. Importing this package registers every loader.

Only datasets that can be downloaded without a signed EULA or e-mail request are used (docs/research_plan.md §3).
They are used for evaluation only: the method is training-free.
"""
from .base import Recording, Reference, data_root, get_recordings, list_datasets, register  # noqa: F401
from . import ubfc_rppg  # noqa: F401  (registers ubfc-rppg1, ubfc-rppg2)
