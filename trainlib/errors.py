"""Error types used by trainlib.

Exit codes used by the launcher/worker entry points:

* 0  success
* 2  training/runtime error (including a gloo collective failure)
* 3  a peer rank was lost (heartbeat timeout) — survivors abort promptly
* 4  launcher supervision timeout / infrastructure failure
"""

from __future__ import annotations


class TrainLibError(RuntimeError):
    """Base class for all trainlib errors."""


class ConfigurationError(TrainLibError):
    """A :class:`~trainlib.config.TrainConfig` or caller-supplied object is invalid."""


class CheckpointError(TrainLibError):
    """A checkpoint cannot be written, found, validated or restored."""


class RankFailedError(TrainLibError):
    """Raised (or printed + ``os._exit``-ed) when a peer rank is presumed dead."""

    exit_code = 3


EXIT_OK = 0
EXIT_TRAIN_ERROR = 2
EXIT_RANK_FAILED = 3
EXIT_LAUNCHER_ERROR = 4
