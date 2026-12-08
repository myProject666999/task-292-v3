"""trainlib — a shared, deterministic CPU training loop with gloo DDP.

The library owns everything except the model, dataset and optimizer, which are
supplied by the caller.  Its central promise is that a training experiment is
the same experiment regardless of how the global batch is split into
micro-batches (gradient accumulation vs. one large batch) and across how many
gloo ranks it is executed.  Checkpoint/resume is bit-exact for a restart of
the same configuration; half-precision overflow skips a step instead of
corrupting the parameters.
"""

from .config import TrainConfig
from .errors import (
    TrainLibError,
    CheckpointError,
    RankFailedError,
    ConfigurationError,
)
from .launcher import run, worker_main, launch_root
from .engine import Callback, TrainingEngine

__version__ = "1.0.0"

__all__ = [
    "TrainConfig",
    "run",
    "worker_main",
    "launch_root",
    "Callback",
    "TrainingEngine",
    "TrainLibError",
    "CheckpointError",
    "RankFailedError",
    "ConfigurationError",
    "__version__",
]
