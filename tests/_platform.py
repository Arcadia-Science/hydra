"""The reference platform: where retraining reproduces the released checkpoints bit for bit (README, Retraining)."""

import platform

import numpy as np
import pytest
import torch

REFERENCE = "macOS arm64, torch 2.12.0, numpy 2.4.4"
ON_REFERENCE = (platform.system() == "Darwin" and platform.machine() == "arm64"
                and torch.__version__.split("+")[0] == "2.12.0" and np.__version__ == "2.4.4")
ON_REFERENCE_PLATFORM = pytest.mark.skipif(
    not ON_REFERENCE,
    reason=f"exact float32 training results hold only on the reference platform ({REFERENCE}); see README, Retraining")
