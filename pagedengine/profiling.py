"""Named ranges for the step profiler (bench/step_profile.py).

Off unless PAGED_ENGINE_PROFILE_RANGES=1, so normal runs pay one attribute
check per range instead of a profiler call.
"""
from __future__ import annotations

import contextlib
import os

import torch

ENABLED = os.environ.get("PAGED_ENGINE_PROFILE_RANGES") == "1"
_NULL = contextlib.nullcontext()


def prange(name: str):
    return torch.profiler.record_function(name) if ENABLED else _NULL
