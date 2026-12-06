"""Record software/CPU context without collecting credentials or environment secrets."""

import importlib.metadata
import os
import platform
import subprocess
import sys

import numpy as np


def environment() -> dict:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    versions = {}
    for package in ("numpy", "torch", "learnedfilter"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    try:
        cpu = subprocess.check_output(["lscpu", "--json"], text=True)
    except (OSError, subprocess.CalledProcessError):
        cpu = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "git_revision": revision,
        "git_dirty": dirty,
        "lscpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "thread_settings": {
            key: os.environ.get(key)
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "numpy_version": np.__version__,
    }
