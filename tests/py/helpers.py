"""Shared constants for the Python tests."""
import os
import pathlib

SGR = pathlib.Path(__file__).resolve().parents[2]
ROOT = SGR.parent
BUILD = SGR / "build"
PY = "/home/sylab/miniconda3/envs/xplace/bin/python"
SGR_GPU = int(os.environ.get("SGR_GPU", "1"))
