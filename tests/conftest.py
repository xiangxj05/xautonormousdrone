"""Shared pytest fixtures for all test modules."""

from __future__ import annotations

import pathlib

import pytest


@pytest.fixture()
def repo_root() -> pathlib.Path:
    """Return the repository root (parent of tests/)."""
    return pathlib.Path(__file__).resolve().parent.parent
