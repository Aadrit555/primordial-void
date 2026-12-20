"""Smoke tests for package installation and clean environment."""

import importlib


def test_package_importable() -> None:
    pkg = importlib.import_module("primordial_void")
    assert pkg is not None
