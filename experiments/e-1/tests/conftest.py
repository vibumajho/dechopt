"""Pytest configuration for the e1-ml test suite.

Registered markers:
  * ``LONG_TEST`` — slow integration scenario. Skipped by default
    (``E1_ML_LONG=1`` runs them explicitly); each carries its measured
    time and budget in the docstring. The real v3 cycle is an ignored
    probe (``tests/test_probe_v3_cycle.py``) and is never part of the
    default suite.

Default-suite budget: every ordinary scenario stays under 20 seconds
(excluding the shared environment setup); slow scenarios are listed as
skipped, never hidden.
"""

import os

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "LONG_TEST: slow integration scenario, skipped unless E1_ML_LONG=1; "
        "see the test docstring for its measured budget",
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get("E1_ML_LONG") == "1":
        return
    skip_long = pytest.mark.skip(reason="LONG_TEST: set E1_ML_LONG=1 to run")
    for item in items:
        if "LONG_TEST" in item.keywords:
            item.add_marker(skip_long)
