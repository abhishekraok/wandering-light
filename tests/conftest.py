"""Shared fixtures and Hypothesis profiles for the property tests (marked `@given`).

    uv run pytest -m hypothesis --hypothesis-profile thorough

runs only those, each on 2,000 generated examples instead of 100.
"""

import sys

import pytest
from hypothesis import settings

settings.register_profile("thorough", max_examples=2000)


@pytest.fixture
def default_int_str_limit():
    """CPython's default, whatever ``PYTHONINTMAXSTRDIGITS`` the caller exported."""
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    yield
    sys.set_int_max_str_digits(previous)
