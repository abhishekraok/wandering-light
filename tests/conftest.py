"""Hypothesis profiles for the property tests (the ones marked `@given`).

    uv run pytest -m hypothesis --hypothesis-profile thorough

runs only those, each on 2,000 generated examples instead of 100.
"""

from hypothesis import settings

settings.register_profile("thorough", max_examples=2000)
