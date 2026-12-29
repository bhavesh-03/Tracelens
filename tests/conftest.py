"""Shared test setup."""

import os

# Use litellm's bundled price list instead of downloading it on import, so the
# suite needs no network access.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
