"""Shared pytest fixtures to keep in-process rate limiter and quota tests deterministic."""

from __future__ import annotations

import pytest

from importtrail.api import app as api_app


@pytest.fixture(autouse=True)
def _reset_in_process_guards() -> None:
    api_app._rate_limiter.reset()
    api_app._chat_guard.reset()
