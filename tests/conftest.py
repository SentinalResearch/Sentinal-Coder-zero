"""Shared pytest setup: run every test from the repo root, so relative paths
like configs/... and scripts/... work no matter where pytest was started."""

import pytest

from sentinal.paths import REPO


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    monkeypatch.chdir(REPO)
