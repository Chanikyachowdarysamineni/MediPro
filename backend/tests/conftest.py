"""
Pytest Global Configuration and Fixtures
Ensures isolated SQLite test database and offline safe defaults.
"""

import os
os.environ["ENV"] = "test"
os.environ["TESTING"] = "1"
os.environ["USE_SQLITE"] = "1"

import pytest
from backend.app.database.connection import init_db

@pytest.fixture(scope="session", autouse=True)
def setup_test_database():
    """Initializes isolated test database once per test session."""
    init_db()
    yield
