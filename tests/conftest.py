from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "austender"


@pytest.fixture
def fx() -> Path:
    return FIXTURES
