"""Shared by the checks on Hash Until Heard. Those that need model weights are skipped without."""

import numpy as np
import pytest
import torch

from huh.model import HF

np.seterr(over="ignore", divide="ignore")


def pytest_collection_modifyitems(items):
    if (HF / "smollm2-135m" / "config.json").exists():
        return
    for item in items:
        if "smol" in item.fixturenames:
            item.add_marker(pytest.mark.skip(reason="no weights"))


@pytest.fixture
def smol():
    """SmolLM2-135M on one thread, as in the experiments."""
    from huh import mind

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield mind("smol")
    torch.set_num_threads(before)


@pytest.fixture
def context() -> str:
    return "The meeting is on Tuesday at noon in the old library.\n\nSummary:"


@pytest.fixture
def text() -> str:
    return " The meeting is on Tuesday at noon."
