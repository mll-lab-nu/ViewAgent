import pytest

from view_agent.train.graphrl.vgd.tests.synth import SynthWorld


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    return SynthWorld(tmp_path_factory.mktemp("vgd_world"))
