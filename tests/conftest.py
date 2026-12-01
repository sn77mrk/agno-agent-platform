import pytest

from agentplat import coreapi, data, mockllm
from agentplat.kb import KnowledgeBase
from agentplat.platform import Platform
from agentplat.tools import ApiClient


@pytest.fixture(scope="session")
def corpus():
    return data.build()


@pytest.fixture(scope="session")
def kb(corpus):
    k = KnowledgeBase()
    k.ingest(corpus[0])
    return k


@pytest.fixture()
def core():
    state = coreapi.make_state()
    s = mockllm.Server(coreapi.create_app(state)).start()
    yield s, state
    s.stop()


@pytest.fixture(scope="session")
def llm():
    s = mockllm.Server(mockllm.create_app()).start()
    yield s
    s.stop()


@pytest.fixture()
def platform(kb, core, llm):
    return Platform(kb, ApiClient(core[0].url), llm.url)
