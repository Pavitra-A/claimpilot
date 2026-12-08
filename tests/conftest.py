from datetime import date

import pytest

from claimpilot import config
from claimpilot.db import Database
from claimpilot.llm import MockLLM
from claimpilot.retriever import BM25Retriever, load_chunks
from claimpilot.service import ClaimService
from claimpilot.tools import ToolBox

TODAY = date(2026, 12, 7)


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "test.db"))
    database.init(reset=True)
    yield database
    database.conn.close()


@pytest.fixture(scope="session")
def retriever():
    return BM25Retriever(load_chunks(config.POLICY_DOCS_DIR))


@pytest.fixture
def toolbox(db, retriever):
    return ToolBox(db, retriever, today=TODAY)


@pytest.fixture
def service(tmp_path):
    svc = ClaimService(db_path=str(tmp_path / "svc.db"), llm=MockLLM(), reset_db=True, today=TODAY)
    yield svc
    svc.db.conn.close()
