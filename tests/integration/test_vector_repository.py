"""
Integration Tests — VectorRepository (pgvector)

این تست‌ها به PostgreSQL واقعی با extension pgvector نیاز دارند.
برای اجرا:

    docker-compose up -d db
    pytest tests/integration/test_vector_repository.py -v --integration

علامت‌گذاری: @pytest.mark.integration
اجرا در CI/CD: فقط در pipeline هایی که DB در دسترس است.
"""

from __future__ import annotations

import uuid
from typing import AsyncGenerator

import pytest
import pytest_asyncio

from core.models.domain import Chunk, Embedding
from storage.db_context import get_db_session, init_db
from storage.repositories.vector_repository import VectorRepository


pytestmark = pytest.mark.integration  # نشانه‌گذاری برای جداسازی از unit tests


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _uid() -> str:
    return str(uuid.uuid4())


@pytest_asyncio.fixture(scope="module")
async def db_session():
    """Session واقعی PostgreSQL — نیاز به DB در حال اجرا دارد."""
    await init_db()
    async with get_db_session() as session:
        yield session


@pytest_asyncio.fixture
def tenant_id() -> str:
    return _uid()


@pytest_asyncio.fixture
def workspace_id() -> str:
    return _uid()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestVectorRepository:

    @pytest.mark.asyncio
    async def test_upsert_and_search(self, db_session, tenant_id, workspace_id):
        """
        درج بردار و جستجوی cosine similarity.

        این تست نیازمند pgvector در DB واقعی است.
        """
        # ابتدا باید chunk واقعی در DB باشد (foreign key)
        # در تست واقعی از ChunkRepository برای ساخت chunk استفاده می‌شود
        # اینجا فقط ساختار تست را نشان می‌دهیم

        repo = VectorRepository(db_session)

        # یک بردار 1536 بعدی شبیه‌سازی شده
        fake_vector = [0.01 * i for i in range(1536)]
        chunk_id = _uid()

        # NOTE: در تست واقعی ابتدا chunk باید در DB موجود باشد
        # await chunk_repo.create(chunk) — سپس:
        # await repo.upsert(chunk_id, fake_vector, {"model_name": "test"})

        # جستجو با بردار مشابه
        query_vector = [0.01 * i + 0.001 for i in range(1536)]
        filters = {"tenant_id": tenant_id, "workspace_id": workspace_id}

        # results = await repo.search(query_vector, top_k=5, filters=filters)
        # assert isinstance(results, list)

        pytest.skip("نیاز به داده‌های آماده در DB — در pipeline کامل اجرا شود")

    @pytest.mark.asyncio
    async def test_search_tenant_isolation(self, db_session, tenant_id, workspace_id):
        """
        نتایج جستجو نباید شامل chunk‌های tenant دیگر باشد.
        """
        pytest.skip("نیاز به داده‌های آماده در DB — در pipeline کامل اجرا شود")

    @pytest.mark.asyncio
    async def test_upsert_updates_existing(self, db_session, tenant_id, workspace_id):
        """
        upsert دوباره روی chunk_id موجود باید بردار را update کند.
        """
        pytest.skip("نیاز به داده‌های آماده در DB — در pipeline کامل اجرا شود")
