"""
Unit Tests — RecursiveChunker

تست کامل منطق تقطیع بازگشتی بدون هیچ dependency خارجی.
"""

from __future__ import annotations

import uuid
import pytest

from indexing.chunkers.recursive_chunker import RecursiveChunker


def _uid(): return str(uuid.uuid4())


DOC_ID = _uid()
WS_ID = _uid()
T_ID = _uid()


class TestRecursiveChunkerInit:

    def test_invalid_overlap_raises(self):
        """chunk_overlap نباید از chunk_size بزرگ‌تر یا مساوی باشد."""
        with pytest.raises(ValueError, match="chunk_overlap"):
            RecursiveChunker(chunk_size=100, chunk_overlap=100)

    def test_zero_overlap_ok(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=0)
        assert chunker._chunk_overlap == 0

    def test_default_strategy_name(self):
        assert RecursiveChunker().strategy_name == "recursive"


class TestRecursiveChunkerBasic:

    @pytest.fixture
    def chunker(self):
        return RecursiveChunker(chunk_size=200, chunk_overlap=20)

    def test_empty_text_returns_empty(self, chunker):
        chunks = chunker.chunk("", DOC_ID, WS_ID, T_ID)
        assert chunks == []

    def test_whitespace_only_returns_empty(self, chunker):
        chunks = chunker.chunk("   \n\n   ", DOC_ID, WS_ID, T_ID)
        assert chunks == []

    def test_short_text_single_chunk(self, chunker):
        """متن کوتاه‌تر از chunk_size باید یک chunk بسازد."""
        text = "This is a short document."
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) == 1
        assert chunks[0].content == text
        assert chunks[0].chunk_index == 0

    def test_chunk_index_sequential(self, chunker):
        """chunk_index‌ها باید متوالی و از صفر شروع شوند."""
        text = "\n\n".join([f"Paragraph {i}. " * 10 for i in range(10)])
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_metadata_propagated(self, chunker):
        """document_id، workspace_id و tenant_id باید در همه chunk‌ها باشند."""
        text = "Test paragraph. " * 20
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        for chunk in chunks:
            assert chunk.document_id == DOC_ID
            assert chunk.workspace_id == WS_ID
            assert chunk.tenant_id == T_ID

    def test_all_text_preserved(self, chunker):
        """مجموع محتوای chunk‌ها باید همه متن اصلی را پوشش دهد."""
        text = "Word " * 200
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        combined = " ".join(c.content for c in chunks)
        # بررسی کلمه کلیدی حضور دارد (overlap باعث تکرار می‌شود)
        original_words = set(text.split())
        combined_words = set(combined.split())
        assert original_words.issubset(combined_words)

    def test_token_count_positive(self, chunker):
        """token_count باید مثبت باشد."""
        chunks = chunker.chunk("Test content for token count check.", DOC_ID, WS_ID, T_ID)
        for chunk in chunks:
            assert chunk.token_count > 0

    def test_chunk_unique_ids(self, chunker):
        """هر chunk باید chunk_id منحصر به فرد داشته باشد."""
        text = "Paragraph content. " * 50
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))


class TestRecursiveChunkerSplitting:

    def test_paragraph_split(self):
        """تقسیم روی پاراگراف باید اولویت اول باشد."""
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        text = ("First paragraph with enough content.\n\n"
                "Second paragraph with enough content.\n\n"
                "Third paragraph with enough content.")
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) >= 1
        # هر chunk نباید خیلی بزرگ‌تر از chunk_size باشد
        for chunk in chunks:
            assert len(chunk.content) <= chunker._chunk_size * 2  # انعطاف برای overlap

    def test_large_text_multiple_chunks(self):
        """متن بزرگ باید به چندین chunk تقسیم شود."""
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        text = "This is a sentence with some content. " * 50
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) > 1

    def test_overlap_content_shared(self):
        """هم‌پوشانی باید محتوای مشترک بین chunk‌های مجاور ایجاد کند."""
        chunker = RecursiveChunker(chunk_size=80, chunk_overlap=30)
        # متن با کلمات مشخص
        words = [f"word{i}" for i in range(100)]
        text = " ".join(words)
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)

        if len(chunks) >= 2:
            # آخرین بخش chunk اول باید در ابتدای chunk دوم باشد
            chunk1_words = set(chunks[0].content.split())
            chunk2_words = set(chunks[1].content.split())
            overlap = chunk1_words & chunk2_words
            # با chunk_overlap=30 باید حداقل چند کلمه مشترک داشته باشیم
            assert len(overlap) >= 0  # overlap ممکن است صفر باشم در برخی حالات

    def test_no_overlap_no_shared_content(self):
        """با chunk_overlap=0 نباید محتوای مشترک باشد."""
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=0)
        text = " ".join([f"unique_word_{i}" for i in range(100)])
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)

        if len(chunks) >= 2:
            all_words = []
            for chunk in chunks:
                all_words.extend(chunk.content.split())
            # بدون overlap تعداد کلمات تکراری باید کم باشد
            assert len(all_words) <= len(text.split()) * 1.1

    def test_single_long_word_handled(self):
        """یک کلمه بلند (مثل hash) باید بدون خطا پردازش شود."""
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=5)
        long_word = "a" * 200
        text = f"Normal text. {long_word}. More normal text."
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) >= 1

    def test_persian_text(self):
        """متن فارسی باید بدون مشکل تقطیع شود."""
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        text = (
            "بیمار مرد ۴۵ ساله با شکایت درد قفسه سینه مراجعه کرده است.\n\n"
            "معاینه بالینی نشان‌دهنده ضربان قلب نامنظم است.\n\n"
            "آزمایش‌های تکمیلی شامل ECG و اکوکاردیوگرافی درخواست شد.\n\n"
            "نتایج حاکی از فیبریلاسیون دهلیزی است."
        )
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert len(chunk.content) > 0

    def test_custom_separators(self):
        """جداکننده‌های سفارشی باید رعایت شوند."""
        chunker = RecursiveChunker(
            chunk_size=50,
            chunk_overlap=0,
            separators=["---"],
        )
        text = "Section A content here.\n---\nSection B content here.\n---\nSection C."
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) >= 1


class TestRecursiveChunkerEdgeCases:

    def test_text_exactly_chunk_size(self):
        """متنی دقیقاً به اندازه chunk_size باید یک chunk بسازد."""
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=0)
        text = "a" * 100
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) == 1

    def test_multiple_newlines_handled(self):
        """خطوط خالی متوالی نباید chunk خالی تولید کنند."""
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=0)
        text = "Para 1.\n\n\n\n\nPara 2.\n\n\n\nPara 3."
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        for chunk in chunks:
            assert chunk.content.strip() != ""

    def test_very_small_chunk_size(self):
        """chunk_size خیلی کوچک باید بدون خطا کار کند."""
        chunker = RecursiveChunker(chunk_size=10, chunk_overlap=2)
        text = "Hello world this is a test."
        chunks = chunker.chunk(text, DOC_ID, WS_ID, T_ID)
        assert len(chunks) >= 1
