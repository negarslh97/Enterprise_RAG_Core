"""
Unit Tests — Score Fusion Algorithms

تست RRF و Linear Combination بدون هیچ dependency خارجی.
"""

from __future__ import annotations

import pytest

from retrieval.search_engines.hybrid_search import (
    _linear_combination,
    _min_max_normalize,
    _reciprocal_rank_fusion,
)


class TestRRF:

    def test_rrf_single_list(self):
        """RRF با یک لیست باید ترتیب را حفظ کند."""
        semantic = [("a", 0.9), ("b", 0.7), ("c", 0.5)]
        bm25 = []
        result = _reciprocal_rank_fusion(semantic, bm25)
        # "a" باید بالاترین score را داشته باشد
        assert result[0][0] == "a"

    def test_rrf_both_lists(self):
        """RRF باید chunk‌هایی که در هر دو لیست هستند score بالاتری بگیرند."""
        semantic = [("a", 0.9), ("b", 0.7), ("c", 0.5)]
        bm25 = [("b", 3.0), ("a", 2.0), ("d", 1.0)]
        result = _reciprocal_rank_fusion(semantic, bm25)
        ids = [r[0] for r in result]
        # "a" و "b" در هر دو لیست هستند — باید بالاتر باشند
        assert "a" in ids[:2] or "b" in ids[:2]

    def test_rrf_unique_ids_preserved(self):
        """تمام chunk_id‌های منحصربه‌فرد باید در نتیجه باشند."""
        semantic = [("a", 0.9), ("b", 0.7)]
        bm25 = [("c", 3.0), ("d", 2.0)]
        result = _reciprocal_rank_fusion(semantic, bm25)
        ids = {r[0] for r in result}
        assert ids == {"a", "b", "c", "d"}

    def test_rrf_scores_positive(self):
        """همه RRF score‌ها باید مثبت باشند."""
        semantic = [("a", 0.9), ("b", 0.7)]
        bm25 = [("b", 3.0), ("c", 2.0)]
        result = _reciprocal_rank_fusion(semantic, bm25)
        for _, score in result:
            assert score > 0

    def test_rrf_sorted_descending(self):
        """نتایج باید نزولی مرتب باشند."""
        semantic = [("a", 0.9), ("b", 0.7), ("c", 0.5)]
        bm25 = [("b", 3.0), ("a", 2.0), ("d", 1.0)]
        result = _reciprocal_rank_fusion(semantic, bm25)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)

    def test_rrf_empty_inputs(self):
        """ورودی‌های خالی باید لیست خالی برگردانند."""
        assert _reciprocal_rank_fusion([], []) == []

    def test_rrf_k_parameter_effect(self):
        """k بزرگ‌تر باید تفاوت score رتبه‌ها را کاهش دهد."""
        semantic = [("a", 0.9), ("b", 0.1)]
        bm25 = []
        result_small_k = _reciprocal_rank_fusion(semantic, bm25, k=1)
        result_large_k = _reciprocal_rank_fusion(semantic, bm25, k=100)

        # با k کوچک، تفاوت بین رتبه ۱ و ۲ بیشتر است
        score_diff_small = result_small_k[0][1] - result_small_k[1][1]
        score_diff_large = result_large_k[0][1] - result_large_k[1][1]
        assert score_diff_small > score_diff_large


class TestLinearCombination:

    def test_pure_semantic(self):
        """alpha=1.0 باید فقط semantic را در نظر بگیرد."""
        semantic = [("a", 0.9), ("b", 0.5)]
        bm25 = [("c", 5.0), ("d", 4.0)]
        result = _linear_combination(semantic, bm25, alpha=1.0)
        ids = [r[0] for r in result]
        # "a" و "b" باید بالاتر باشند (alpha=1 = pure semantic)
        assert ids[0] in ("a", "b")

    def test_pure_bm25(self):
        """alpha=0.0 باید فقط BM25 را در نظر بگیرد."""
        semantic = [("a", 0.9), ("b", 0.5)]
        bm25 = [("c", 5.0), ("d", 4.0)]
        result = _linear_combination(semantic, bm25, alpha=0.0)
        ids = [r[0] for r in result]
        assert ids[0] in ("c", "d")

    def test_all_ids_present(self):
        """همه chunk_id‌های منحصربه‌فرد باید در نتیجه باشند."""
        semantic = [("a", 0.9), ("b", 0.5)]
        bm25 = [("c", 5.0), ("b", 3.0)]
        result = _linear_combination(semantic, bm25, alpha=0.5)
        ids = {r[0] for r in result}
        assert ids == {"a", "b", "c"}

    def test_sorted_descending(self):
        """نتایج باید نزولی مرتب باشند."""
        semantic = [("a", 0.9), ("b", 0.7), ("c", 0.5)]
        bm25 = [("b", 3.0), ("a", 2.0), ("d", 1.0)]
        result = _linear_combination(semantic, bm25, alpha=0.5)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)


class TestMinMaxNormalize:

    def test_normalizes_to_unit_range(self):
        scores = {"a": 0.0, "b": 5.0, "c": 10.0}
        result = _min_max_normalize(scores)
        assert result["a"] == pytest.approx(0.0)
        assert result["c"] == pytest.approx(1.0)
        assert 0 <= result["b"] <= 1

    def test_equal_scores_return_one(self):
        """وقتی همه score‌ها یکسان باشند باید ۱.۰ برگرداند."""
        scores = {"a": 5.0, "b": 5.0}
        result = _min_max_normalize(scores)
        assert all(v == 1.0 for v in result.values())

    def test_empty_returns_empty(self):
        assert _min_max_normalize({}) == {}

    def test_single_item(self):
        result = _min_max_normalize({"a": 3.0})
        assert result["a"] == 1.0
