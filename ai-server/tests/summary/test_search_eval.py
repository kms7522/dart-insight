import json
from pathlib import Path

import pytest

from app.summary.model import Source
from app.summary.search_eval import (
    aliases,
    fuse,
    legacy,
    match_gold,
    score,
    summarize,
    vector_query,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "explanation_candidates"


def test_aliases_match_backend_rules():
    # 괄호 밖·안을 나누고 3자 미만은 버린 뒤 사전을 붙인다(AccountAliasesTest와 같은 예)
    operating = aliases("dart_OperatingIncomeLoss", "영업이익(손실)")
    assert operating == ["영업이익", "영업손실", "영업적자"]
    assert aliases("ifrs-full_Revenue", "매출") == ["매출액", "영업수익"]
    assert aliases("ifrs-full_Assets", "자산 총계") == ["자산총계", "자산총액", "총자산"]
    assert aliases(None, "기타포괄손익") == ["기타포괄손익"]


def test_vector_query_particle():
    assert vector_query("매출액") == "매출액이 전년 대비 증가하거나 감소한 이유"
    assert vector_query("자산총계") == "자산총계가 전년 대비 증가하거나 감소한 이유"


def test_match_gold_ignores_spaces():
    sources = [Source("R#B1", "", "자산은 늘었다"), Source("R#B2", "", "부채는 줄었다")]
    assert match_gold(sources, "부채는  줄었다") == "R#B2"
    assert match_gold(sources, "자본은 늘었다") is None


def test_legacy_takes_first_two_in_explaining_sections():
    sources = [
        Source("R#B1", "III. 재무에 관한 사항", "매출액 표 설명"),
        Source("R#B2", "IV. 이사의 경영진단 및 분석의견", "매출액은 늘었다"),
        Source("R#B3", "II. 사업의 내용 > 1. 개요", "매출액 비중"),
        Source("R#B4", "IV. 이사의 경영진단 및 분석의견", "매출액 전망"),
    ]
    assert legacy(sources, ["매출액"]) == ["R#B2", "R#B3"]


def test_fuse_rewards_items_ranked_by_both():
    assert fuse(["a", "b", "c"], ["c", "d"], limit=2) == ["c", "a"]


def test_score_and_summary():
    gold = {"x": "S", "y": "R"}
    first = score(["a", "y", "x"], gold)
    assert (first.hit, first.stated_hit, first.reciprocal, first.first_rank) == (True, True, 0.5, 2)
    miss = score(["a", "b", "c", "d", "e", "x"], gold)
    assert (miss.hit, miss.stated_hit, miss.reciprocal, miss.first_rank) == (False, False, 0.0, 6)
    related_only = score(["y"], {"y": "R"})
    assert related_only.stated_hit is None
    result = summarize([first, miss, related_only])
    assert result["hits"] == 2
    assert result["statedQueries"] == 2
    assert result["statedRecallAt5"] == 0.5


@pytest.mark.parametrize(("name", "count"), [("labels.json", 25), ("labels-holdout.json", 24)])
def test_labels_fixture_shape(name, count):
    labels = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    reports = {r["rceptNo"] for r in labels["reports"]}
    assert len(labels["queries"]) == count
    for query in labels["queries"]:
        assert query["rceptNo"] in reports
        assert query["gold"], query["id"]
        assert all(g["grade"] in ("S", "R") and g["text"].strip() for g in query["gold"])
