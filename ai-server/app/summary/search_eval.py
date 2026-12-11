"""재무 설명 후보 검색 방식 비교(#147). 사람이 표시한 정답으로 방식별 Recall@5·MRR@5를 잰다.

서비스 코드가 아니다. 서비스 검색(search.Index)과 원문 구조화(documents.parser)를 그대로 불러
backend와 같은 입력(현재 보고서의 문단 블록 전부, 섹션 경로 포함)을 만들고 방식별 순위를 비교한다.

- 정답: tests/fixtures/explanation_candidates/labels.json. 정답 문단은 블록 번호가 아니라
  글로 찾는다(파서가 바뀌면 블록 번호가 달라질 수 있다). 글이 같은 블록이 없으면 실패한다.
- 검색어: backend AccountAliases.of와 같은 규칙(aliases)
- 방식
  - legacy: 예전 backend 방식. 경영진단·사업의 내용 문단 중 검색어가 든 것을 문서 순서로 앞 2개
  - bm25: 지금 서비스(search.Index.candidates)
  - vector:<모델>: 질의 '<대표 검색어>이(가) 전년 대비 증가하거나 감소한 이유'와 문단 앞
    1,500자의 임베딩 코사인 유사도(fp32). 서비스 후보 규칙(ADR-0036)처럼 40자 미만 문단은 뺀다
  - hybrid:<모델>: bm25 상위 20개와 vector 상위 20개를 RRF(k=60)로 합친 순위
- 지표(질의 단위 평균)
  - Recall@5: 상위 5개에 정답이 하나라도 있는 질의 비율(노션 '임베딩 논의용'과 같은 정의)
  - STATED Recall@5: STATED 정답이 있는 질의만, 상위 5개에 STATED 정답이 있는 비율
  - MRR@5: 첫 정답 순위의 역수(5위 밖은 0)
- 채택 기준(#147, 실행 전 확정): 사람이 검토한 정답에서 hybrid가 bm25보다
  Recall@5가 10%p 이상 높을 때만
- 설계용과 판정용을 나눈다(2026-12-11)
  - labels.json(설계용): 질의 문장을 고르는 데 썼다. '변동 원인' 질의는 '자본금 변동현황' 같은
    '변동'이 든 문단에 끌려 벡터 16/25였고, 문장 질의는 24/25였다. 이 숫자는 고르는 데 쓴
    데이터라 채택 판단에 쓰지 않는다
  - labels-holdout.json(판정용): 다른 5개 회사. 위 설정을 고정한 뒤 사람이 검토하고 한 번만 잰다

사용:
  python -m app.summary.search_eval <labels.json> <원문 ZIP 폴더>
      [--embedding 모델 ...] [--out 결과.json]
임베딩을 쓰려면 requirements-eval.txt를 따로 설치한다(서비스 의존성에는 넣지 않는다).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from app.documents.parser import PARSER_VERSION, StructuredDocument, structure_zip
from app.summary.model import Source
from app.summary.search import MAX_SOURCE_CHARS, MIN_CHARS, Index, compact

TOP_K = 5
FUSION_DEPTH = 20
RRF_K = 60
ADOPTION_GAIN = 0.10
LEGACY_SECTIONS = ("경영진단", "사업의내용")
LEGACY_LIMIT = 2
EMBED_MAX_TOKENS = 512

# backend AccountAliases.BY_ACCOUNT_ID와 같아야 한다
_OPERATING_INCOME = ["영업이익", "영업손실", "영업적자"]
ALIASES_BY_ACCOUNT_ID: dict[str, list[str]] = {
    "ifrs-full_Revenue": ["매출액", "영업수익"],
    "dart_OperatingIncomeLoss": _OPERATING_INCOME,
    "ifrs-full_ProfitLossFromOperatingActivities": _OPERATING_INCOME,
    "ifrs-full_ProfitLoss": ["당기순이익", "당기순손실", "순이익", "순손실"],
    "ifrs-full_Assets": ["자산총계", "자산총액", "총자산"],
    "ifrs-full_Liabilities": ["부채총계", "부채총액"],
    "ifrs-full_CashFlowsFromUsedInOperatingActivities": ["영업활동현금흐름", "영업현금흐름"],
}
MIN_RULE_TERM_LENGTH = 3
_PARENTHESES = re.compile(r"\(([^()]*)\)")


def aliases(account_id: str | None, account_name: str) -> list[str]:
    """backend AccountAliases.of와 같은 검색어. 계정명에서 나온 것(3자 이상)이 먼저, 사전이 뒤"""
    terms: dict[str, None] = {}
    name = compact(account_name)
    inside = [m.strip() for m in _PARENTHESES.findall(name) if m.strip()]
    outside = _PARENTHESES.sub("", name).strip()
    for term in ([outside] if outside else []) + inside:
        if len(term) >= MIN_RULE_TERM_LENGTH:
            terms[term] = None
    for term in ALIASES_BY_ACCOUNT_ID.get(account_id or "", []):
        terms[term] = None
    return list(terms)


def paragraphs(document: StructuredDocument) -> list[Source]:
    """backend SummarySelector.paragraphs와 같은 입력: 문단 블록 전부, 섹션 경로는 ' > '로 잇는다"""
    by_no = {s.section_no: s for s in document.sections}
    paths: dict[int, str] = {}
    for section in document.sections:
        parts = [section.title]
        parent = section.parent_no
        for _ in range(20):
            if parent is None or parent not in by_no:
                break
            parts.insert(0, by_no[parent].title)
            parent = by_no[parent].parent_no
        paths[section.section_no] = " > ".join(parts)
    return [
        Source(f"{document.rcept_no}#B{b.block_no}", paths.get(b.section_no, ""), b.text)
        for b in document.blocks
        if b.type == "PARAGRAPH" and b.text and b.text.strip()
    ]


def vector_query(term: str) -> str:
    """벡터 질의 문장. 받침에 맞춰 '이/가'를 붙인다"""
    last = ord(term[-1]) - 0xAC00
    particle = "이" if 0 <= last < 11172 and last % 28 else "가"
    return f"{term}{particle} 전년 대비 증가하거나 감소한 이유"


def long_enough(source: Source) -> bool:
    """서비스 후보 규칙(ADR-0036)과 같은 최소 길이"""
    return len(compact(source.text)) >= MIN_CHARS


def match_gold(sources: list[Source], text: str) -> str | None:
    """정답 글과 공백을 뺀 글이 같은 블록의 근거 ID. 없으면 None"""
    target = compact(text)
    for source in sources:
        if compact(source.text) == target:
            return source.evidence_id
    return None


def legacy(sources: list[Source], terms: list[str]) -> list[str]:
    """예전 backend 방식(ADR-0036 이전): 두 섹션의 검색어가 든 문단을 문서 순서로 앞 2개"""
    compact_terms = [compact(t) for t in terms if compact(t)]
    found = [
        s.evidence_id
        for s in sources
        if any(word in compact(s.section_path) for word in LEGACY_SECTIONS)
        and any(t in compact(s.text) for t in compact_terms)
    ]
    return found[:LEGACY_LIMIT]


def fuse(*rankings: list[str], limit: int = TOP_K, k: int = RRF_K) -> list[str]:
    """RRF. 순위 목록마다 1/(k+순위)를 더한다. 같으면 근거 ID 순"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, evidence in enumerate(dict.fromkeys(ranking), 1):
            scores[evidence] = scores.get(evidence, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda e: (-scores[e], e))[:limit]


@dataclass(frozen=True)
class Score:
    hit: bool
    stated_hit: bool | None
    reciprocal: float
    first_rank: int | None


def score(ranking: list[str], gold: dict[str, str]) -> Score:
    """gold: 근거 ID → 등급(S/R)"""
    top = ranking[:TOP_K]
    first = next((n for n, e in enumerate(top, 1) if e in gold), None)
    stated = {e for e, g in gold.items() if g == "S"}
    return Score(
        hit=first is not None,
        stated_hit=(any(e in stated for e in top) if stated else None),
        reciprocal=1.0 / first if first else 0.0,
        first_rank=next((n for n, e in enumerate(ranking, 1) if e in gold), None),
    )


def summarize(scores: list[Score]) -> dict[str, float | int]:
    stated = [s.stated_hit for s in scores if s.stated_hit is not None]
    return {
        "queries": len(scores),
        "hits": sum(s.hit for s in scores),
        "recallAt5": sum(s.hit for s in scores) / len(scores),
        "statedQueries": len(stated),
        "statedRecallAt5": sum(stated) / len(stated) if stated else 0.0,
        "mrrAt5": sum(s.reciprocal for s in scores) / len(scores),
    }


class Embedder:
    """문단 임베딩을 보고서마다 한 번 만들어 .cache에 둔다.

    모델·리비전·파서 버전·글이 같으면 다시 만들지 않는다.
    """

    def __init__(self, model_id: str, cache_dir: Path) -> None:
        import torch
        from huggingface_hub import HfApi
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.revision = HfApi().model_info(model_id).sha
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        started = time.perf_counter()
        self.model = SentenceTransformer(model_id, revision=self.revision, device=self.device)
        self.model.max_seq_length = EMBED_MAX_TOKENS
        self.load_seconds = time.perf_counter() - started
        self.cache_dir = cache_dir / model_id.replace("/", "__") / (self.revision or "unknown")
        self.index_seconds: dict[str, float] = {}

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )

    def passages(self, rcept_no: str, sources: list[Source]):
        import hashlib

        import numpy as np

        texts = [s.text[:MAX_SOURCE_CHARS] for s in sources]
        key = hashlib.sha256(json.dumps([PARSER_VERSION, texts], ensure_ascii=False).encode())
        path = self.cache_dir / f"{rcept_no}-{key.hexdigest()[:16]}.npy"
        if path.exists():
            self.index_seconds.setdefault(rcept_no, 0.0)
            return np.load(path)
        started = time.perf_counter()
        vectors = self.encode(texts)
        self.index_seconds[rcept_no] = time.perf_counter() - started
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def rank(self, query: str, sources: list[Source], vectors) -> list[str]:
        q = self.encode([query])[0]
        similarity = vectors @ q
        order = sorted(range(len(sources)), key=lambda i: (-float(similarity[i]), i))
        return [sources[i].evidence_id for i in order if long_enough(sources[i])]


def load_reports(labels: dict, document_dir: Path) -> dict[str, list[Source]]:
    reports = {}
    for report in labels["reports"]:
        rcept_no = report["rceptNo"]
        path = document_dir / f"{rcept_no}.zip"
        if not path.exists():
            raise SystemExit(f"원문 ZIP이 없습니다: {path}")
        document = structure_zip(rcept_no, path.read_bytes())
        if document.status != "STRUCTURED":
            raise SystemExit(f"{rcept_no} 구조화 실패: {document.failure_code}")
        reports[rcept_no] = paragraphs(document)
    return reports


def gold_ids(query: dict, sources: list[Source]) -> dict[str, str]:
    found: dict[str, str] = {}
    for gold in query["gold"]:
        evidence = match_gold(sources, gold["text"])
        if evidence is None:
            missing = f"{query['id']}: 정답 문단({gold['block']})을 지금 원문에서 찾지 못했습니다"
            raise SystemExit(missing)
        # 같은 문단이 두 번 표시되면 높은 등급(S)을 남긴다
        if found.get(evidence) != "S":
            found[evidence] = gold["grade"]
    return found


def run(labels_path: Path, document_dir: Path, models: list[str], cache_dir: Path) -> dict:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    reports = load_reports(labels, document_dir)
    embedders = [Embedder(m, cache_dir) for m in models]
    methods = ["legacy", "bm25"]
    for e in embedders:
        methods += [f"vector:{e.model_id}", f"hybrid:{e.model_id}"]
    scores: dict[str, list[Score]] = {m: [] for m in methods}
    rows = []
    for query in labels["queries"]:
        sources = reports[query["rceptNo"]]
        gold = gold_ids(query, sources)
        terms = aliases(query["accountId"], query["accountName"])
        bm25 = [s.evidence_id for s in Index(sources).candidates(terms, limit=FUSION_DEPTH)]
        rankings = {"legacy": legacy(sources, terms), "bm25": bm25}
        for e in embedders:
            vectors = e.passages(query["rceptNo"], sources)
            vector = e.rank(vector_query(terms[0]), sources, vectors)
            rankings[f"vector:{e.model_id}"] = vector
            rankings[f"hybrid:{e.model_id}"] = fuse(bm25, vector[:FUSION_DEPTH])
        row = {"id": query["id"], "aliases": terms, "gold": gold, "methods": {}}
        for method, ranking in rankings.items():
            s = score(ranking, gold)
            scores[method].append(s)
            row["methods"][method] = {
                "top5": ranking[:TOP_K],
                "hit": s.hit,
                "firstRank": s.first_rank,
            }
        rows.append(row)

    summary = {m: summarize(v) for m, v in scores.items()}
    base = summary["bm25"]["recallAt5"]
    decisions = {}
    for e in embedders:
        gain = summary[f"hybrid:{e.model_id}"]["recallAt5"] - base
        decisions[e.model_id] = {
            "gainPercentagePoints": round(gain * 100, 1),
            "meetsGate": gain >= ADOPTION_GAIN - 1e-9,
            # 사람이 검토하지 않은 정답이면 기준을 넘어도 채택 판단에 쓰지 않는다
            "eligible": bool(labels.get("humanReviewed")),
        }
    return {
        "labels": str(labels_path),
        "humanReviewed": bool(labels.get("humanReviewed")),
        "parserVersion": PARSER_VERSION,
        "settings": {
            "topK": TOP_K,
            "fusionDepth": FUSION_DEPTH,
            "rrfK": RRF_K,
            "minChars": MIN_CHARS,
            "maxSourceChars": MAX_SOURCE_CHARS,
            "vectorQuery": vector_query("<검색어>"),
            "embedMaxTokens": EMBED_MAX_TOKENS,
        },
        "paragraphs": {r: len(s) for r, s in reports.items()},
        "embeddings": [
            {
                "model": e.model_id,
                "revision": e.revision,
                "device": e.device,
                "loadSeconds": round(e.load_seconds, 1),
                "indexSeconds": {r: round(t, 1) for r, t in e.index_seconds.items()},
            }
            for e in embedders
        ],
        "summary": summary,
        "decisions": decisions,
        "rows": rows,
    }


def table(result: dict) -> str:
    lines = ["| 방식 | Recall@5 | STATED Recall@5 | MRR@5 |", "| --- | --- | --- | --- |"]
    for method, s in result["summary"].items():
        lines.append(
            f"| {method} | {s['recallAt5']:.0%} ({s['hits']}/{s['queries']}) "
            f"| {s['statedRecallAt5']:.0%} | {s['mrrAt5']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels", type=Path)
    parser.add_argument("documents", type=Path, help="접수번호.zip 원문이 있는 폴더")
    parser.add_argument(
        "--embedding", action="append", default=[], help="임베딩 모델(여러 번 가능)"
    )
    parser.add_argument("--cache", type=Path, default=Path(".cache/search-eval"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    result = run(args.labels, args.documents, args.embedding, args.cache)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table(result))
    print(json.dumps(result["decisions"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
