"""BM25 sparse + semantic dense clause scoring with scale-invariant RRF fusion."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Mapping, Sequence

from .contracts import (
    FusedClauseCandidate,
    FusionDiagnostics,
    OpticClauseRecord,
    RetrievalFusionResult,
)

CONCEPT_LEXICONS: tuple[tuple[str, ...], ...] = (
    ("快门", "天窗", "shutter", "双叶", "插销", "锁止", "断路器", "风速", "结霜"),
    ("主镜", "镀铝", "脱附", "脱膜", "溅射", "铝膜", "微晶玻璃", "氯化铁", "去离子水"),
    ("冷相机", "杜瓦", "分子泵", "回温", "破真空", "cryo", "dewar", "液氮", "冷头"),
    ("真空", "pa", "检漏", "氦质谱", "漏率", "水汽分压", "蓄能器", "mpa"),
    ("方位", "导轨", "小齿轮", "润滑", "润滑脂", "全氟聚醚", "azimuth", "rail"),
    ("联锁", "越权", "地震锁", "高压", "interlock", "override", "双钥匙"),
    ("力矩", "编码器", "联轴器", "齿形带", "n·m", "torque"),
    ("防雨", "胶条", "密封", "epdm", "开裂", "湿度", "雨季"),
)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_clause_text(text: str) -> list[str]:
    """Extract deterministic ASCII tokens and CJK unigrams/bigrams."""
    lowered = text.lower()
    tokens: list[str] = []
    for m in _ASCII_TOKEN_RE.finditer(lowered):
        tokens.append(m.group(0))
    for m in _CJK_RUN_RE.finditer(lowered):
        run = m.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                tokens.append(run[idx : idx + 2])
    return tokens


class OpticClauseFuserService:
    """Computes BM25 + dense semantic similarity and fuses via scale-invariant RRF."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        dense_dim: int = 64,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.dense_dim = max(16, dense_dim)

    def _clause_bag_text(self, clause: OpticClauseRecord) -> str:
        return (
            f"{clause.station_id} {clause.dome_bay} {clause.subsystem} "
            f"{clause.clause_code} {clause.equipment_tag} {clause.safety_tag} "
            f"{clause.sop_title} {clause.text}"
        )

    def encode_dense_vector(self, text: str) -> list[float]:
        """Build a deterministic L2-normalized dense semantic vector (concepts + hashed projection)."""
        concept_count = len(CONCEPT_LEXICONS)
        proj_dim = self.dense_dim - concept_count
        if proj_dim < 8:
            raise ValueError("dense_dim must exceed concept lexicon size by at least 8")

        vec = [0.0] * self.dense_dim
        lowered = text.lower()

        for axis_idx, keywords in enumerate(CONCEPT_LEXICONS):
            hits = sum(lowered.count(kw) for kw in keywords)
            if hits > 0:
                vec[axis_idx] = 1.5 * math.log1p(hits)

        tokens = tokenize_clause_text(text)
        counts = Counter(tokens)
        for tok, freq in counts.items():
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % proj_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[concept_count + slot] += sign * (1.0 + math.log(freq))

        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            return vec
        return [v / norm for v in vec]

    @staticmethod
    def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        return max(-1.0, min(1.0, dot))

    def score_bm25(
        self,
        query_terms: Sequence[str],
        clauses: Sequence[OpticClauseRecord],
    ) -> tuple[dict[str, float], dict[str, tuple[str, ...]], float, int]:
        """Score authorized clauses using Okapi BM25 strictly on the input slice."""
        if not clauses:
            return {}, {}, 0.0, 0

        doc_tokens: dict[str, list[str]] = {}
        df: Counter[str] = Counter()
        total_len = 0

        for clause in clauses:
            toks = tokenize_clause_text(self._clause_bag_text(clause))
            doc_tokens[clause.clause_id] = toks
            total_len += len(toks)
            for unique_tok in set(toks):
                df[unique_tok] += 1

        n_docs = len(clauses)
        avgdl = total_len / max(1, n_docs)

        normalized_query = []
        for q in query_terms:
            normalized_query.extend(tokenize_clause_text(q))
        if not normalized_query:
            return {c.clause_id: 0.0 for c in clauses}, {c.clause_id: () for c in clauses}, avgdl, len(df)

        q_counts = Counter(normalized_query)
        scores: dict[str, float] = {}
        matched_map: dict[str, tuple[str, ...]] = {}

        for clause in clauses:
            toks = doc_tokens[clause.clause_id]
            tf_map = Counter(toks)
            doc_len = len(toks)
            score = 0.0
            hits: list[str] = []

            for q_tok, q_tf in q_counts.items():
                tf = tf_map.get(q_tok, 0)
                if tf <= 0:
                    continue
                hits.append(q_tok)
                doc_freq = df.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(1e-9, avgdl)))
                score += idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom)) * math.sqrt(q_tf)

            scores[clause.clause_id] = score
            matched_map[clause.clause_id] = tuple(sorted(set(hits)))

        return scores, matched_map, avgdl, len(df)

    def fuse_score_dicts(
        self,
        bm25_scores: Mapping[str, float],
        dense_scores: Mapping[str, float],
        propensities: Mapping[str, float] | None = None,
    ) -> list[tuple[str, float, int, int, float]]:
        """Fuse sparse and dense score maps via Reciprocal Rank Fusion (RRF).

        Returns list of (clause_id, rrf_score, bm25_rank, dense_rank, ips_weight) sorted descending.
        Because only ordinal ranks enter the RRF denominator, multiplying all BM25 scores by
        any positive constant leaves the resulting order unchanged.
        """
        clause_ids = sorted(set(bm25_scores.keys()) | set(dense_scores.keys()))
        if not clause_ids:
            return []

        bm25_ordered = sorted(
            clause_ids,
            key=lambda cid: (-bm25_scores.get(cid, 0.0), cid),
        )
        dense_ordered = sorted(
            clause_ids,
            key=lambda cid: (-dense_scores.get(cid, 0.0), cid),
        )

        bm25_ranks = {cid: rank for rank, cid in enumerate(bm25_ordered, start=1)}
        dense_ranks = {cid: rank for rank, cid in enumerate(dense_ordered, start=1)}

        fused: list[tuple[str, float, int, int, float]] = []
        for cid in clause_ids:
            r_bm25 = bm25_ranks[cid]
            r_dense = dense_ranks[cid]
            raw_prop = propensities.get(cid, 1.0) if propensities else 1.0
            prop = max(0.15, min(1.0, float(raw_prop)))
            ips_weight = 1.0 / prop
            base_rrf = (
                self.bm25_weight / (self.rrf_k + r_bm25)
                + self.dense_weight / (self.rrf_k + r_dense)
            )
            ips_nudge = 1.0 + 0.008 * min(3.0, ips_weight - 1.0)
            final_rrf = base_rrf * ips_nudge
            fused.append((cid, final_rrf, r_bm25, r_dense, ips_weight))

        fused.sort(key=lambda row: (-row[1], row[2], row[3], row[0]))
        return fused

    def retrieve(
        self,
        query_text: str,
        query_terms: Sequence[str],
        authorized_clauses: Sequence[OpticClauseRecord],
        top_k: int = 5,
        subsystem_hint: str = "",
        bay_hint: str = "",
    ) -> RetrievalFusionResult:
        """Retrieve top-K clauses from the pre-pruned, revision-valid clause pool."""
        effective_terms = tuple(query_terms) if query_terms else tuple(tokenize_clause_text(query_text))
        bm25_map, matched_map, avgdl, vocab_size = self.score_bm25(
            effective_terms,
            authorized_clauses,
        )

        augmented_query = f"{query_text} {subsystem_hint} {bay_hint}".strip()
        q_vec = self.encode_dense_vector(augmented_query)
        dense_map: dict[str, float] = {}
        clause_by_id: dict[str, OpticClauseRecord] = {}
        propensities: dict[str, float] = {}

        for clause in authorized_clauses:
            clause_by_id[clause.clause_id] = clause
            c_vec = self.encode_dense_vector(self._clause_bag_text(clause))
            sim = self.cosine_similarity(q_vec, c_vec)
            if subsystem_hint and clause.subsystem == subsystem_hint:
                sim = min(1.0, sim + 0.08)
            if bay_hint and clause.dome_bay == bay_hint:
                sim = min(1.0, sim + 0.05)
            dense_map[clause.clause_id] = sim
            propensities[clause.clause_id] = clause.exposure_propensity

        fused_rows = self.fuse_score_dicts(bm25_map, dense_map, propensities)
        candidates: list[FusedClauseCandidate] = []
        for cid, rrf_score, r_bm25, r_dense, ips_w in fused_rows[: max(0, top_k)]:
            candidates.append(
                FusedClauseCandidate(
                    clause=clause_by_id[cid],
                    bm25_score=round(bm25_map.get(cid, 0.0), 6),
                    dense_score=round(dense_map.get(cid, 0.0), 6),
                    bm25_rank=r_bm25,
                    dense_rank=r_dense,
                    rrf_score=round(rrf_score, 8),
                    ips_weight=round(ips_w, 4),
                    matched_terms=matched_map.get(cid, ()),
                )
            )

        diagnostics = FusionDiagnostics(
            corpus_clause_count=len(authorized_clauses),
            avg_doc_length=round(avgdl, 3),
            vocabulary_size=vocab_size,
            rrf_k=self.rrf_k,
            bm25_scale_invariant=True,
        )
        notes = (
            ("EMPTY_AUTHORIZED_CLAUSE_POOL",)
            if not authorized_clauses
            else (f"FUSED_{len(candidates)}_OF_{len(authorized_clauses)}_VALID_CLAUSES",)
        )
        return RetrievalFusionResult(
            query_terms=effective_terms,
            candidates=tuple(candidates),
            diagnostics=diagnostics,
            notes=notes,
        )
