"""Sentence-level grounding verifier, temperature calibration, and OOD energy gate."""

from __future__ import annotations

import math
import re
from typing import Sequence

from .contracts import (
    GroundedChecklistItem,
    GroundingClause,
    GroundingReport,
    RejectedClaimRecord,
    TemperatureCalibrationSummary,
)

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_ASCII_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", re.IGNORECASE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_SENTENCE_SPLIT_RE = re.compile(r"[。；;！!\n]+")


def _extract_tokens(text: str) -> set[str]:
    lowered = text.lower()
    tokens: set[str] = set()
    for m in _ASCII_RE.finditer(lowered):
        tokens.add(m.group(0))
    for m in _CJK_RE.finditer(lowered):
        run = m.group(0)
        if len(run) == 1:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _extract_numeric_literals(text: str) -> set[str]:
    return {m.group(0).lower() for m in _NUMBER_RE.finditer(text)}


class AstroGroundCheckService:
    """Verifies checklist sentences against retrieved clauses and gates OOD inputs."""

    def __init__(
        self,
        temperature: float = 1.15,
        ood_energy_threshold: float = -1.35,
        min_grounding_score: float = 0.28,
        min_in_domain_logit: float = 0.65,
    ) -> None:
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.ood_energy_threshold = ood_energy_threshold
        self.min_grounding_score = min_grounding_score
        self.min_in_domain_logit = min_in_domain_logit

    @staticmethod
    def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
        """Compute numerically stable softmax probabilities without exp overflow."""
        if not logits:
            return []
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        scaled = [float(z) / temperature for z in logits]
        max_z = max(scaled)
        exps = [math.exp(max(-700.0, s - max_z)) for s in scaled]
        denom = sum(exps)
        if denom <= 0.0:
            return [1.0 / len(logits)] * len(logits)
        return [e / denom for e in exps]

    @staticmethod
    def compute_helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
        """Compute stabilized Helmholtz free energy E(z; T) = -T * log sum exp(z_i / T)."""
        if not logits:
            return float("inf")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        scaled = [float(z) / temperature for z in logits]
        max_z = max(scaled)
        sum_exp = sum(math.exp(max(-700.0, s - max_z)) for s in scaled)
        return -temperature * (max_z + math.log(max(1e-300, sum_exp)))

    @staticmethod
    def compute_ece(probs_and_labels: Sequence[tuple[float, int]], num_bins: int = 10) -> float:
        """Compute Expected Calibration Error across uniform confidence bins."""
        if not probs_and_labels:
            return 0.0
        n = len(probs_and_labels)
        ece = 0.0
        for b_idx in range(num_bins):
            lo = b_idx / num_bins
            hi = (b_idx + 1) / num_bins
            bucket = [
                (p, y)
                for p, y in probs_and_labels
                if (lo <= p < hi) or (b_idx == num_bins - 1 and p == 1.0)
            ]
            if not bucket:
                continue
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
        return round(ece, 6)

    def fit_temperature(
        self,
        val_logits: Sequence[Sequence[float]],
        val_targets: Sequence[int],
    ) -> TemperatureCalibrationSummary:
        """Fit scalar temperature on validation logits to minimize NLL and reduce ECE."""
        if not val_logits or len(val_logits) != len(val_targets):
            raise ValueError("Validation logits and targets must be non-empty and equal length")

        def eval_t(temp: float) -> tuple[float, float]:
            nll = 0.0
            conf_pairs: list[tuple[float, int]] = []
            for row, target in zip(val_logits, val_targets):
                probs = self.stable_softmax(row, temperature=temp)
                p_true = max(1e-12, probs[target])
                nll -= math.log(p_true)
                pred = max(range(len(probs)), key=lambda idx: probs[idx])
                conf_pairs.append((probs[pred], int(pred == target)))
            return nll / len(val_logits), self.compute_ece(conf_pairs)

        nll_before, ece_before = eval_t(1.0)
        best_t = 1.0
        best_nll = nll_before
        best_ece = ece_before
        for step in range(25, 405, 5):
            cand_t = step / 100.0
            cand_nll, cand_ece = eval_t(cand_t)
            if cand_nll < best_nll:
                best_nll = cand_nll
                best_t = cand_t
                best_ece = cand_ece

        self.temperature = best_t
        return TemperatureCalibrationSummary(
            temperature=round(best_t, 4),
            ece_before=round(ece_before, 6),
            ece_after=round(best_ece, 6),
            nll_before=round(nll_before, 6),
            nll_after=round(best_nll, 6),
        )

    def _clauses_to_logits(
        self,
        query_text: str,
        clauses: Sequence[GroundingClause],
    ) -> list[float]:
        q_tokens = _extract_tokens(query_text)
        logits: list[float] = []
        for clause in clauses:
            c_tokens = _extract_tokens(
                f"{clause.clause_code} {clause.equipment_tag} {clause.safety_tag} {clause.text}"
            )
            overlap = len(q_tokens & c_tokens) / max(1, min(len(q_tokens), 8)) if q_tokens else 0.0
            logit = (
                0.55 * min(6.0, clause.bm25_score)
                + 2.4 * max(0.0, clause.dense_score)
                + 1.6 * overlap
                - 0.65
            )
            logits.append(logit)
        return logits

    def _score_sentence_against_clause(
        self,
        sentence: str,
        clause: GroundingClause,
    ) -> tuple[float, bool, str]:
        sent_tokens = _extract_tokens(sentence)
        clause_tokens = _extract_tokens(
            f"{clause.clause_code} {clause.equipment_tag} {clause.safety_tag} {clause.text}"
        )
        if not sent_tokens:
            return 0.0, False, "EMPTY_SENTENCE"

        overlap_ratio = len(sent_tokens & clause_tokens) / max(1, len(sent_tokens))
        sent_nums = _extract_numeric_literals(sentence)
        clause_nums = _extract_numeric_literals(
            f"{clause.clause_code} {clause.equipment_tag} {clause.text}"
        )
        if sent_nums and clause_nums and not sent_nums.issubset(clause_nums):
            missing = sorted(sent_nums - clause_nums)
            return overlap_ratio, True, f"NUMERIC_CONFLICT:{','.join(missing)}"

        return overlap_ratio, False, ""

    def verify_and_synthesize(
        self,
        query_text: str,
        clauses: Sequence[GroundingClause],
        draft_sentences: Sequence[str] | None = None,
    ) -> GroundingReport:
        """Verify sentence-level grounding and abstain on OOD or unsupported queries."""
        if not clauses:
            return GroundingReport(
                abstained=True,
                refusal_reason="NO_AUTHORIZED_VALID_EVIDENCE",
                free_energy=999.0,
                energy_threshold=self.ood_energy_threshold,
                calibrated_confidence=0.0,
                grounding_coverage=0.0,
                checklist=(),
                rejected_claims=(),
                cited_clause_ids=(),
                diagnostics=("EMPTY_CLAUSE_INPUT",),
            )

        logits = self._clauses_to_logits(query_text, clauses)
        free_energy = self.compute_helmholtz_free_energy(logits, temperature=self.temperature)
        probs = self.stable_softmax(logits, temperature=self.temperature)
        top_conf = max(probs) if probs else 0.0
        max_logit = max(logits)

        if free_energy > self.ood_energy_threshold or max_logit < self.min_in_domain_logit:
            return GroundingReport(
                abstained=True,
                refusal_reason="OOD_FREE_ENERGY_EXCEEDED",
                free_energy=round(free_energy, 6),
                energy_threshold=self.ood_energy_threshold,
                calibrated_confidence=round(top_conf, 6),
                grounding_coverage=0.0,
                checklist=(),
                rejected_claims=(),
                cited_clause_ids=(),
                diagnostics=(
                    f"FREE_ENERGY={free_energy:.4f}_GT_{self.ood_energy_threshold:.4f}",
                    f"MAX_LOGIT={max_logit:.4f}",
                ),
            )

        candidates_sentences: list[str]
        if draft_sentences is not None:
            candidates_sentences = [
                seg.strip()
                for raw in draft_sentences
                for seg in _SENTENCE_SPLIT_RE.split(raw)
                if seg.strip()
            ]
        else:
            candidates_sentences = [
                f"[{c.clause_code}/{c.equipment_tag}] {c.text}"
                for c in clauses[:3]
            ]

        verified: list[GroundedChecklistItem] = []
        rejected: list[RejectedClaimRecord] = []

        for sent in candidates_sentences:
            best_clause: GroundingClause | None = None
            best_score = -1.0
            best_conflict = False
            best_detail = ""
            for clause in clauses:
                score, conflict, detail = self._score_sentence_against_clause(sent, clause)
                if conflict:
                    if best_clause is None or score > best_score:
                        best_clause = clause
                        best_score = score
                        best_conflict = True
                        best_detail = detail
                    continue
                if score > best_score or best_conflict:
                    if not conflict and (best_conflict or score > best_score):
                        best_clause = clause
                        best_score = score
                        best_conflict = False
                        best_detail = ""

            if best_conflict:
                rejected.append(
                    RejectedClaimRecord(
                        sentence=sent,
                        reason_code="NUMERIC_UNIT_CONFLICT",
                        detail=best_detail,
                    )
                )
                continue

            if best_clause is None or best_score < self.min_grounding_score:
                rejected.append(
                    RejectedClaimRecord(
                        sentence=sent,
                        reason_code="UNGROUNDED_CLAIM",
                        detail=f"Max grounding overlap {max(0.0, best_score):.3f} < {self.min_grounding_score}",
                    )
                )
                continue

            verified.append(
                GroundedChecklistItem(
                    step_index=len(verified) + 1,
                    sentence=sent,
                    cited_clause_id=best_clause.clause_id,
                    cited_sop_id=best_clause.sop_id,
                    clause_code=best_clause.clause_code,
                    equipment_tag=best_clause.equipment_tag,
                    grounding_score=round(best_score, 4),
                    evidence_quote=best_clause.text,
                )
            )

        total_claims = len(verified) + len(rejected)
        coverage = len(verified) / total_claims if total_claims > 0 else 0.0
        cited_ids = tuple(dict.fromkeys(item.cited_clause_id for item in verified))

        if not verified:
            return GroundingReport(
                abstained=True,
                refusal_reason="ALL_CLAIMS_UNGROUNDED",
                free_energy=round(free_energy, 6),
                energy_threshold=self.ood_energy_threshold,
                calibrated_confidence=round(top_conf, 6),
                grounding_coverage=0.0,
                checklist=(),
                rejected_claims=tuple(rejected),
                cited_clause_ids=(),
                diagnostics=("ZERO_VERIFIED_SENTENCES",),
            )

        return GroundingReport(
            abstained=False,
            refusal_reason="",
            free_energy=round(free_energy, 6),
            energy_threshold=self.ood_energy_threshold,
            calibrated_confidence=round(top_conf, 6),
            grounding_coverage=round(coverage, 4),
            checklist=tuple(verified),
            rejected_claims=tuple(rejected),
            cited_clause_ids=cited_ids,
            diagnostics=(
                f"GROUNDED_{len(verified)}_REJECTED_{len(rejected)}",
                f"FREE_ENERGY={free_energy:.4f}",
            ),
        )
