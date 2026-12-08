"""Sentence-level grounding verifier, temperature calibration, and OOD energy gate."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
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

# Unit alternation is ordered longest/most-specific first so the combined
# regex never lets a short unit (e.g. "Pa", "K", "m", "N") shadow a compound
# one (e.g. "Pa·m3/s", "K/min", "m/s", "N·m").
_UNIT_ALTERNATION = (
    r"Pa·(?:m3|m³)/s|kPa|MPa|mPa|hPa|mbar|Pa"
    r"|N[·.*]?m|K/min|°C|℃|摄氏度|K|m/s|mm|cm|kV|kN|V|N|%|米|m"
)
_MEASURE_RE = re.compile(
    r"(?P<neg>零下)?(?P<value>\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?P<unit>" + _UNIT_ALTERNATION + r")(?![a-zA-Z·/])"
)
_RANGE_RE = re.compile(
    r"(?P<neg1>零下)?(?P<lo>\d+(?:\.\d+)?)\s*至\s*(?P<neg2>零下)?"
    r"(?P<hi>\d+(?:\.\d+)?)\s*(?P<unit>" + _UNIT_ALTERNATION + r")(?![a-zA-Z·/])"
)

# unit -> (dimension, multiplier to SI base, additive offset applied after scaling)
_UNIT_TABLE: dict[str, tuple[str, float, float]] = {
    "Pa·m3/s": ("leak_rate", 1.0, 0.0),
    "Pa·m³/s": ("leak_rate", 1.0, 0.0),
    "Pa": ("pressure", 1.0, 0.0),
    "kPa": ("pressure", 1e3, 0.0),
    "MPa": ("pressure", 1e6, 0.0),
    "mPa": ("pressure", 1e-3, 0.0),
    "hPa": ("pressure", 1e2, 0.0),
    "mbar": ("pressure", 1e2, 0.0),
    "N·m": ("torque", 1.0, 0.0),
    "N.m": ("torque", 1.0, 0.0),
    "N*m": ("torque", 1.0, 0.0),
    "Nm": ("torque", 1.0, 0.0),
    "N": ("force", 1.0, 0.0),
    "kN": ("force", 1e3, 0.0),
    "K": ("temperature", 1.0, 0.0),
    "°C": ("temperature", 1.0, 273.15),
    "℃": ("temperature", 1.0, 273.15),
    "摄氏度": ("temperature", 1.0, 273.15),
    "K/min": ("temperature_rate", 1.0, 0.0),
    "m/s": ("speed", 1.0, 0.0),
    "m": ("length", 1.0, 0.0),
    "cm": ("length", 1e-2, 0.0),
    "mm": ("length", 1e-3, 0.0),
    "米": ("length", 1.0, 0.0),
    "V": ("voltage", 1.0, 0.0),
    "kV": ("voltage", 1e3, 0.0),
    "%": ("ratio", 0.01, 0.0),
}

_VALUE_REL_TOL = 1e-6
_VALUE_ABS_TOL = 1e-12


@dataclass(frozen=True)
class _Measure:
    """A numeric literal bound to a physical dimension, normalized to SI."""

    dimension: str
    si_value: float
    raw: str


@dataclass(frozen=True)
class _MeasureRange:
    """An inclusive SI interval such as '18至22摄氏度'."""

    dimension: str
    si_low: float
    si_high: float
    raw: str


def _to_si(value: float, unit: str) -> tuple[str, float] | None:
    spec = _UNIT_TABLE.get(unit)
    if spec is None:
        return None
    dimension, scale, offset = spec
    return dimension, value * scale + offset


def _values_match(a: float, b: float) -> bool:
    return abs(a - b) <= max(_VALUE_ABS_TOL, _VALUE_REL_TOL * max(abs(a), abs(b)))


def _extract_measurements(
    text: str,
) -> tuple[list[_Measure], list[_MeasureRange], set[str]]:
    """Extract SI-normalized measures, ranges, and leftover unitless numbers."""
    ranges: list[_MeasureRange] = []
    covered: list[tuple[int, int]] = []
    for m in _RANGE_RE.finditer(text):
        converted_lo = _to_si(float(m.group("lo")) * (-1.0 if m.group("neg1") else 1.0), m.group("unit"))
        converted_hi = _to_si(float(m.group("hi")) * (-1.0 if m.group("neg2") else 1.0), m.group("unit"))
        if converted_lo is None or converted_hi is None:
            continue
        dim_lo, si_lo = converted_lo
        dim_hi, si_hi = converted_hi
        if dim_lo != dim_hi:
            continue
        ranges.append(
            _MeasureRange(
                dimension=dim_lo,
                si_low=min(si_lo, si_hi),
                si_high=max(si_lo, si_hi),
                raw=m.group(0),
            )
        )
        covered.append(m.span())

    measures: list[_Measure] = []
    for m in _MEASURE_RE.finditer(text):
        if any(start <= m.start() < end for start, end in covered):
            continue
        converted = _to_si(float(m.group("value")) * (-1.0 if m.group("neg") else 1.0), m.group("unit"))
        if converted is None:
            continue
        dimension, si_value = converted
        measures.append(_Measure(dimension=dimension, si_value=si_value, raw=m.group(0)))
        covered.append(m.span())

    masked = list(text)
    for start, end in covered:
        for idx in range(start, end):
            masked[idx] = " "
    unitless = {n.lower() for n in _NUMBER_RE.findall("".join(masked))}
    return measures, ranges, unitless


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
    """Legacy raw-number extractor retained for external callers."""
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

    @staticmethod
    def _bundle_key(clause: GroundingClause) -> tuple[str, str]:
        """Combinability key: only clauses of the same SOP edition AND the same
        equipment tag may be merged into one evidence bundle. Conditions and
        limits split across clauses of one device combine; cross-device or
        cross-SOP splicing is never allowed."""
        return (clause.sop_id, clause.equipment_tag)

    @staticmethod
    def _clause_token_corpus(clause: GroundingClause) -> str:
        return f"{clause.clause_code} {clause.equipment_tag} {clause.safety_tag} {clause.text}"

    def _score_sentence_against_bundle(
        self,
        sentence: str,
        bundle_clauses: Sequence[GroundingClause],
    ) -> tuple[float, str, str, tuple[str, ...]]:
        """Score a draft sentence against one equipment bundle and verify its limits.

        Returns (overlap_score, verdict, detail, contributing_clause_ids) where
        verdict is one of "OK", "NUMERIC_UNIT_CONFLICT", "LIMIT_BASIS_NOT_FOUND".
        """
        sent_tokens = _extract_tokens(sentence)
        bundle_tokens: set[str] = set()
        for clause in bundle_clauses:
            bundle_tokens |= _extract_tokens(self._clause_token_corpus(clause))
        if not sent_tokens:
            return 0.0, "EMPTY_SENTENCE", "", ()

        overlap_ratio = len(sent_tokens & bundle_tokens) / max(1, len(sent_tokens))

        sent_measures, sent_ranges, sent_unitless = _extract_measurements(sentence)
        # A range written in the draft is checked as its two endpoint measures.
        for rng in sent_ranges:
            sent_measures.append(_Measure(rng.dimension, rng.si_low, rng.raw))
            sent_measures.append(_Measure(rng.dimension, rng.si_high, rng.raw))

        clause_measures: dict[str, list[_Measure]] = {}
        clause_ranges: dict[str, list[_MeasureRange]] = {}
        bundle_unitless: set[str] = set()
        for clause in bundle_clauses:
            corpus = self._clause_token_corpus(clause)
            measures, ranges, unitless = _extract_measurements(corpus)
            clause_measures[clause.clause_id] = measures
            clause_ranges[clause.clause_id] = ranges
            bundle_unitless |= unitless

        conflicts: list[str] = []
        basis_missing: list[str] = []
        contributing: list[str] = []

        for measure in sent_measures:
            matched_clause: str | None = None
            same_dimension = False
            for clause in bundle_clauses:
                cid = clause.clause_id
                peers = [m for m in clause_measures[cid] if m.dimension == measure.dimension]
                peer_ranges = [r for r in clause_ranges[cid] if r.dimension == measure.dimension]
                if not peers and not peer_ranges:
                    continue
                same_dimension = True
                if any(_values_match(measure.si_value, p.si_value) for p in peers) or any(
                    r.si_low - _VALUE_ABS_TOL <= measure.si_value <= r.si_high + _VALUE_ABS_TOL
                    for r in peer_ranges
                ):
                    matched_clause = cid
                    break
            if matched_clause is not None:
                contributing.append(matched_clause)
            elif same_dimension:
                conflicts.append(measure.raw)
            else:
                basis_missing.append(f"{measure.raw}({measure.dimension})")

        missing_unitless = sorted(sent_unitless - bundle_unitless)
        conflicts.extend(missing_unitless)

        if conflicts:
            return overlap_ratio, "NUMERIC_UNIT_CONFLICT", f"NUMERIC_CONFLICT:{','.join(conflicts)}", ()
        if basis_missing:
            return (
                overlap_ratio,
                "LIMIT_BASIS_NOT_FOUND",
                f"LIMIT_BASIS_NOT_FOUND:{','.join(basis_missing)}",
                (),
            )
        return overlap_ratio, "OK", "", tuple(dict.fromkeys(contributing))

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

        bundles: dict[tuple[str, str], list[GroundingClause]] = {}
        for clause in clauses:
            bundles.setdefault(self._bundle_key(clause), []).append(clause)

        verified: list[GroundedChecklistItem] = []
        rejected: list[RejectedClaimRecord] = []

        for sent in candidates_sentences:
            best_bundle: list[GroundingClause] | None = None
            best_score = -1.0
            best_contributing: tuple[str, ...] = ()
            # Strongest failing verdict across bundles, used only when no
            # bundle verifies the sentence.
            fallback_reject: tuple[float, str, str] | None = None

            for bundle_clauses in bundles.values():
                score, verdict, detail, contributing = self._score_sentence_against_bundle(
                    sent, bundle_clauses
                )
                if verdict == "EMPTY_SENTENCE":
                    continue
                if verdict in {"NUMERIC_UNIT_CONFLICT", "LIMIT_BASIS_NOT_FOUND"}:
                    if fallback_reject is None or score > fallback_reject[0]:
                        fallback_reject = (score, verdict, detail)
                    continue
                if score > best_score:
                    best_bundle = bundle_clauses
                    best_score = score
                    best_contributing = contributing

            if best_bundle is not None and best_score >= self.min_grounding_score:
                primary = max(
                    best_bundle,
                    key=lambda c: len(
                        _extract_tokens(sent) & _extract_tokens(self._clause_token_corpus(c))
                    ),
                )
                cited_ids = tuple(
                    dict.fromkeys((primary.clause_id, *best_contributing))
                )
                verified.append(
                    GroundedChecklistItem(
                        step_index=len(verified) + 1,
                        sentence=sent,
                        cited_clause_id=primary.clause_id,
                        cited_sop_id=primary.sop_id,
                        clause_code=primary.clause_code,
                        equipment_tag=primary.equipment_tag,
                        grounding_score=round(best_score, 4),
                        evidence_quote=primary.text,
                        cited_clause_ids=cited_ids,
                    )
                )
                continue

            if fallback_reject is not None:
                _, verdict, detail = fallback_reject
                rejected.append(
                    RejectedClaimRecord(
                        sentence=sent,
                        reason_code=verdict,
                        detail=detail,
                    )
                )
                continue

            rejected.append(
                RejectedClaimRecord(
                    sentence=sent,
                    reason_code="UNGROUNDED_CLAIM",
                    detail=f"Max grounding overlap {max(0.0, best_score):.3f} < {self.min_grounding_score}",
                )
            )

        total_claims = len(verified) + len(rejected)
        coverage = len(verified) / total_claims if total_claims > 0 else 0.0
        cited_ids = tuple(
            dict.fromkeys(
                cid
                for item in verified
                for cid in (item.cited_clause_ids or (item.cited_clause_id,))
            )
        )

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
