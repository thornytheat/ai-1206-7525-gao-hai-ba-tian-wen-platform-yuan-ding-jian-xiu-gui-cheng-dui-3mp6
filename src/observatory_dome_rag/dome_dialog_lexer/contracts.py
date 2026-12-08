"""Data contracts for multi-turn observatory dialog normalization and offset spans."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DialogTurn:
    """Single historical conversation turn from an observatory engineer."""

    turn_index: int
    speaker: str
    utterance: str
    station_hint: str = ""
    bay_hint: str = ""
    subsystem_hint: str = ""


@dataclass(frozen=True)
class SpanAlignedToken:
    """Normalized lexical token aligned back to raw character and UTF-8 byte offsets."""

    token: str
    norm_start: int
    norm_end: int
    orig_char_start: int
    orig_char_end: int
    orig_byte_start: int
    orig_byte_end: int
    orig_slice: str
    token_kind: str


@dataclass(frozen=True)
class CoreferenceBinding:
    """Resolved anchor for anaphoric references across multi-turn dome inquiries."""

    anaphor: str
    resolved_station: str
    resolved_bay: str
    resolved_subsystem: str
    source_turn_index: int
    confidence: float


@dataclass(frozen=True)
class LexedObservatoryQuery:
    """Cleaned query artifact carrying exact token spans and coreference bindings."""

    raw_utterance: str
    normalized_text: str
    resolved_query: str
    stripped_artifacts: tuple[str, ...]
    tokens: tuple[SpanAlignedToken, ...]
    search_terms: tuple[str, ...]
    coreferences: tuple[CoreferenceBinding, ...]
    inferred_station: str = ""
    inferred_bay: str = ""
    inferred_subsystem: str = ""
    diagnostics: tuple[str, ...] = field(default_factory=tuple)

    def slice_raw_by_token(self, token_index: int) -> str:
        """Return verbatim substring from raw_utterance using stored char offsets."""
        tok = self.tokens[token_index]
        return self.raw_utterance[tok.orig_char_start : tok.orig_char_end]

    def slice_bytes_by_token(self, token_index: int) -> str:
        """Return verbatim substring decoded from raw UTF-8 byte offsets."""
        tok = self.tokens[token_index]
        raw_bytes = self.raw_utterance.encode("utf-8")
        return raw_bytes[tok.orig_byte_start : tok.orig_byte_end].decode("utf-8")
