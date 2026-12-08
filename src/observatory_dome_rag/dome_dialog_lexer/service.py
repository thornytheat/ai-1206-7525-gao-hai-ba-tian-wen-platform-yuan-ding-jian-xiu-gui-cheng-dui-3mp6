"""Multi-turn observatory dialog cleaning, NFKC alignment, and coreference service."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from .contracts import (
    CoreferenceBinding,
    DialogTurn,
    LexedObservatoryQuery,
    SpanAlignedToken,
)

ZERO_WIDTH_CHARS = frozenset({"\ufeff", "\u200b", "\u200c", "\u200d", "\u2060", "\u00ad", "\ufe0e", "\ufe0f"})

BAY_ALIASES: dict[str, tuple[str, str]] = {
    "4.2米": ("OBS-ALI-5100", "Ali-4.2m-Dome-A"),
    "4.2m": ("OBS-ALI-5100", "Ali-4.2m-Dome-A"),
    "ali-4.2m-dome-a": ("OBS-ALI-5100", "Ali-4.2m-Dome-A"),
    "1.6米": ("OBS-ALI-5100", "Ali-1.6m-Dome-B"),
    "1.6m": ("OBS-ALI-5100", "Ali-1.6m-Dome-B"),
    "ali-1.6m-dome-b": ("OBS-ALI-5100", "Ali-1.6m-Dome-B"),
    "2.5米": ("OBS-LEN-4200", "Lenghu-2.5m-Dome-A"),
    "2.5m": ("OBS-LEN-4200", "Lenghu-2.5m-Dome-A"),
    "冷湖": ("OBS-LEN-4200", "Lenghu-2.5m-Dome-A"),
    "阿里": ("OBS-ALI-5100", "Ali-4.2m-Dome-A"),
    "高美古": ("OBS-GAO-3200", "Gaomeigu-2.4m-Dome-A"),
    "2.4米": ("OBS-GAO-3200", "Gaomeigu-2.4m-Dome-A"),
    "南山": ("OBS-XIN-2080", "Nanshan-1.2m-Dome-A"),
    "1.2米": ("OBS-XIN-2080", "Nanshan-1.2m-Dome-A"),
}

SUBSYSTEM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "shutter_drive": ("快门", "天窗", "双叶", "shutter", "插销", "断路器", "齿形带", "胶条"),
    "primary_mirror_aluminizing": ("主镜", "镀铝", "脱附", "脱膜", "溅射", "铝膜", "镀膜", "aluminizing", "mirror"),
    "cryo_camera_vacuum": ("冷相机", "杜瓦", "分子泵", "回温", "检漏", "cryo", "dewar", "vacuum", "液氮"),
    "azimuth_rail": ("方位", "导轨", "小齿轮", "润滑", "azimuth", "rail"),
    "emergency_interlock": ("越权", "地震锁", "高压配电", "急停", "interlock", "override"),
}

DOMAIN_CJK_TERMS: tuple[str, ...] = (
    "主镜", "副镜", "铝膜", "脱附", "脱膜", "镀铝", "溅射", "镀膜", "微晶玻璃",
    "圆顶", "双叶", "快门", "天窗", "插销", "锁止", "断路器", "蓄能器", "力矩",
    "冷相机", "杜瓦", "分子泵", "回温", "破真空", "检漏", "氦质谱", "液氮", "冷头",
    "方位", "导轨", "润滑脂", "结霜", "风速", "联锁", "越权", "地震锁", "防雨胶条",
    "高真空", "水汽分压", "氯化铁", "去离子水", "热碱", "氢氧化钾", "编码器", "联轴器",
)

ANAPHOR_TOKENS: tuple[str, ...] = (
    "那台", "该台", "这台", "那个圆顶", "该圆顶", "它", "上述", "刚才那台",
    "同一个", "that dome", "that bay", "same bay", "its", "this shutter",
)


def _is_emoji_or_symbol(ch: str) -> bool:
    code = ord(ch)
    if 0x1F000 <= code <= 0x1FAFF:
        return True
    if 0x2600 <= code <= 0x27BF:
        return True
    if 0xFE00 <= code <= 0xFE0F:
        return True
    return False


class DomeDialogLexerService:
    """Clean observatory engineer utterances while preserving exact char & byte spans."""

    _ASCII_TERM_RE = re.compile(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", re.IGNORECASE)
    _CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

    def clean_with_alignment(
        self,
        raw_utterance: str,
    ) -> tuple[str, list[tuple[int, int, int, int]], list[str]]:
        """Normalize raw text (BOM/ZWSP/emoji strip + NFKC) and track per-char source spans.

        Returns:
            normalized_text: Cleaned NFKC string.
            char_map: List aligned to normalized_text characters, where each tuple is
                (orig_char_start, orig_char_end, orig_byte_start, orig_byte_end).
            stripped_artifacts: Descriptions of removed noise artifacts.
        """
        if not raw_utterance:
            return "", [], []

        byte_offsets = [0]
        running_bytes = 0
        for ch in raw_utterance:
            running_bytes += len(ch.encode("utf-8"))
            byte_offsets.append(running_bytes)

        norm_chars: list[str] = []
        char_map: list[tuple[int, int, int, int]] = []
        stripped: list[str] = []

        for idx, ch in enumerate(raw_utterance):
            b_start = byte_offsets[idx]
            b_end = byte_offsets[idx + 1]

            if ch == "\ufeff":
                stripped.append(f"BOM@{idx}")
                continue
            if ch in ZERO_WIDTH_CHARS or unicodedata.category(ch) == "Cf":
                stripped.append(f"ZW@{idx}")
                continue
            if _is_emoji_or_symbol(ch):
                stripped.append(f"EMOJI@{idx}")
                continue

            if unicodedata.combining(ch) != 0 and norm_chars:
                prev_char = norm_chars[-1]
                composed = unicodedata.normalize("NFC", prev_char + ch)
                prev_cs, _, prev_bs, _ = char_map[-1]
                if len(composed) == 1:
                    norm_chars[-1] = composed
                    char_map[-1] = (prev_cs, idx + 1, prev_bs, b_end)
                else:
                    norm_chars.append(ch)
                    char_map.append((idx, idx + 1, b_start, b_end))
                continue

            if ch in {"\r", "\n", "\t"}:
                if norm_chars and norm_chars[-1] == " ":
                    prev_cs, _, prev_bs, _ = char_map[-1]
                    char_map[-1] = (prev_cs, idx + 1, prev_bs, b_end)
                    continue
                norm_chars.append(" ")
                char_map.append((idx, idx + 1, b_start, b_end))
                continue

            nfkc_piece = unicodedata.normalize("NFKC", ch)
            for sub_ch in nfkc_piece:
                if sub_ch == " " and norm_chars and norm_chars[-1] == " ":
                    prev_cs, _, prev_bs, _ = char_map[-1]
                    char_map[-1] = (prev_cs, idx + 1, prev_bs, b_end)
                    continue
                norm_chars.append(sub_ch)
                char_map.append((idx, idx + 1, b_start, b_end))

        while norm_chars and norm_chars[0] == " ":
            norm_chars.pop(0)
            char_map.pop(0)
        while norm_chars and norm_chars[-1] == " ":
            norm_chars.pop()
            char_map.pop()

        return "".join(norm_chars), char_map, stripped

    def _emit_span_token(
        self,
        raw_utterance: str,
        norm_text: str,
        char_map: list[tuple[int, int, int, int]],
        n_start: int,
        n_end: int,
        kind: str,
        override_text: str | None = None,
    ) -> SpanAlignedToken:
        span_entries = char_map[n_start:n_end]
        orig_cs = min(entry[0] for entry in span_entries)
        orig_ce = max(entry[1] for entry in span_entries)
        orig_bs = min(entry[2] for entry in span_entries)
        orig_be = max(entry[3] for entry in span_entries)
        token_text = (override_text or norm_text[n_start:n_end]).lower()
        return SpanAlignedToken(
            token=token_text,
            norm_start=n_start,
            norm_end=n_end,
            orig_char_start=orig_cs,
            orig_char_end=orig_ce,
            orig_byte_start=orig_bs,
            orig_byte_end=orig_be,
            orig_slice=raw_utterance[orig_cs:orig_ce],
            token_kind=kind,
        )

    def _tokenize_aligned(
        self,
        raw_utterance: str,
        norm_text: str,
        char_map: list[tuple[int, int, int, int]],
    ) -> list[SpanAlignedToken]:
        tokens: list[SpanAlignedToken] = []
        if not norm_text:
            return tokens

        for m in self._ASCII_TERM_RE.finditer(norm_text):
            tokens.append(
                self._emit_span_token(
                    raw_utterance, norm_text, char_map, m.start(), m.end(), "alnum"
                )
            )

        for m in self._CJK_RUN_RE.finditer(norm_text):
            run_start, run_end = m.start(), m.end()
            run_str = norm_text[run_start:run_end]
            matched_subspans: set[tuple[int, int]] = set()
            for term in DOMAIN_CJK_TERMS:
                pos = 0
                while True:
                    hit = run_str.find(term, pos)
                    if hit == -1:
                        break
                    s_idx = run_start + hit
                    e_idx = s_idx + len(term)
                    if (s_idx, e_idx) not in matched_subspans:
                        matched_subspans.add((s_idx, e_idx))
                        tokens.append(
                            self._emit_span_token(
                                raw_utterance, norm_text, char_map, s_idx, e_idx, "cjk_domain"
                            )
                        )
                    pos = hit + 1

            for offset in range(len(run_str)):
                if offset + 2 <= len(run_str):
                    pair = (run_start + offset, run_start + offset + 2)
                    if pair not in matched_subspans:
                        tokens.append(
                            self._emit_span_token(
                                raw_utterance,
                                norm_text,
                                char_map,
                                pair[0],
                                pair[1],
                                "cjk_bigram",
                            )
                        )
                elif len(run_str) == 1:
                    tokens.append(
                        self._emit_span_token(
                            raw_utterance,
                            norm_text,
                            char_map,
                            run_start,
                            run_end,
                            "cjk_unigram",
                        )
                    )

        tokens.sort(key=lambda t: (t.norm_start, t.norm_end, t.token_kind))
        return tokens

    def _infer_entities(self, text_lower: str) -> tuple[str, str, str]:
        station = ""
        bay = ""
        subsystem = ""
        for alias, (st, b_name) in BAY_ALIASES.items():
            if alias in text_lower:
                station = st
                bay = b_name
                break
        for sub_name, keywords in SUBSYSTEM_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                subsystem = sub_name
                break
        return station, bay, subsystem

    def lex(
        self,
        raw_utterance: str,
        history: Sequence[DialogTurn] = (),
        explicit_station: str = "",
        explicit_bay: str = "",
    ) -> LexedObservatoryQuery:
        """Normalize utterance, compute span-aligned tokens, and resolve turn coreference."""
        norm_text, char_map, stripped = self.clean_with_alignment(raw_utterance)
        tokens = self._tokenize_aligned(raw_utterance, norm_text, char_map)

        norm_lower = norm_text.lower()
        cur_station, cur_bay, cur_sub = self._infer_entities(norm_lower)
        if explicit_station:
            cur_station = explicit_station
        if explicit_bay:
            cur_bay = explicit_bay

        hist_station = ""
        hist_bay = ""
        hist_sub = ""
        hist_turn_idx = -1
        for turn in sorted(history, key=lambda t: t.turn_index):
            t_norm, _, _ = self.clean_with_alignment(turn.utterance)
            t_st, t_bay, t_sub = self._infer_entities(t_norm.lower())
            if turn.station_hint or t_st:
                hist_station = turn.station_hint or t_st
                hist_turn_idx = turn.turn_index
            if turn.bay_hint or t_bay:
                hist_bay = turn.bay_hint or t_bay
                hist_turn_idx = turn.turn_index
            if turn.subsystem_hint or t_sub:
                hist_sub = turn.subsystem_hint or t_sub
                hist_turn_idx = turn.turn_index

        coreferences: list[CoreferenceBinding] = []
        has_anaphor = any(marker in norm_lower for marker in ANAPHOR_TOKENS)
        final_station = cur_station or hist_station
        final_bay = cur_bay or hist_bay
        final_sub = cur_sub or hist_sub

        if (has_anaphor or not cur_bay or not cur_sub) and hist_turn_idx >= 0:
            trigger = next((m for m in ANAPHOR_TOKENS if m in norm_lower), "implicit_context")
            if final_station or final_bay or final_sub:
                coreferences.append(
                    CoreferenceBinding(
                        anaphor=trigger,
                        resolved_station=final_station,
                        resolved_bay=final_bay,
                        resolved_subsystem=final_sub,
                        source_turn_index=hist_turn_idx,
                        confidence=0.92 if has_anaphor else 0.78,
                    )
                )

        anchor_parts = [p for p in (final_station, final_bay, final_sub) if p]
        resolved_query = norm_text
        if anchor_parts and coreferences:
            resolved_query = f"{norm_text} [{' '.join(anchor_parts)}]".strip()

        seen_terms: dict[str, None] = {}
        for tok in tokens:
            seen_terms.setdefault(tok.token, None)
        for anchor in anchor_parts:
            seen_terms.setdefault(anchor.lower(), None)

        diagnostics: list[str] = []
        if not norm_text:
            diagnostics.append("EMPTY_AFTER_CLEANING")
        if stripped:
            diagnostics.append(f"STRIPPED_{len(stripped)}_NOISE_ARTIFACTS")
        if coreferences:
            diagnostics.append(f"COREF_BOUND_TURN_{hist_turn_idx}")

        return LexedObservatoryQuery(
            raw_utterance=raw_utterance,
            normalized_text=norm_text,
            resolved_query=resolved_query,
            stripped_artifacts=tuple(stripped),
            tokens=tuple(tokens),
            search_terms=tuple(seen_terms.keys()),
            coreferences=tuple(coreferences),
            inferred_station=final_station,
            inferred_bay=final_bay,
            inferred_subsystem=final_sub,
            diagnostics=tuple(diagnostics),
        )
