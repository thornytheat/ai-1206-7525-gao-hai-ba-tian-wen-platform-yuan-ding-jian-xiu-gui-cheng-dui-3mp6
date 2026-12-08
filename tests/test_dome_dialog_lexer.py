"""Unit tests for dome_dialog_lexer subpackage."""

from __future__ import annotations

import unittest

from observatory_dome_rag.dome_dialog_lexer import (
    DialogTurn,
    DomeDialogLexerService,
)


class TestDomeDialogLexer(unittest.TestCase):
    def setUp(self) -> None:
        self.lexer = DomeDialogLexerService()

    def test_nfkc_bom_emoji_exact_char_and_byte_spans(self) -> None:
        raw = "\ufeffＭ１主镜\u200b铝膜脱附🔭，e\u0301ncoder锁止⚠️"
        lexed = self.lexer.lex(raw)
        self.assertNotIn("\ufeff", lexed.normalized_text)
        self.assertNotIn("\u200b", lexed.normalized_text)
        self.assertNotIn("🔭", lexed.normalized_text)
        self.assertIn("M1主镜铝膜脱附", lexed.normalized_text)
        self.assertGreaterEqual(len(lexed.tokens), 4)
        for idx, tok in enumerate(lexed.tokens):
            self.assertEqual(lexed.slice_raw_by_token(idx), tok.orig_slice)
            self.assertEqual(lexed.slice_bytes_by_token(idx), tok.orig_slice)

    def test_ligature_and_combining_mark_span_alignment(self) -> None:
        raw = "ﬁne-tune e\u0301talon ２．５米"
        lexed = self.lexer.lex(raw)
        self.assertIn("fine-tune", lexed.normalized_text)
        self.assertIn("2.5米", lexed.normalized_text)
        for idx in range(len(lexed.tokens)):
            self.assertEqual(lexed.slice_raw_by_token(idx), lexed.slice_bytes_by_token(idx))

    def test_multi_turn_bay_and_subsystem_coreference(self) -> None:
        turns = [
            DialogTurn(
                turn_index=0,
                speaker="engineer",
                utterance="我们在阿里4.2米圆顶准备检查主镜镀铝腔室。",
                station_hint="OBS-ALI-5100",
                bay_hint="Ali-4.2m-Dome-A",
            )
        ]
        lexed = self.lexer.lex("刚才那台圆顶的真空度要抽到多少？", history=turns)
        self.assertEqual(lexed.inferred_station, "OBS-ALI-5100")
        self.assertEqual(lexed.inferred_bay, "Ali-4.2m-Dome-A")
        self.assertEqual(lexed.inferred_subsystem, "primary_mirror_aluminizing")
        self.assertEqual(len(lexed.coreferences), 1)
        self.assertIn("Ali-4.2m-Dome-A", lexed.resolved_query)

    def test_empty_and_noise_only_utterance_handled_safely(self) -> None:
        lexed = self.lexer.lex("\ufeff\u200b\u200c🔭⚠️   \n\t")
        self.assertEqual(lexed.normalized_text, "")
        self.assertEqual(lexed.tokens, ())
        self.assertIn("EMPTY_AFTER_CLEANING", lexed.diagnostics)

    def test_cjk_domain_terms_and_alphanumeric_thresholds_preserved(self) -> None:
        raw = "CCD杜瓦回温速率1.5 K/min，漏率低于1.0e-9 Pa·m3/s。"
        lexed = self.lexer.lex(raw)
        token_strings = {t.token for t in lexed.tokens}
        self.assertIn("ccd", token_strings)
        self.assertIn("1.5", token_strings)
        self.assertIn("1.0e-9", token_strings)
        self.assertIn("杜瓦", token_strings)
        self.assertEqual(lexed.inferred_subsystem, "cryo_camera_vacuum")

    def test_explicit_station_overrides_history_station(self) -> None:
        turns = [
            DialogTurn(
                turn_index=0,
                speaker="engineer",
                utterance="冷湖2.5米圆顶方位导轨润滑",
                station_hint="OBS-LEN-4200",
                bay_hint="Lenghu-2.5m-Dome-A",
            )
        ]
        lexed = self.lexer.lex("它需要涂哪种润滑脂？", history=turns, explicit_station="OBS-ALI-5100")
        self.assertEqual(lexed.inferred_station, "OBS-ALI-5100")
        self.assertEqual(lexed.inferred_subsystem, "azimuth_rail")


if __name__ == "__main__":
    unittest.main()
