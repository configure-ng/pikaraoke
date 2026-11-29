"""Tests for the LRCLIB search and line pairing (lib/lrclib.py)."""

from unittest.mock import MagicMock, patch

import requests

from pikaraoke.lib import lrclib
from pikaraoke.lib.lrclib import map_lines_to_cues, normalize_line

_SYNCED_AB = "[00:01.00]hello world\n[00:05.00]goodbye world\n"


class TestParseLrc:
    def test_reads_timed_lines_in_order_and_skips_tags(self):
        lrc = "[ar:YOASOBI]\n[00:15.50]二人だけの\n[00:09.01] 沈むように \n[01:02.5]"

        assert lrclib.parse_lrc(lrc) == [(9.01, "沈むように"), (15.5, "二人だけの"), (62.5, "")]

    def test_a_repeated_line_shows_at_each_of_its_times(self):
        assert lrclib.parse_lrc("[00:01.00][00:30.00]chorus") == [(1.0, "chorus"), (30.0, "chorus")]

    def test_a_translation_under_a_line_is_dropped(self):
        lrc = "[00:05.00]夜に駆ける\n[00:05.00]Racing into the night"

        assert lrclib.parse_lrc(lrc) == [(5.0, "夜に駆ける")]


class TestCleanKey:
    def test_strips_parenthetical_and_feature_qualifiers(self):
        track, artist = lrclib.clean_key(
            "Best Part of Me (Live At Abbey Road)", "Ed Sheeran (Ft. Yebba)"
        )
        assert (track, artist) == ("Best Part of Me", "Ed Sheeran")

    def test_strips_trailing_feat(self):
        assert lrclib.clean_key("Song feat. Other", "Artist") == ("Song", "Artist")

    def test_leaves_clean_keys_untouched(self):
        assert lrclib.clean_key("Incomplete", "Backstreet Boys") == (
            "Incomplete",
            "Backstreet Boys",
        )

    def test_falls_back_when_cleaning_empties_a_field(self):
        # A title that is *only* a qualifier must not become empty.
        assert lrclib.clean_key("(Live)", "Artist") == ("(Live)", "Artist")


class TestSearch:
    @patch("pikaraoke.lib.lrclib.time.sleep")
    @patch("pikaraoke.lib.lrclib.requests.get")
    def test_parses_response_and_sends_cleaned_keys(self, mock_get, _sleep):
        resp = MagicMock()
        resp.json.return_value = [{"id": 1, "syncedLyrics": _SYNCED_AB}]
        mock_get.return_value = resp

        out = lrclib.search_track("Song (Remastered)", "Artist")

        assert out == [{"id": 1, "syncedLyrics": _SYNCED_AB}]
        assert mock_get.call_args.kwargs["params"] == {
            "track_name": "Song",
            "artist_name": "Artist",
        }

    @patch("pikaraoke.lib.lrclib.requests.get", side_effect=requests.RequestException("boom"))
    def test_network_error_returns_empty(self, _get):
        assert lrclib.search_track("T", "A") == []

    @patch("pikaraoke.lib.lrclib.time.sleep")
    @patch("pikaraoke.lib.lrclib.requests.get")
    def test_non_list_response_returns_empty(self, mock_get, _sleep):
        resp = MagicMock()
        resp.json.return_value = {"message": "not found"}
        mock_get.return_value = resp
        assert lrclib.search_track("T", "A") == []


class TestSelectCandidate:
    _SHEET = ["Hello world", "Goodbye world"]

    def test_picks_higher_mapping_rate(self):
        full = {"id": 1, "duration": 100.0, "syncedLyrics": _SYNCED_AB}
        partial = {"id": 2, "duration": 100.0, "syncedLyrics": "[00:01.00]hello world\n"}
        assert lrclib.select_candidate([partial, full], self._SHEET, None) is full

    def test_duration_breaks_map_rate_ties(self):
        near = {"id": 1, "duration": 198.0, "syncedLyrics": _SYNCED_AB}
        far = {"id": 2, "duration": 120.0, "syncedLyrics": _SYNCED_AB}
        assert lrclib.select_candidate([far, near], self._SHEET, 200.0) is near

    def test_none_when_no_synced_candidates(self):
        assert lrclib.select_candidate([{"id": 1, "plainLyrics": "x"}], self._SHEET, None) is None


class TestCueSpansForLines:
    def test_maps_timed_lines_onto_sheet(self):
        timed = lrclib.parse_lrc(_SYNCED_AB)
        spans = lrclib.cue_spans_for_lines(timed, ["Hello world", "Goodbye world"])
        # Each line ends at the next start; the last holds LAST_LINE_HOLD_S.
        assert spans == {0: (1.0, 5.0), 1: (5.0, 9.0)}

    def test_a_break_ends_the_line_before_it(self):
        timed = [(1.0, "hello world"), (3.0, ""), (5.0, "goodbye world")]
        spans = lrclib.cue_spans_for_lines(timed, ["Hello world", "Goodbye world"])
        assert spans == {0: (1.0, 3.0), 1: (5.0, 9.0)}

    def test_nothing_maps_to_nothing(self):
        timed = lrclib.parse_lrc(_SYNCED_AB)
        assert lrclib.cue_spans_for_lines(timed, ["totally different lyric"]) == {}


class TestNormalizeLine:
    def test_strips_punctuation_and_case(self):
        assert normalize_line("Don't stop, believin'!") == "dont stop believin"
        assert normalize_line("Don’t stop, believin’!") == "dont stop believin"

    def test_acute_accent_apostrophe_deleted_not_split(self):
        # U+00B4 NFKD-decomposes to space + combining mark; apostrophe
        # deletion must run before ASCII folding or "don´t" -> "don t".
        assert normalize_line("don´t") == "dont"

    def test_folds_homoglyphs_and_diacritics(self):
        assert normalize_line("as it did when we wеre young") == "as it did when we were young"
        assert normalize_line("cheese soufflé") == "cheese souffle"

    def test_strips_musical_notes_and_collapses_whitespace(self):
        assert normalize_line("♪  Hello   world ♪") == "hello world"

    def test_strips_html_tags_from_older_cleanup(self):
        assert normalize_line("<i>But I won't cry</i>") == "but i wont cry"

    def test_keeps_japanese(self):
        assert normalize_line("深い森 ♪") == "深い森"


class TestMapLinesToCues:
    def test_identical_lists_map_one_to_one(self):
        lines = ["alpha one", "beta two", "gamma three"]
        assert map_lines_to_cues(lines, list(lines)) == {0: 0, 1: 1, 2: 2}

    def test_cleanup_drift_in_punctuation_still_maps(self):
        bundle = ["don't stop", "♪ hello ♪"]
        cues = ["Dont stop!", "Hello"]
        assert map_lines_to_cues(bundle, cues) == {0: 0, 1: 1}

    def test_dropped_cue_skips_without_misparing(self):
        bundle = ["one", "two", "three"]
        cues = ["one", "three"]
        mapping = map_lines_to_cues(bundle, cues)
        assert mapping == {0: 0, 2: 1}

    def test_reworded_line_falls_out_of_mapping(self):
        bundle = ["one", "completely different words", "three"]
        cues = ["one", "two", "three"]
        mapping = map_lines_to_cues(bundle, cues)
        assert 1 not in mapping
        assert mapping[0] == 0 and mapping[2] == 2

    def test_near_equal_drift_still_maps(self):
        # g-dropping between lyric variants must not break the pairing.
        bundle = ["I've been waitin' forever right here"]
        cues = ["I've been waiting forever right here"]
        assert map_lines_to_cues(bundle, cues) == {0: 0}

    def test_repeated_chorus_pairs_each_instance_to_its_own_cues(self):
        # Both sides contain the chorus twice; the bundle's first instance
        # has small text drift. Exact-equality block matching used to pair
        # bundle instance 2 with cue instance 1, shifting every chorus cue
        # by a whole section (observed on NSYNC - Paradise).
        chorus = [
            "and all this time I've always wondered",
            "as it did when we were young",
            "right here for this moment",
        ]
        drifted = [
            "and all this time I've always wondered",
            "as it did when we wеre young",  # Cyrillic е watermark
            "right here for this moment",
        ]
        bundle = ["intro line one"] + drifted + ["bridge line here"] + chorus
        cues = ["intro line one"] + chorus + ["bridge line here"] + chorus
        mapping = map_lines_to_cues(bundle, cues)
        assert mapping == {i: i for i in range(len(bundle))}


class TestSearchLrclib:
    @patch("pikaraoke.lib.lrclib.requests.get")
    def test_keeps_timed_lyrics_of_sung_tracks_only(self, mock_get):
        mock_get.return_value.json.return_value = [
            {"id": 1, "syncedLyrics": _SYNCED_AB},
            {"id": 2, "syncedLyrics": None, "plainLyrics": "x"},
            {"id": 3, "syncedLyrics": _SYNCED_AB, "instrumental": True},
        ]

        assert [r["id"] for r in lrclib.search_lrclib("song")] == [1]
        assert mock_get.call_args.kwargs["params"] == {"q": "song"}
