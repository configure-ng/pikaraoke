"""LRCLIB (https://lrclib.net): an open database of lyrics timed line by line.

Two uses: the lyrics a song is shown with when nothing better is found
(lyrics.py), and a timing prior for lining lyrics up with a song's vocals
(lyric_align.py). The prior pairs each lyric line with an LRCLIB line by
text, so lines the audio cannot place still land near where they belong.
"""

import difflib
import logging
import re
import time

import requests

from pikaraoke.lib.token_align import fold_to_ascii

SEARCH_URL = "https://lrclib.net/api/search"
ENTRY_URL = "https://lrclib.net/api/get"
# LRCLIB asks clients to name themselves; nothing about the user goes with it.
_USER_AGENT = "PiKaraoke (https://github.com/configure-ng/pikaraoke)"
_TIMEOUT_S = 15
# Politeness delay after a structured search, per LRCLIB's API guidelines.
_POLITE_SLEEP_S = 0.3

_LRC_TAG = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
# Straight/curly apostrophes, backtick, acute accent.
_APOSTROPHES = re.compile("['‘’`´]")
_HTML_TAG = re.compile(r"<[^>]+>")
# Letters of any script survive: Japanese lines must still compare.
_NON_WORD = re.compile(r"[^\w ]+")

# Trailing feature credits ("(Ft. Yebba)", "feat. X") and trailing qualifiers
# ("(Live At Abbey Road)") that make a structured search miss the canonical
# recording. Only trailing groups go: a leading one is usually part of the
# title ("(I Can't Get No) Satisfaction").
_FEAT = re.compile(r"\s*[(\[]?\s*(?:feat\.?|ft\.?|featuring)\b.*$", re.IGNORECASE)
_TRAILING_PAREN = re.compile(r"\s*[(\[][^)\]]*[)\]]\s*$")

# A line has no end stamp of its own: it ends where the next begins, and the
# last one is held this long.
LAST_LINE_HOLD_S = 4.0

# Minimum text similarity for a lyric line and an LRCLIB line to pair. 0.65
# admits cross-split mis-pairs ("a whole new world" ~ "whole new world with
# you"); 0.85 drops them while keeping "waitin'"/"waiting" paired.
_MAP_MIN_RATIO = 0.85
# Cost of skipping a line in the pairing: small but nonzero, so contiguous
# runs beat scattered skips when the match scores tie.
_MAP_GAP_COST = 0.05


def parse_lrc(lrc: str) -> list[tuple[float, str]]:
    """(start seconds, text) per line, in time order; an empty text is a break.

    A line with several time tags repeats at each. Where a time has two lines
    (a translation under the original), the first is kept.
    """
    lines: dict[float, str] = {}
    for raw in lrc.splitlines():
        tags = list(_LRC_TAG.finditer(raw))
        if not tags:
            continue
        text = raw[tags[-1].end() :].strip()
        for tag in tags:
            start = round(int(tag.group(1)) * 60 + float(tag.group(2)), 2)
            lines.setdefault(start, text)
    return sorted(lines.items())


def cue_spans(lines: list[tuple[float, str]]) -> tuple[list[str], list[tuple[float, float]]]:
    """The sung lines' texts and (start, end) spans: each ends where the next
    line (or break) begins."""
    texts, spans = [], []
    for i, (start, text) in enumerate(lines):
        if not text:
            continue
        end = lines[i + 1][0] if i + 1 < len(lines) else start + LAST_LINE_HOLD_S
        texts.append(text)
        spans.append((start, end))
    return texts, spans


def normalize_line(text: str) -> str:
    """Casefolded, word-characters-only form used to pair lyric lines.

    Apostrophes are deleted, not spaced, so "don't" == "dont"; homoglyphs and
    accents fold to ASCII so a watermarked line still pairs.
    """
    # Apostrophes before folding: NFKD splits the acute accent into a space
    # and a combining mark, which would turn "don´t" into "don t".
    text = _APOSTROPHES.sub("", _HTML_TAG.sub(" ", text.lower()))
    return " ".join(_NON_WORD.sub(" ", fold_to_ascii(text)).replace("_", " ").split())


def map_lines_to_cues(lyric_lines: list[str], cue_texts: list[str]) -> dict[int, int]:
    """Lyric line index -> cue index, by fuzzy order-preserving alignment.

    Needleman-Wunsch on per-line similarity rather than exact block matching:
    when a chorus appears twice on both sides but the first instances differ
    slightly, exact matching pairs instance 2 with instance 1 and shifts every
    cue by a whole chorus.
    """
    a = [normalize_line(t) for t in lyric_lines]
    b = [normalize_line(t) for t in cue_texts]
    n, m = len(a), len(b)
    sim = [[0.0] * m for _ in range(n)]
    for i in range(n):
        if not a[i]:
            continue
        sm = difflib.SequenceMatcher(autojunk=False)
        sm.set_seq2(a[i])
        for j in range(m):
            if not b[j]:
                continue
            sm.set_seq1(b[j])
            if sm.real_quick_ratio() < _MAP_MIN_RATIO or sm.quick_ratio() < _MAP_MIN_RATIO:
                continue
            ratio = sm.ratio()
            if ratio >= _MAP_MIN_RATIO:
                sim[i][j] = ratio

    # h[i][j]: best score aligning a[:i] with b[:j].
    h = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = h[i - 1][j - 1] + sim[i - 1][j - 1] if sim[i - 1][j - 1] else None
            skip = max(h[i - 1][j], h[i][j - 1]) - _MAP_GAP_COST
            h[i][j] = skip if best is None or skip > best else best

    mapping: dict[int, int] = {}
    i, j = n, m
    while i > 0 and j > 0:
        if sim[i - 1][j - 1] and h[i][j] == h[i - 1][j - 1] + sim[i - 1][j - 1]:
            mapping[i - 1] = j - 1
            i -= 1
            j -= 1
        elif h[i - 1][j] >= h[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return mapping


def cue_spans_for_lines(
    timed: list[tuple[float, str]], lyric_lines: list[str]
) -> dict[int, tuple[float, float]]:
    """{lyric line index: (start, end)} for the lines that pair with a timed line."""
    texts, spans = cue_spans(timed)
    return {lid: spans[ci] for lid, ci in map_lines_to_cues(lyric_lines, texts).items()}


def _get_json(url: str, params: dict | None = None) -> list | dict | None:
    try:
        response = requests.get(
            url, params=params, headers={"User-Agent": _USER_AGENT}, timeout=_TIMEOUT_S
        )
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError) as e:
        logging.warning(f"LRCLIB: {url} {params or ''} failed: {e}")
        return None


def _get(params: dict) -> list[dict] | None:
    results = _get_json(SEARCH_URL, params)
    if results is None:
        return None
    return results if isinstance(results, list) else []


def get_entry(lrclib_id: int) -> dict | None:
    """One LRCLIB entry by its id, or None if it has no timed lyrics."""
    entry = _get_json(f"{ENTRY_URL}/{lrclib_id}")
    return entry if isinstance(entry, dict) and entry.get("syncedLyrics") else None


def search_lrclib(query: str) -> list[dict]:
    """LRCLIB's matches for a free-text query, with timed lyrics only."""
    results = _get({"q": query}) or []
    return [r for r in results if r.get("syncedLyrics") and not r.get("instrumental")]


def clean_key(track: str, artist: str) -> tuple[str, str]:
    """Tidy a title and artist for a structured search: no feature credits or
    trailing qualifiers. Falls back to the original if cleaning empties one."""
    clean_track = _strip_trailing_parens(_FEAT.sub("", track))
    clean_artist = _strip_trailing_parens(_FEAT.sub("", artist))
    return clean_track or track.strip(), clean_artist or artist.strip()


def _strip_trailing_parens(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = _TRAILING_PAREN.sub("", text).strip()
    return text


def search_track(track: str, artist: str) -> list[dict]:
    """LRCLIB's records for a title and artist (a Genius pick's), timed or not."""
    track, artist = clean_key(track, artist)
    results = _get({"track_name": track, "artist_name": artist})
    if results is None:
        return []
    time.sleep(_POLITE_SLEEP_S)
    return results


def select_candidate(records: list[dict], sheet: list[str], duration: float | None) -> dict | None:
    """The timed record whose lines best pair with the lyric sheet, ties going
    to the one nearest the video's length.

    No timing is judged here: the prior's own anchor check does that, so a
    record with the right words but the wrong timing is ignored there.
    """
    best, best_key = None, None
    for record in records:
        if not record.get("syncedLyrics"):
            continue
        texts, _ = cue_spans(parse_lrc(record["syncedLyrics"]))
        if not texts:
            continue
        rate = len(map_lines_to_cues(sheet, texts)) / len(sheet) if sheet else 0.0
        try:
            length = float(record.get("duration") or 0.0)
        except (TypeError, ValueError):
            length = 0.0
        key = (rate, -abs(length - duration) if duration is not None else 0.0)
        if best_key is None or key > best_key:
            best, best_key = record, key
    return best
