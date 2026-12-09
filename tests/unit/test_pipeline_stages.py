"""Tests for the karaoke pipeline's stages, with the model workers faked."""

import json
from pathlib import Path

import pytest

from pikaraoke.lib import chart
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.lyrics import build_lyrics
from pikaraoke.pipeline.config import PipelineConfig
from pikaraoke.pipeline.context import (
    CancelToken,
    Phase,
    PipelineCancelled,
    StageContext,
)
from pikaraoke.pipeline.stages.lyric_align import regroup_words
from pikaraoke.pipeline.stages.lyric_source import (
    CAPTIONS_FILE,
    NO_CAPTIONS_FILE,
    LyricSourceStage,
    lrclib_lines,
    sheet_from_lines,
)
from pikaraoke.pipeline.stages.results import (
    NoteChartStage,
    SaveLyricsStage,
    lyrics_json,
)
from pikaraoke.pipeline.workers.calls import model_call
from pikaraoke.pipeline.workers.protocol import WorkerCancelled

SONG = "/songs/Fukai Mori - Do As Infinity---abcdefghijk.mp4"

LRCLIB = [(12.0, "Ikutsu kanashimi"), (16.0, "Kimi no kokoro"), (20.0, "")]


class _Worker:
    """A model worker that answers each op with what the test says."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def call(self, op, on_started=None, **params):
        self.calls.append((op, params))
        if on_started:
            on_started(1)
        answer = self.answers[op]
        return answer(**params) if callable(answer) else answer


class _Workers:
    def __init__(self, stem=None, whisper=None):
        self.stem = _Worker(stem or {})
        self.whisper = _Worker(whisper or {})


@pytest.fixture
def db(tmp_path):
    db = KaraokeDatabase(str(tmp_path / "pikaraoke.db"))
    db.insert_songs([{"file_path": SONG, "youtube_id": "abcdefghijk", "format": "mp4"}])
    return db


def _ctx(tmp_path, choice=None):
    (tmp_path / "files").mkdir(exist_ok=True)
    (tmp_path / "tmp").mkdir(exist_ok=True)
    return StageContext(
        song_path=Path(SONG),
        files_dir=tmp_path / "files",
        tmp_dir=tmp_path / "tmp",
        config=PipelineConfig(),
        cancel=CancelToken(),
        lyrics_choice=choice,
    )


def _store_lrclib(db, offset=2.0):
    """LRCLIB lyrics as the lyrics lookup stores them: in the original's time."""
    lyrics = build_lyrics([(t - offset, text) for t, text in LRCLIB])
    lyrics["source"] = {"lrclib_id": 1, "duration": 200}
    db.set_lyrics(SONG, json.dumps(lyrics), offset)


# --- Japanese word timing ---


def test_whisper_pieces_are_cut_again_at_word_boundaries():
    words = [
        {"word": "夜", "start": 1.0, "end": 1.2},
        {"word": "に駆", "start": 1.2, "end": 1.6},
        {"word": "ける", "start": 1.6, "end": 2.0},
    ]

    regrouped = regroup_words(words, ["夜", "に", "駆ける"])

    assert [w["word"] for w in regrouped] == ["夜", "に", "駆ける"]
    assert regrouped[0] == {"word": "夜", "start": 1.0, "end": 1.2}
    assert regrouped[1]["start"] == 1.2 and regrouped[1]["end"] == pytest.approx(1.4)
    assert regrouped[2]["start"] == pytest.approx(1.4) and regrouped[2]["end"] == 2.0


def test_a_word_whisper_missed_takes_its_neighbours_time():
    words = [{"word": "夜", "start": 1.0, "end": 1.2}, {"word": "ける", "start": 1.6, "end": 2.0}]

    regrouped = regroup_words(words, ["夜", "に", "ける"])

    assert regrouped[1] == {"word": "に", "start": 1.2, "end": 1.2}


# --- Lyric sheets ---


def test_a_japanese_sheet_is_aligned_word_by_word():
    sheet = sheet_from_lines(["夜に駆ける", "...", "沈むように"], "lrclib")

    assert sheet.lines == ["夜に駆ける", "沈むように"]
    assert sheet.japanese
    assert sheet.align_lines[0].split() == ["夜", "に", "駆ける"]


def test_lrclib_lines_are_read_in_video_time(db):
    _store_lrclib(db, offset=2.0)

    assert lrclib_lines(db.get_lyrics(SONG)) == [list(line) for line in LRCLIB]


def _source(db, captions=None, sung="en", auto=None):
    fetched = []

    def fetch(url, language, dest):
        fetched.append((url, language))
        if captions is None:
            return None
        path = f"{dest}/captions.en.srt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(captions)
        return path

    def language(ctx):
        fetched.append(("detected", sung))
        return sung

    def fetch_auto(url, dest):
        fetched.append((url, "auto"))
        if auto is None:
            return None
        path = f"{dest}/captions.srt"
        with open(path, "w", encoding="utf-8") as f:
            f.write(auto)
        return path

    stage = LyricSourceStage(
        db,
        genius=lambda: None,
        get_duration=lambda s: 200,
        language=language,
        fetch_captions=fetch,
        fetch_auto_captions=fetch_auto,
    )
    return stage, fetched


AGREEING_SRT = """1
00:00:12,000 --> 00:00:15,500
Ikutsu kanashimi

2
00:00:16,000 --> 00:00:19,000
Kimi no kokoro
"""


def test_lrclib_lyrics_are_lined_up_when_there_are_no_captions(db, tmp_path):
    _store_lrclib(db)
    stage, fetched = _source(db)
    ctx = _ctx(tmp_path)

    stage.run(ctx)

    sheet = ctx.artifacts["sheet"]
    assert sheet.origin == "lrclib" and sheet.lines == ["Ikutsu kanashimi", "Kimi no kokoro"]
    assert sheet.cues[0][0] == 12.0
    assert fetched == [("detected", "en"), ("https://www.youtube.com/watch?v=abcdefghijk", "en")]
    assert (ctx.files_dir / NO_CAPTIONS_FILE).is_file()


def test_captions_agreeing_with_lrclib_are_preferred_and_kept(db, tmp_path):
    _store_lrclib(db)
    stage, _ = _source(db, captions=AGREEING_SRT)
    ctx = _ctx(tmp_path)

    stage.run(ctx)

    assert ctx.artifacts["sheet"].origin == "captions"
    assert (ctx.files_dir / CAPTIONS_FILE).is_file()


def test_captions_are_fetched_once(db, tmp_path):
    stage, fetched = _source(db)
    stage.run(_ctx(tmp_path))
    stage.run(_ctx(tmp_path))

    assert [f for f in fetched if f[0] != "detected"] == [
        ("https://www.youtube.com/watch?v=abcdefghijk", "en")
    ]


def test_captions_are_fetched_in_the_language_sung(db, tmp_path):
    stage, fetched = _source(db, sung="es")
    ctx = _ctx(tmp_path)

    stage.run(ctx)

    assert fetched[-1][1] == "es"


def test_japanese_lyrics_fetch_japanese_captions_without_listening(db, tmp_path):
    db.set_lyrics(SONG, json.dumps(build_lyrics([(1.0, "夜に駆ける")])), 0.0)
    stage, fetched = _source(db)

    stage.run(_ctx(tmp_path))

    assert fetched == [("https://www.youtube.com/watch?v=abcdefghijk", "ja")]


def test_picked_captions_fall_back_to_the_automatic_ones(db, tmp_path):
    _store_lrclib(db)
    stage, _ = _source(db, auto="1\n00:00:01,000 --> 00:00:02,000\nHeard by YouTube\n")
    ctx = _ctx(tmp_path, {"source": "captions"})

    stage.run(ctx)

    assert ctx.artifacts["sheet"].lines == ["Heard by YouTube"]


def test_the_uploaders_captions_come_before_the_automatic_ones(db, tmp_path):
    stage, fetched = _source(db, captions=AGREEING_SRT, auto="unused")
    ctx = _ctx(tmp_path, {"source": "captions"})

    stage.run(ctx)

    assert ctx.artifacts["sheet"].lines == ["Ikutsu kanashimi", "Kimi no kokoro"]
    assert (fetched[-1][1]) == "en"


def test_automatic_captions_are_not_taken_unasked(db, tmp_path):
    stage, _ = _source(db, auto=AGREEING_SRT)
    ctx = _ctx(tmp_path)

    stage.run(ctx)

    assert ctx.artifacts["sheet"] is None


def test_lyrics_can_be_picked_to_be_heard_from_the_vocals(db, tmp_path):
    _store_lrclib(db)
    stage, fetched = _source(db, captions=AGREEING_SRT)
    ctx = _ctx(tmp_path, {"source": "transcribe"})

    stage.run(ctx)

    assert ctx.artifacts["sheet"] is None and fetched == []


def test_no_lyrics_anywhere_means_transcribing(db, tmp_path):
    stage, _ = _source(db)
    ctx = _ctx(tmp_path)

    stage.run(ctx)

    assert ctx.artifacts["sheet"] is None


# --- Saving ---

LINE_OBJECTS = [
    {
        "text": "Kimi no kokoro",
        "words": [
            {"word": "Kimi", "start": 16.0, "end": 16.4},
            {"word": "no", "start": 16.4, "end": 16.6},
        ],
        "start": 16.0,
        "end": 16.6,
    },
    {"text": "never placed", "words": [], "start": None, "end": None},
    {
        "text": "Ikutsu kanashimi",
        "words": [{"word": "Ikutsu", "start": 12.04, "end": 12.5}],
        "start": 12.04,
        "end": 12.5,
    },
]


def test_timed_lines_are_stored_in_order_with_their_words():
    stored = json.loads(lyrics_json(LINE_OBJECTS, "lrclib", "lrclib+joint", "en", [[12.0, "x"]]))

    assert [line["text"] for line in stored["lines"]] == ["Ikutsu kanashimi", "Kimi no kokoro"]
    assert stored["lines"][0] == {
        "t": 12.04,
        "text": "Ikutsu kanashimi",
        "end": 12.5,
        "words": [[12.04, 12.5, "Ikutsu"]],
    }
    assert stored["source"] == {"origin": "lrclib", "method": "lrclib+joint", "language": "en"}
    assert stored["lrclib"] == [[12.0, "x"]]


def test_nothing_timed_stores_nothing():
    assert lyrics_json([LINE_OBJECTS[1]], "lrclib", "lrclib+joint", "en", []) is None


def test_saved_lyrics_play_in_video_time_and_show_by_default(db, tmp_path):
    _store_lrclib(db, offset=2.0)
    ctx = _ctx(tmp_path)
    ctx.artifacts.update(
        sheet=sheet_from_lines(["Kimi no kokoro"], "lrclib"),
        line_objects=LINE_OBJECTS,
        lyric_method="lrclib+joint",
        language="en",
    )

    SaveLyricsStage(db).run(ctx)

    row = db.get_lyrics(SONG)
    assert row["offset"] == 0.0 and row["mode"] == "on"
    # The LRCLIB lyrics survive, to be lined up again.
    assert lrclib_lines(row) == [list(line) for line in LRCLIB]
    assert ctx.artifacts["lyrics_saved"]


def _pitch(vocals, out):
    midi = [60.0] * 100 + [None] * 30 + [64.0] * 50
    confidence = [0.9] * 100 + [0.0] * 30 + [0.9] * 50
    with open(out, "w") as f:
        json.dump({"hop": 0.01, "midi": midi, "confidence": confidence}, f)


def test_the_chart_is_made_from_the_separated_vocals(db, tmp_path):
    workers = _Workers(stem={"pitch": _pitch})
    ctx = _ctx(tmp_path)
    ctx.artifacts["vocals_wav"] = ctx.tmp_dir / "vocals.wav"

    NoteChartStage(db, workers).run(ctx)

    assert workers.stem.calls[0][1]["vocals"] == str(ctx.tmp_dir / "vocals.wav")
    row = db.get_chart(SONG)
    assert row["status"] == "found"
    assert [n.pitch for n in chart.from_json(row["chart"])] == [60, 64]


def test_the_chart_is_shifted_by_an_offset_left_on_the_lyrics(db, tmp_path):
    _store_lrclib(db, offset=2.0)
    ctx = _ctx(tmp_path)
    ctx.artifacts["vocals_wav"] = ctx.tmp_dir / "vocals.wav"

    NoteChartStage(db, _Workers(stem={"pitch": _pitch})).run(ctx)

    notes = chart.from_json(db.get_chart(SONG)["chart"])
    assert notes[0].start == pytest.approx(-2.0)


def test_a_cancelled_worker_job_cancels_the_run():
    class Cancelling:
        def call(self, op, on_started=None, **params):
            raise WorkerCancelled()

    with pytest.raises(PipelineCancelled):
        model_call(CancelToken(), Phase.CHART, Cancelling(), "pitch")
