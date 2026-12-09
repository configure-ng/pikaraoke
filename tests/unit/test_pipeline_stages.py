"""Tests for the karaoke pipeline's stages, with the model workers faked."""

import json
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pikaraoke.lib import chart
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.lyrics import build_lyrics
from pikaraoke.lib.youtube_dl import CaptionsUnavailable
from pikaraoke.pipeline.config import PipelineConfig
from pikaraoke.pipeline.context import (
    CancelToken,
    Phase,
    PipelineCancelled,
    StageContext,
)
from pikaraoke.pipeline.stages import audio, lyric_align
from pikaraoke.pipeline.stages.lyric_align import LyricAlignStage, regroup_words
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


def test_captions_that_could_not_be_fetched_are_asked_for_again(db, tmp_path):
    stage, _ = _source(db)

    def refused(*args):
        raise CaptionsUnavailable("HTTP 429")

    stage._fetch_captions = stage._fetch_auto_captions = refused
    ctx = _ctx(tmp_path, {"source": "captions"})
    stage.run(ctx)

    assert ctx.artifacts["sheet"] is None
    assert not (ctx.files_dir / NO_CAPTIONS_FILE).exists()


def test_captions_with_no_words_give_way_to_lrclib(db, tmp_path):
    _store_lrclib(db)
    stage, _ = _source(db, captions="1\n00:00:01,000 --> 00:00:02,000\n123\n")
    ctx = _ctx(tmp_path)

    stage.run(ctx)

    assert ctx.artifacts["sheet"].origin == "lrclib"


# --- The timing stage ---


def _words(*timed):
    return [{"word": w, "start": s, "end": e} for w, s, e in timed]


def _silent_wav(path, seconds=1.0):
    with wave.Wave_write(str(path)) as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        wav.writeframes(b"\0\0" * int(8000 * seconds))
    return path


def _align(tmp_path, workers, sheet, **config):
    ctx = _ctx(tmp_path)
    ctx.artifacts.update(sheet=sheet, vocals_wav=_silent_wav(tmp_path / "vocals.wav"))
    LyricAlignStage(workers, PipelineConfig(**config), run=lambda f: f()).run(ctx)
    return ctx


HELLO = _words(("hello", 1.0, 1.5), ("world", 1.5, 2.0))


def test_lyrics_are_timed_from_the_vocals(tmp_path):
    workers = _Workers(whisper={"language": "en", "align": HELLO, "transcribe": HELLO})

    ctx = _align(tmp_path, workers, sheet_from_lines(["Hello world"], "lrclib"))

    (line,) = ctx.artifacts["line_objects"]
    assert (line["text"], line["start"], line["end"]) == ("Hello world", 1.0, 2.0)
    assert ctx.artifacts["lyric_method"] == "lrclib+joint"


def test_with_no_lyrics_what_is_sung_is_written_down(tmp_path):
    lines = [{"text": "hello world", "start": 1.0, "end": 2.0, "words": HELLO}]
    workers = _Workers(whisper={"language": "en", "transcribe_lines": lines})

    ctx = _align(tmp_path, workers, None)

    assert ctx.artifacts["line_objects"] == lines
    assert ctx.artifacts["lyric_method"] == "transcribe"


def test_japanese_lyrics_are_timed_without_asking_the_language(tmp_path):
    sung = _words(("夜に", 1.0, 1.5), ("駆ける", 1.5, 2.0))
    workers = _Workers(whisper={"align": sung, "transcribe": sung})

    ctx = _align(tmp_path, workers, sheet_from_lines(["夜に駆ける"], "lrclib"))

    assert [op for op, _ in workers.whisper.calls] == ["align", "transcribe"]
    assert ctx.artifacts["line_objects"][0]["start"] == 1.0


def test_vocals_washed_in_reverb_are_dereverbed_and_heard_again(tmp_path):
    dry = _silent_wav(tmp_path / "dry.wav")
    workers = _Workers(
        stem={"separate": {"vocals": str(dry)}},
        whisper={
            "language": "en",
            "align": HELLO,
            "transcribe": lambda audio, language: HELLO if audio == str(dry) else [],
        },
    )

    _align(tmp_path, workers, sheet_from_lines(["Hello world"], "lrclib"))

    assert [p["audio"] for op, p in workers.whisper.calls if op == "align"][-1] == str(dry)


def test_dereverbing_that_fails_keeps_the_first_pass(tmp_path):
    def broken(**params):
        raise RuntimeError("out of memory")

    workers = _Workers(
        stem={"separate": broken}, whisper={"language": "en", "align": HELLO, "transcribe": []}
    )

    ctx = _align(tmp_path, workers, sheet_from_lines(["Hello world"], "lrclib"))

    assert ctx.artifacts["line_objects"][0]["text"] == "Hello world"


@pytest.mark.parametrize("step", ["analyze_pass1", "apply_srt_prior"])
def test_a_refinement_that_fails_keeps_the_lyrics_timed(tmp_path, monkeypatch, step):
    def broken(*args, **kwargs):
        raise ValueError("bug")

    monkeypatch.setattr(lyric_align, step, broken)
    sheet = sheet_from_lines(["Hello world"], "lrclib")
    sheet.cues = {0: (1.0, 2.0)}
    workers = _Workers(whisper={"language": "en", "align": HELLO, "transcribe": HELLO})

    ctx = _align(tmp_path, workers, sheet)

    assert ctx.artifacts["line_objects"][0]["start"] == 1.0


def test_a_doubtful_stretch_is_realigned_in_the_songs_time(tmp_path, monkeypatch):
    monkeypatch.setattr(lyric_align, "run_ffmpeg", lambda *args: None)
    replayed = []
    monkeypatch.setattr(
        lyric_align, "replay_span", lambda span, words, *args, **kw: replayed.extend(words)
    )
    workers = _Workers(whisper={"align": HELLO})
    stage = LyricAlignStage(workers, PipelineConfig(), run=lambda f: f())
    sheet = sheet_from_lines(["Hello world"], "lrclib")
    span = {"lid_lo": 0, "lid_hi": 0, "t0": 30.0, "t1": 35.0}

    stage._realign_span(_ctx(tmp_path), sheet, tmp_path / "v.wav", "en", span, 0, [])

    assert [w["start"] for w in replayed] == [31.0, 31.5]


# --- Separating ---


@pytest.fixture
def ffmpeg(monkeypatch):
    """ffmpeg faked: each run writes its output file."""
    ran = []

    def run(args, cancel, phase):
        cancel.check()
        ran.append(phase)
        Path(args[-1]).write_text("audio")

    monkeypatch.setattr(audio, "run_ffmpeg", run)
    return ran


def _stems(vocals_db):
    return {"separate": {"vocals": "/tmp/v.wav", "rest": "/tmp/r.wav", "vocals_db": vocals_db}}


def test_separated_stems_are_kept_and_used_next_time(tmp_path, ffmpeg):
    workers = _Workers(stem=_stems(-4.0))
    stage = audio.SeparateStage(workers.stem, PipelineConfig())

    for _ in range(2):
        ctx = _ctx(tmp_path)
        stage.run(ctx)
        assert ctx.artifacts["has_vocals"] and ctx.artifacts["vocals_wav"]

    assert audio.stems(ctx.files_dir)
    assert len(workers.stem.calls) == 1


def test_a_track_with_no_vocals_keeps_no_stems(tmp_path, ffmpeg):
    ctx = _ctx(tmp_path)
    audio.SeparateStage(_Workers(stem=_stems(-77.0)).stem, PipelineConfig()).run(ctx)

    assert ctx.artifacts["has_vocals"] is False
    assert audio.stems(ctx.files_dir) is None


def test_ffmpeg_failing_says_why(monkeypatch):
    process = MagicMock(returncode=1)
    process.communicate.return_value = (None, b"no such file")
    monkeypatch.setattr(audio.subprocess, "Popen", lambda *a, **k: process)

    with pytest.raises(RuntimeError, match="no such file"):
        audio.run_ffmpeg(["-i", "x"], CancelToken(), Phase.EXTRACT)


def test_cancelling_kills_ffmpeg(monkeypatch):
    cancel = CancelToken()
    process = MagicMock(returncode=-9)

    def communicate():
        cancel.cancel()
        return None, b""

    process.communicate.side_effect = communicate
    monkeypatch.setattr(audio.subprocess, "Popen", lambda *a, **k: process)

    with pytest.raises(PipelineCancelled):
        audio.run_ffmpeg(["-i", "x"], cancel, Phase.EXTRACT)
    process.kill.assert_called_once()
