"""Tests for ProcessingManager: making karaoke tracks a song at a time, in the background."""

import logging

import gevent
import pytest

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.processing_manager import ProcessingLog, ProcessingManager
from pikaraoke.pipeline.context import PipelineCancelled
from pikaraoke.pipeline.stages.audio import KARAOKE_FILE, VOCALS_FILE

SONG = "/songs/Fukai Mori - Do As Infinity---abcdefghijk.mp4"
OTHER = "/songs/Yoru ni Kakeru - YOASOBI---bcdefghijkl.mp4"
KARAOKE = "/songs/Fukai Mori (Karaoke)---cdefghijklm.mp4"


class _Stage:
    """A stage that records the songs it ran for and does what it is told."""

    def __init__(self, runs, name, effect=None):
        self.runs = runs
        self.name = name
        self.effect = effect

    def run(self, ctx):
        self.runs.append((self.name, str(ctx.song_path), ctx.lyrics_choice))
        if self.effect:
            self.effect(ctx)


class _Room:
    def __init__(self, tmp_path, has_vocals=True, fail=None, available=True, charts=True):
        self.db = KaraokeDatabase(str(tmp_path / "pikaraoke.db"))
        self.db.insert_songs(
            [{"file_path": p, "youtube_id": None, "format": "mp4"} for p in (SONG, OTHER, KARAOKE)]
        )
        self.events = EventSystem()
        self.processed = []
        self.events.on("song_processed", self.processed.append)
        self.playing = None
        self.enabled = True
        self.charts = charts
        self.spawned = []
        self.files = tmp_path / "files"
        self.manager = ProcessingManager(
            db=self.db,
            events=self.events,
            workers=_Workers(),
            genius=lambda: None,
            get_now_playing=lambda: self.playing,
            get_duration=lambda path: 200,
            display_name=lambda path: path.rsplit("/", 1)[-1],
            notify=lambda: None,
            is_enabled=lambda song: self.enabled,
            make_charts=lambda: self.charts,
            available=lambda: available,
            files_dir=lambda song_id: str(self.files / str(song_id)),
            spawn=lambda f, *args: self.spawned.append((f, args)),
        )
        self.runs = []

        def separate(ctx):
            if fail == "separate":
                raise RuntimeError("out of memory")
            if fail == "cancel":
                raise PipelineCancelled()
            ctx.artifacts["has_vocals"] = has_vocals
            if has_vocals:
                ctx.files_dir.mkdir(parents=True, exist_ok=True)
                (ctx.files_dir / VOCALS_FILE).write_text("vocals")
                (ctx.files_dir / KARAOKE_FILE).write_text("music")

        def lyrics(ctx):
            if fail == "lyrics":
                raise ValueError("no words")
            if fail == "cancel_lyrics":
                raise PipelineCancelled()

        self.manager._separate = _Stage(self.runs, "separate", separate)
        self.manager._lyric_stages = [_Stage(self.runs, "lyrics", lyrics)]

        def chart(ctx):
            if fail == "chart":
                raise RuntimeError("no pitch")
            self.db.set_chart(str(ctx.song_path), None, "missing")

        self.manager._chart = _Stage(self.runs, "chart", chart)

    def work(self):
        """Run the background work spawned so far."""
        while self.spawned:
            f, args = self.spawned.pop(0)
            f(*args)


class _Workers:
    stem = whisper = None

    def stop(self):
        pass


@pytest.fixture
def room(tmp_path):
    return _Room(tmp_path)


def test_a_song_with_vocals_becomes_a_karaoke_track(room):
    assert room.manager.request(SONG)
    assert room.manager.status(SONG) == "queued"
    room.work()

    assert [r[0] for r in room.runs] == ["separate", "lyrics", "chart"]
    assert room.manager.status(SONG) == "ready"
    track, vocals = room.manager.karaoke_track(SONG)
    assert track.endswith(KARAOKE_FILE) and vocals.endswith(VOCALS_FILE)
    assert room.processed == [SONG]
    assert room.manager.progress()["recent"][0]["status"] == "ready"


def test_a_song_is_processed_once(room):
    room.manager.request(SONG)
    room.work()
    assert room.manager.request(SONG)  # still ours: its chart is made here
    room.work()

    assert len([r for r in room.runs if r[0] == "separate"]) == 1


def test_a_song_without_vocals_is_handed_back(tmp_path):
    room = _Room(tmp_path, has_vocals=False)

    room.manager.request(SONG)
    room.work()

    assert room.manager.status(SONG) == "instrumental"
    assert [r[0] for r in room.runs] == ["separate"]
    assert room.manager.karaoke_track(SONG) is None
    # The note charts take it from here, from its original recording.
    assert not room.manager.owns(SONG) and room.processed == [SONG]


def test_a_karaoke_title_is_not_separated(room):
    room.manager.request(KARAOKE)
    room.work()

    assert room.runs == [] and room.manager.status(KARAOKE) == "instrumental"


def test_failed_lyrics_still_leave_a_track_and_a_chart(tmp_path):
    room = _Room(tmp_path, fail="lyrics")

    room.manager.request(SONG)
    room.work()

    assert room.manager.status(SONG) == "ready"
    assert room.runs[-1][0] == "chart"
    assert room.manager.progress()["recent"][0]["lyrics"] == "failed"


def test_a_failed_separation_fails_the_song(tmp_path):
    room = _Room(tmp_path, fail="separate")

    room.manager.request(SONG)
    room.work()

    recent = room.manager.progress()["recent"][0]
    assert recent["status"] == "failed" and recent["error"] == "out of memory"
    assert not room.manager.owns(SONG)


def test_a_cancelled_run_is_recorded(tmp_path):
    room = _Room(tmp_path, fail="cancel")

    room.manager.request(SONG)
    room.work()

    assert room.manager.status(SONG) == "cancelled"


def test_a_run_cancelled_after_separating_still_plays_as_a_karaoke_track(tmp_path):
    room = _Room(tmp_path, fail="cancel_lyrics")

    room.manager.request(SONG)
    room.work()

    assert room.manager.status(SONG) == "ready" and room.manager.karaoke_track(SONG)
    assert [r[0] for r in room.runs] == ["separate", "lyrics"]


def test_a_waiting_song_can_be_taken_out(room):
    room.manager.request(SONG)

    assert room.manager.cancel(SONG)
    room.work()

    assert room.runs == [] and room.manager.status(SONG) == "cancelled"


def test_the_playing_song_goes_first(room):
    room.manager.request(SONG)
    room.manager.request(OTHER)
    room.playing = OTHER
    room.work()

    assert [r[1] for r in room.runs if r[0] == "separate"] == [OTHER, SONG]


def test_a_song_is_processed_again_with_the_lyrics_picked(room):
    room.manager.request(SONG)
    room.work()

    assert room.manager.reprocess(SONG, {"genius": 42})
    room.work()

    assert room.runs[-2] == ("lyrics", SONG, {"genius": 42})


def test_nothing_is_processed_without_the_add_on_or_when_turned_off(tmp_path):
    room = _Room(tmp_path, available=False)
    assert not room.manager.request(SONG)

    room = _Room(tmp_path)
    room.enabled = False
    assert not room.manager.request(SONG) and not room.manager.reprocess(SONG)
    assert room.spawned == []


def test_a_song_not_in_the_library_is_not_reprocessed(room):
    assert not room.manager.reprocess("/songs/gone.mp4")


def test_a_progress_bar_redraws_one_log_line():
    log = ProcessingLog()

    log.add("Loading model")
    log.add("Separating  10%|#         | 1/10")
    log.add("Separating  60%|######    | 6/10")
    log.add("Done")

    assert list(log.lines) == ["Loading model", "Separating  60%|######    | 6/10", "Done"]
    assert log.percent == 60


def test_logs_from_the_pipeline_reach_the_dashboard_and_others_do_not(room):
    def stage(ctx):
        logging.getLogger().warning("in the pipeline")
        room.manager._in_thread(lambda: logging.getLogger().warning("in its thread"))

    room.manager._lyric_stages = [_Stage(room.runs, "lyrics", stage)]
    room.spawned.clear()
    room.manager._spawn = lambda f, *args: gevent.spawn(f, *args)
    room.manager.request(SONG)
    gevent.sleep(0.1)
    logging.getLogger().warning("elsewhere in the server")

    assert "in the pipeline" in room.manager.log.lines
    assert "in its thread" in room.manager.log.lines
    assert "elsewhere in the server" not in room.manager.log.lines


def test_no_chart_is_made_with_charts_turned_off(tmp_path):
    room = _Room(tmp_path, charts=False)

    room.manager.request(SONG)
    room.work()

    assert [r[0] for r in room.runs] == ["separate", "lyrics"]


def test_a_processed_song_gets_its_chart_once_charts_are_turned_on(tmp_path):
    room = _Room(tmp_path, charts=False)
    room.manager.request(SONG)
    room.work()

    room.charts = True
    room.manager.request(SONG)
    room.work()

    assert [r[0] for r in room.runs] == ["separate", "lyrics", "separate", "chart"]
    assert room.manager.status(SONG) == "ready"


def test_a_failed_chart_is_recorded_and_tried_once_more_a_run(tmp_path):
    room = _Room(tmp_path, fail="chart")
    room.manager.request(SONG)
    room.work()
    assert room.db.get_chart(SONG)["status"] == "failed"

    for _ in range(2):
        room.manager.request(SONG)
        room.work()

    assert [r[0] for r in room.runs].count("chart") == 2


def test_a_failed_song_is_tried_once_more_a_run(tmp_path):
    room = _Room(tmp_path, fail="separate")
    room.manager.request(SONG)
    room.work()

    assert room.manager.request(SONG)
    room.work()
    assert not room.manager.request(SONG)  # failed again: the charts take it
    room.work()

    assert [r[0] for r in room.runs].count("separate") == 2


def test_a_processed_song_cancelled_while_waiting_again_keeps_its_karaoke_track(room):
    room.manager.request(SONG)
    room.work()
    room.manager.reprocess(SONG)

    room.manager.cancel(SONG)

    assert room.manager.status(SONG) == "ready"
    assert room.manager.karaoke_track(SONG)


def test_picking_lyrics_takes_a_waiting_song_back_to_its_lookup(room):
    room.manager.request(SONG)
    room.manager.choose_lyrics(SONG, {"source": "captions"})

    assert room.manager.status(SONG) is None

    room.manager.request(SONG)
    room.work()
    assert room.runs[0] == ("separate", SONG, {"source": "captions"})


def test_picking_lyrics_for_a_song_waiting_for_its_chart_does_it_all_again(tmp_path):
    room = _Room(tmp_path, charts=False)
    room.manager.request(SONG)
    room.work()
    room.charts = True
    room.manager.request(SONG)  # waiting for its chart alone

    room.manager.choose_lyrics(SONG, {"source": "captions"})
    room.manager.request(SONG)
    room.runs.clear()
    room.work()

    assert [r[0] for r in room.runs] == ["separate", "lyrics", "chart"]


RENAMED = "/songs/New Name---abcdefghijk.mp4"


def _rename(room):
    room.db.update_path(SONG, RENAMED)
    room.events.emit("song_path_changed", SONG, RENAMED)


def test_a_song_renamed_while_waiting_is_still_processed(room):
    room.manager.reprocess(SONG, {"source": "captions"})
    _rename(room)
    room.work()

    assert room.runs[0] == ("separate", RENAMED, {"source": "captions"})
    assert room.manager.status(RENAMED) == "ready"


def test_a_song_renamed_while_being_processed_starts_again(room):
    separate = room.manager._separate.effect

    def rename_then_separate(ctx):
        separate(ctx)
        if str(ctx.song_path) == SONG:
            _rename(room)
            ctx.cancel.check()

    room.manager._separate.effect = rename_then_separate
    room.manager.reprocess(SONG, {"source": "captions"})
    room.work()

    assert [(r[0], r[1]) for r in room.runs] == [
        ("separate", SONG),
        ("separate", RENAMED),
        ("lyrics", RENAMED),
        ("chart", RENAMED),
    ]
    assert room.runs[-1][2] == {"source": "captions"}
    assert room.manager.status(RENAMED) == "ready"
