"""Makes karaoke tracks out of ordinary songs, in the background, one at a time.

A song's lead vocals are separated from its music: the music alone becomes
the track it plays with, and the vocals are what its lyrics are timed against
word by word and its note chart is made from (pikaraoke/pipeline). A song
that turns out to have no lead vocals is already a karaoke track and is left
to the lyrics lookup and note charts made from its original recording.

Songs are processed once, after their lyrics lookup (whose lyrics are one of
the sources lined up), the song playing first, then those queued to sing.
The models run in worker processes shared with the note charts, which exit
when left idle so their memory is handed back.
"""

import logging
import os
import re
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from gevent import getcurrent, spawn, spawn_later

from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.genius import GeniusClient
from pikaraoke.lib.get_platform import get_song_files_directory
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.lyrics import NO_VOCALS_TITLE, in_thread, next_in_line
from pikaraoke.pipeline.config import PipelineConfig
from pikaraoke.pipeline.context import (
    CancelToken,
    Phase,
    PipelineCancelled,
    StageContext,
)
from pikaraoke.pipeline.stages.audio import SeparateStage, stems
from pikaraoke.pipeline.stages.lyric_align import LyricAlignStage, sung_language
from pikaraoke.pipeline.stages.lyric_source import LyricSourceStage
from pikaraoke.pipeline.stages.results import NoteChartStage, SaveLyricsStage
from pikaraoke.pipeline.workers.calls import Workers
from pikaraoke.pipeline.workers.calls import available as addon_available

# tqdm's progress bars, as the workers' logs carry them: "Separating  42%|####".
_PROGRESS = re.compile(r"(\d{1,3})%\|")
_LOG_LINES = 300
_RECENT = 20
# The dashboard is told of changes at most this often (logs come by the line).
_NOTIFY_EVERY_S = 0.5

READY = "ready"
INSTRUMENTAL = "instrumental"
FAILED = "failed"
CANCELLED = "cancelled"


class ProcessingLog:
    """The workers' and the pipeline's recent log lines, for the dashboard.

    A progress bar redraws itself on one line, so each update replaces the
    last line when that was the same bar.
    """

    def __init__(self, on_line: Callable[[], None] = lambda: None) -> None:
        self.lines: deque[str] = deque(maxlen=_LOG_LINES)
        self.percent: int | None = None
        self._on_line = on_line

    def add(self, line: str) -> None:
        progress = _PROGRESS.search(line)
        if progress and self.lines and _PROGRESS.search(self.lines[-1]):
            self.lines[-1] = line
        else:
            self.lines.append(line)
        if progress:
            self.percent = min(100, int(progress.group(1)))
        self._on_line()


class _LogHandler(logging.Handler):
    """Copies the pipeline's own log records to the dashboard's log: those
    made in the greenlet processing songs or the threads it runs work in,
    not the rest of the server's."""

    def __init__(
        self, log: ProcessingLog, greenlet: Callable[[], object], threads: set[int]
    ) -> None:
        super().__init__(logging.INFO)
        self._log = log
        self._greenlet = greenlet
        self._threads = threads

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread in self._threads or getcurrent() is self._greenlet():
            self._log.add(record.getMessage())


@dataclass
class _Active:
    song: str
    cancel: CancelToken
    lyrics_choice: dict | None = None
    chart_only: bool = False
    started: float = field(default_factory=time.time)


class ProcessingManager:
    def __init__(
        self,
        db: KaraokeDatabase,
        events: EventSystem,
        workers: Workers,
        genius: Callable[[], GeniusClient],
        get_now_playing: Callable[[], str | None],
        get_duration: Callable[[str], float | None],
        display_name: Callable[[str], str],
        notify: Callable[[], None],
        is_enabled: Callable[[str], bool] = lambda song: True,
        make_charts: Callable[[], bool] = lambda: True,
        available: Callable[[], bool] = addon_available,
        queue_position: Callable[[str], int | None] = lambda song: None,
        files_dir: Callable[[int], str] = get_song_files_directory,
        config: PipelineConfig | None = None,
        spawn: Callable = spawn,
    ) -> None:
        self._db = db
        self._events = events
        self._workers = workers
        # The workers' output is added to it by whoever started them.
        self.log = ProcessingLog(on_line=self._changed)
        self._get_now_playing = get_now_playing
        self._display_name = display_name
        self._notify = notify
        self._is_enabled = is_enabled
        self._make_charts = make_charts
        self._available = available
        self._queue_position = queue_position
        self._files_dir = files_dir
        self._spawn = spawn
        self._config = config or PipelineConfig()
        self._separate = SeparateStage(workers.stem, self._config)
        self._lyric_stages = [
            LyricSourceStage(
                db, genius, get_duration, language=lambda ctx: sung_language(workers, ctx)
            ),
            LyricAlignStage(workers, self._config, run=self._in_thread),
            SaveLyricsStage(db),
        ]
        self._chart = NoteChartStage(db, workers)
        self._is_available: bool | None = None
        self._pending: list[str] = []
        self._choices: dict[str, dict] = {}
        # Songs processed already that only need their chart made.
        self._chart_only: set[str] = set()
        # Failed songs and charts tried again this run, so each is tried once more.
        self._retried: set[str] = set()
        self._chart_retried: set[str] = set()
        self._active: _Active | None = None
        self._recent: deque[dict] = deque(maxlen=_RECENT)
        self._working = False
        self._greenlet = None
        self._threads: set[int] = set()
        self._notify_due = False
        events.on("song_path_changed", self._on_path_changed)
        logging.getLogger().addHandler(_LogHandler(self.log, lambda: self._greenlet, self._threads))

    def _on_path_changed(self, old_path: str, new_path: str) -> None:
        """Carry a renamed song's processing over to its new path; a run under
        way starts again, keeping the vocals if it had separated them."""
        active = self._active if self._is_active(old_path) else None
        choice = active.lyrics_choice if active else self._choices.pop(old_path, None)
        if choice is not None:
            self._choices[new_path] = choice
        if (active and active.chart_only) or old_path in self._chart_only:
            self._chart_only.discard(old_path)
            self._chart_only.add(new_path)
        if old_path in self._pending:
            self._pending[self._pending.index(old_path)] = new_path
            self._changed()
        elif active:
            if not active.chart_only:
                self._db.set_processing_status(new_path, None)
            self._enqueue(new_path)
            active.cancel.cancel()

    @property
    def available(self) -> bool:
        """Whether the AI add-on is installed; checked once."""
        if self._is_available is None:
            self._is_available = self._available()
        return self._is_available

    def owns(self, song_path: str) -> bool:
        """Whether this song is (or will be) made a karaoke track here, so its
        note chart comes from its own vocals rather than an original found
        elsewhere."""
        if not self._is_enabled(song_path) or not self.available:
            return False
        if song_path in self._pending or self._is_active(song_path):
            return True
        return self._db.get_processing_status(song_path) in (None, READY)

    def request(self, song_path: str) -> bool:
        """Process a song in the background unless it has been, or make the
        chart of one processed without (charts turned on since, or failed);
        whether it is this pipeline's (see owns). A song that failed is
        tried once more a run, as failed charts are."""
        status = self._db.get_processing_status(song_path)
        if status == FAILED and song_path not in self._retried and self.reprocess(song_path):
            self._retried.add(song_path)
            return True
        if not self.owns(song_path):
            return False
        if status is None:
            self._enqueue(song_path)
        elif status == READY and self._needs_chart(song_path):
            self._chart_only.add(song_path)
            self._enqueue(song_path)
        return True

    def _needs_chart(self, song_path: str) -> bool:
        if not self._make_charts() or song_path in self._chart_retried:
            return False
        row = self._db.get_chart(song_path)
        if row is None or row["status"] not in (None, "failed"):
            return False
        if row["status"] == "failed":
            self._chart_retried.add(song_path)
        return True

    def reprocess(self, song_path: str, lyrics_choice: dict | None = None) -> bool:
        """Process a song again: new lyrics, say, or after it failed. The
        separated vocals are reused."""
        if not self._is_enabled(song_path) or not self.available or self._is_active(song_path):
            return False
        if self._db.get_song_identity(song_path)[0] is None:
            return False
        self._db.set_processing_status(song_path, None)
        self._chart_only.discard(song_path)
        if lyrics_choice:
            self._choices[song_path] = lyrics_choice
        self._enqueue(song_path)
        return True

    def choose_lyrics(self, song_path: str, lyrics_choice: dict) -> None:
        """Pick where a song's lyrics come from, before it is requested."""
        # One already waiting waits again, for its lyrics to be looked up.
        if song_path in self._pending:
            self._pending.remove(song_path)
        self._chart_only.discard(song_path)
        self._choices[song_path] = lyrics_choice
        # One downloaded again may have been processed with other lyrics.
        self._db.set_processing_status(song_path, None)

    def cancel(self, song_path: str) -> bool:
        """Stop processing a song, or take it out of the queue."""
        if song_path in self._pending:
            self._pending.remove(song_path)
            self._choices.pop(song_path, None)
            self._chart_only.discard(song_path)
            self._db.set_processing_status(song_path, self._stopped_status(song_path))
            self._changed()
            return True
        if self._is_active(song_path):
            logging.info(f"Processing: cancelling {self._display_name(song_path)}")
            self._active.cancel.cancel()
            return True
        return False

    def _stopped_status(self, song_path: str) -> str:
        """The status of a song whose processing was cancelled: once its vocals
        are separated out it plays as a karaoke track, whatever was stopped after."""
        files = self._files_for(song_path)
        return READY if files and stems(files) else CANCELLED

    def karaoke_track(self, song_path: str) -> tuple[str, str] | None:
        """The (karaoke track, vocals) a song plays with, if it has them."""
        if self._db.get_processing_status(song_path) != READY:
            return None
        files = self._files_for(song_path)
        kept = stems(files) if files else None
        return (str(kept[1]), str(kept[0])) if kept else None

    def status(self, song_path: str) -> str | None:
        """'processing', 'queued', or the song's stored status."""
        if self._is_active(song_path):
            return "processing"
        if song_path in self._pending:
            return "queued"
        return self._db.get_processing_status(song_path)

    def progress(self) -> dict:
        """What the processing page shows."""
        active = None
        if self._active is not None:
            phase = self._active.cancel.phase
            active = {
                "song": self._active.song,
                "title": self._display_name(self._active.song),
                "phase": phase.value if phase else None,
                "percent": self.log.percent if phase in (Phase.SEPARATE, Phase.DEREVERB) else None,
                "seconds": round(time.time() - self._active.started),
            }
        return {
            "available": self.available,
            "active": active,
            "queued": [{"song": s, "title": self._display_name(s)} for s in self._pending],
            "recent": list(self._recent),
            "log": list(self.log.lines),
        }

    # --- The work ---

    def _in_thread(self, f: Callable):
        """Run CPU-bound pipeline work off the server's loop, its logs still
        going to the dashboard."""

        def tracked():
            ident = threading.get_ident()
            self._threads.add(ident)
            try:
                return f()
            finally:
                self._threads.discard(ident)

        return in_thread(tracked)

    def _is_active(self, song_path: str) -> bool:
        return self._active is not None and self._active.song == song_path

    def _files_for(self, song_path: str) -> Path | None:
        song_id, _ = self._db.get_song_identity(song_path)
        return Path(self._files_dir(song_id)) if song_id is not None else None

    def _enqueue(self, song_path: str) -> None:
        if song_path in self._pending or self._is_active(song_path):
            return
        self._pending.append(song_path)
        self._changed()
        if not self._working:
            self._working = True
            self._spawn(self._work)

    def _work(self) -> None:
        self._greenlet = getcurrent()
        try:
            while self._pending:
                song = next_in_line(self._pending, self._get_now_playing(), self._queue_position)
                self._process(song, self._choices.pop(song, None))
        finally:
            self._working = False
            self._greenlet = None

    def _process(self, song_path: str, lyrics_choice: dict | None) -> None:
        name = self._display_name(song_path)
        record = {"song": song_path, "title": name, "lyrics": None, "chart": None, "error": None}
        chart_only = song_path in self._chart_only
        self._chart_only.discard(song_path)
        self._active = _Active(
            song_path, CancelToken(on_phase=lambda _: self._changed()), lyrics_choice, chart_only
        )
        self.log.percent = None
        self._changed()
        logging.info(f"Processing: {name}")
        try:
            record.update(self._run(song_path, lyrics_choice, chart_only))
        except PipelineCancelled:
            logging.info(f"Processing: cancelled {name}")
            record["status"] = self._stopped_status(song_path)
        except Exception as e:  # one bad song must not stop the rest
            logging.exception(f"Processing: failed for {name}")
            record.update(status=FAILED, error=str(e))
        finally:
            self._active = None
        self._db.set_processing_status(song_path, record["status"])
        record["finished"] = time.time()
        self._recent.appendleft(record)
        logging.info(f"Processing: {name} {record['status']}")
        self._changed()
        if song_path == self._get_now_playing():
            self._notify()
        # Its note chart, if it turned out not to be ours to make.
        self._events.emit("song_processed", song_path)

    def _run(self, song_path: str, lyrics_choice: dict | None, chart_only: bool = False) -> dict:
        if (
            not chart_only
            and not lyrics_choice
            and NO_VOCALS_TITLE.search(os.path.basename(song_path))
        ):
            logging.info("Processing: the title says it is already a karaoke track")
            return {"status": INSTRUMENTAL}
        files = self._files_for(song_path)
        if files is None:
            raise RuntimeError("the song is not in the library")
        with tempfile.TemporaryDirectory(prefix="pikaraoke-pipeline-") as tmp:
            ctx = StageContext(
                song_path=Path(song_path),
                files_dir=files,
                tmp_dir=Path(tmp),
                config=self._config,
                cancel=self._active.cancel,
                lyrics_choice=lyrics_choice,
            )
            self._separate.run(ctx)
            if not ctx.artifacts["has_vocals"]:
                return {"status": INSTRUMENTAL}
            # Playable as a karaoke track from here, whatever comes next.
            self._db.set_processing_status(song_path, READY)
            if song_path == self._get_now_playing():
                self._notify()
            lyrics = None
            if not chart_only:
                lyrics = self._run_optional(ctx, self._lyric_stages, "Lyrics")
                if lyrics is None and ctx.artifacts.get("lyrics_saved"):
                    lyrics = ctx.artifacts["lyric_method"]
                if song_path == self._get_now_playing():
                    self._notify()
            chart = None
            if self._make_charts():
                chart = self._run_optional(ctx, [self._chart], "Chart") or ctx.artifacts.get(
                    "chart"
                )
                if chart == "failed":
                    self._db.set_chart(song_path, None, "failed")
        return {"status": READY, "lyrics": lyrics, "chart": chart}

    @staticmethod
    def _run_optional(ctx: StageContext, stages: list, label: str) -> str | None:
        """Run stages a karaoke track does without if they fail; 'failed' if
        they did, else None. A cancel still stops the song."""
        try:
            for stage in stages:
                ctx.cancel.check()
                stage.run(ctx)
        except PipelineCancelled:
            raise
        except Exception:  # the track plays without them
            logging.exception(f"{label}: failed")
            return "failed"
        return None

    def _changed(self) -> None:
        """Tell the processing page, at most every _NOTIFY_EVERY_S."""
        if self._notify_due:
            return
        self._notify_due = True

        def send() -> None:
            self._notify_due = False
            self._events.emit("processing_update")

        spawn_later(_NOTIFY_EVERY_S, send)
