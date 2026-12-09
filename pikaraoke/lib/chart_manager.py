"""Makes each song's note chart once, in the background, with the AI add-on.

A song with its own lead vocals gets its chart from the karaoke pipeline
(processing_manager.py), made from those vocals. A karaoke track has none,
so its chart is made from its original recording: the one its lyrics were
lined up against, or failing that one found on YouTube by name and checked
against the video. The heavy work (separating that recording's vocals,
tracking their pitch) runs on the stem worker the pipeline shares.
"""

import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from gevent import sleep, spawn

from pikaraoke.lib import chart
from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.lyrics import Aligned, locate_original, next_in_line
from pikaraoke.lib.score_keeper import Melody
from pikaraoke.lib.youtube_dl import download_audio
from pikaraoke.pipeline.context import CancelToken
from pikaraoke.pipeline.stages.audio import to_wav
from pikaraoke.pipeline.workers.calls import charts_available
from pikaraoke.pipeline.workers.protocol import Worker, WorkerDied, WorkerError

# YouTube now and then refuses a download (HTTP 403) that works moments later.
_DOWNLOAD_ATTEMPTS = 3
_DOWNLOAD_RETRY_WAIT_S = 5


def pitch_maker(stem_worker: Worker) -> Callable[[str, str], bool]:
    """Make a recording's pitch curve with the stem worker: its vocals
    separated out, then pitch-tracked; whether it worked."""

    def make(audio_path: str, out_path: str) -> bool:
        try:
            with tempfile.TemporaryDirectory(prefix="pikaraoke-chart-") as tmp:
                wav = Path(tmp) / "original.wav"
                # The separator reads WAV reliably; YouTube audio comes as Opus or AAC.
                to_wav(Path(audio_path), wav, CancelToken())
                stems = stem_worker.call("separate", wav=str(wav), out_dir=tmp)
                stem_worker.call("pitch", vocals=stems["vocals"], out=out_path)
        except (WorkerDied, WorkerError, RuntimeError) as e:
            logging.warning(f"Chart: making failed: {e}")
            return False
        return True

    return make


def _download_original(
    url: str, dest_dir: str, wait: Callable[[float], None] = sleep
) -> str | None:
    """The original's audio, asking again if YouTube refuses at first."""
    for attempt in range(1, _DOWNLOAD_ATTEMPTS + 1):
        path = download_audio(url, dest_dir, audio_format="bestaudio/best", timeout=300)
        if path is not None:
            return path
        if attempt < _DOWNLOAD_ATTEMPTS:
            logging.info(
                f"Chart: download failed, trying again ({attempt + 1}/{_DOWNLOAD_ATTEMPTS})"
            )
            wait(_DOWNLOAD_RETRY_WAIT_S)
    return None


def notes_from_file(path: str) -> list[chart.Note]:
    """The notes in a pitch curve the stem worker wrote."""
    with open(path) as f:
        data = json.load(f)
    midi = np.array([np.nan if m is None else m for m in data["midi"]], dtype=float)
    confidence = np.array(data["confidence"], dtype=float)
    times = np.arange(len(midi)) * data["hop"]
    return chart.notes_from_pitch(times, midi, confidence)


class ChartManager:
    """Makes note charts for songs, one at a time, and serves them."""

    def __init__(
        self,
        db: KaraokeDatabase,
        events: EventSystem,
        make_pitch: Callable[[str, str], bool],
        get_now_playing: Callable[[], str | None],
        get_query: Callable[[str, dict], str],
        get_duration: Callable[[str], float | None],
        notify: Callable[[], None],
        is_enabled: Callable[[str], bool] = lambda song: True,
        available: Callable[[], bool] = charts_available,
        locate: Callable[..., Aligned | None] = locate_original,
        download: Callable[[str, str], str | None] = _download_original,
        spawn: Callable = spawn,
        queue_position: Callable[[str], int | None] = lambda song: None,
        defer: Callable[[str], bool] = lambda song: False,
    ) -> None:
        self._db = db
        # Songs the karaoke pipeline makes the chart for.
        self._defer = defer
        self._queue_position = queue_position
        # Failed songs retried by retry_failed this run, so each is tried once more.
        self._retried: set[str] = set()
        self._get_now_playing = get_now_playing
        self._get_query = get_query
        self._get_duration = get_duration
        self._notify = notify
        self._is_enabled = is_enabled
        self._available = available
        self._locate = locate
        self._download = download
        self._make_pitch = make_pitch
        self._spawn = spawn
        self._pending: list[str] = []
        self._making: str | None = None
        self._working = False
        self._is_available: bool | None = None
        # After the lyrics lookup, which may have found the original already,
        # or once the karaoke pipeline has found a song is not its to chart.
        events.on("lyrics_looked_up", self.request)
        events.on("song_processed", self.request)
        events.on("playback_started", self._on_playback_started)
        events.on("song_path_changed", self._on_path_changed)

    def _on_path_changed(self, old_path: str, new_path: str) -> None:
        """Carry a renamed song's chart over to its new path."""
        if old_path in self._pending:
            self._pending[self._pending.index(old_path)] = new_path
        elif old_path == self._making:
            self.request(new_path)

    def _on_playback_started(self) -> None:
        song = self._get_now_playing()
        lyrics = self._db.get_lyrics(song) if song else None
        # A song not yet looked up gets its chart when the lookup ends.
        if lyrics is not None and lyrics["status"] is not None:
            self.request(song)

    @property
    def available(self) -> bool:
        """Whether the add-on's chart libraries are installed; checked once."""
        if self._is_available is None:
            self._is_available = self._available()
        return self._is_available

    def request(self, song_path: str) -> None:
        """Make a song's chart in the background, unless that has been tried."""
        if not self._is_enabled(song_path) or not self.available or self._defer(song_path):
            return
        if song_path in self._pending or song_path == self._making:
            return
        row = self._db.get_chart(song_path)
        if row is None or row["status"] is not None:
            return
        self._pending.append(song_path)
        if not self._working:
            self._working = True
            self._spawn(self._work)

    def _work(self) -> None:
        try:
            while self._pending:
                # The song playing, then those queued to sing: someone may be waiting.
                song = self._making = next_in_line(
                    self._pending, self._get_now_playing(), self._queue_position
                )
                self._changed(song)
                try:
                    self._make(song)
                except Exception:  # one bad song must not stop the rest
                    logging.exception(f"Chart: making failed for {song}")
                    self._db.set_chart(song, None, "failed")
                finally:
                    self._making = None
                self._changed(song)
        finally:
            self._working = False

    def _make(self, song_path: str) -> None:
        row = self._db.get_chart(song_path)
        if row is None:
            return
        url = row["original_url"]
        if not url:
            found = self._locate(
                song_path, self._get_query(song_path, row), self._get_duration(song_path)
            )
            if found is None:
                logging.info(f"Chart: no original recording found for {song_path}")
                self._db.set_chart(song_path, None, "missing")
                return
            url = found.url
            self._db.set_original(song_path, found.url, found.offset)

        with tempfile.TemporaryDirectory(prefix="pikaraoke-chart-") as tmp:
            audio = self._download(url, tmp)
            if audio is None:
                self._db.set_chart(song_path, None, "failed")
                return
            out = os.path.join(tmp, "pitch.json")
            if not self._make_pitch(audio, out):
                self._db.set_chart(song_path, None, "failed")
                return
            notes = notes_from_file(out)
        if not notes:
            self._db.set_chart(song_path, None, "missing")
            return
        self._db.set_chart(song_path, chart.to_json(notes, "generated", original=url), "found")
        logging.info(f"Chart: {len(notes)} notes for {os.path.basename(song_path)}")

    def _changed(self, song_path: str) -> None:
        if song_path == self._get_now_playing():
            self._notify()

    def status(self, song_path: str | None) -> str | None:
        """'making', 'found', 'missing', 'failed', or None if never tried."""
        if not song_path:
            return None
        if song_path == self._making or song_path in self._pending:
            return "making"
        row = self._db.get_chart(song_path)
        return row["status"] if row else None

    def progress(self) -> dict:
        """What the settings page shows of the work in hand."""
        return {"making": self._making, "queued": len(self._pending)}

    def melody(self, song_path: str | None) -> Melody | None:
        """A song's chart for scoring, or None if it has none."""
        row = self._db.get_chart(song_path) if song_path else None
        if not row or not row["chart"]:
            return None
        return Melody(chart.from_json(row["chart"]), row["offset"])

    def notes(self, song_path: str | None) -> list[list] | None:
        """A song's chart for the TV, as [start, length, pitch] rows in the
        recording's time (the TV adds the song's offset, as for lyrics)."""
        row = self._db.get_chart(song_path) if song_path else None
        if not row or not row["chart"]:
            return None
        return json.loads(row["chart"])["notes"]

    def retry(self, song_path: str) -> None:
        row = self._db.get_chart(song_path)
        if row is not None and row["status"] in ("missing", "failed"):
            self._db.forget_chart(song_path)
            self.request(song_path)

    def retry_failed(self, song_path: str) -> None:
        """Try a failed chart once more, at most once a run: a download YouTube
        refused, or a machine busy at the time, may well work now."""
        if song_path in self._retried:
            return
        row = self._db.get_chart(song_path)
        if row is not None and row["status"] == "failed":
            self._retried.add(song_path)
            self.retry(song_path)
