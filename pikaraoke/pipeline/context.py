"""Per-song pipeline state, and cancelling whatever the pipeline is doing.

A stage opens an activity for each step it waits on (an ffmpeg run, a model
call) naming what stops it. Cancelling stops the open activity at once and
every later one before it starts, so the models stay loaded for the next song.
"""

import enum
import subprocess
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pikaraoke.pipeline.config import PipelineConfig


class Phase(enum.Enum):
    """What the pipeline is doing, as the dashboard shows it."""

    EXTRACT = "extract"
    SEPARATE = "separate"
    LYRICS = "lyrics"
    ALIGN = "align"
    TRANSCRIBE = "transcribe"
    DEREVERB = "dereverb"
    REALIGN = "realign"
    CHART = "chart"
    SAVE = "save"


class Cancellable(Protocol):
    def cancel(self) -> None: ...


class KillProcess:
    """Cancel an ffmpeg run by killing it."""

    def __init__(self, process: subprocess.Popen) -> None:
        self._process = process

    def cancel(self) -> None:
        try:
            self._process.kill()
        except ProcessLookupError:
            pass


class PipelineCancelled(Exception):
    """The song's processing was cancelled."""


@dataclass(eq=False)
class CancelToken:
    """Cancellation for one song's run, and the phase it has reached.

    ``cancelled`` is set before the open activity is told to stop, so the
    activity sees it however its work ends.
    """

    on_phase: Callable[[Phase], None] | None = None
    cancelled: bool = False
    phase: Phase | None = None
    _active: Cancellable | None = None

    @contextmanager
    def activity(self, phase: Phase, target: Cancellable | None = None):
        """Run a step that ``target`` can stop; raises PipelineCancelled if
        the run was cancelled before or during it."""
        self.check()
        self.phase = phase
        self._active = target
        if self.on_phase is not None:
            self.on_phase(phase)
        try:
            yield
        except Exception:
            if self.cancelled:
                raise PipelineCancelled() from None
            raise
        finally:
            self._active = None
        self.check()

    def check(self) -> None:
        if self.cancelled:
            raise PipelineCancelled()

    def cancel(self) -> None:
        self.cancelled = True
        if self._active is not None:
            self._active.cancel()


@dataclass
class StageContext:
    """What one song's run passes from stage to stage."""

    song_path: Path
    # Where the song's karaoke track, vocals and captions are kept.
    files_dir: Path
    # Scratch space, removed when the run ends.
    tmp_dir: Path
    config: PipelineConfig
    cancel: CancelToken
    # Lyrics someone picked: {"genius": id}, {"source": "captions"|"lrclib"|"transcribe"},
    # "lrclib" with the "lrclib_id" the lyrics lookup is to take, if one was picked.
    lyrics_choice: dict | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
