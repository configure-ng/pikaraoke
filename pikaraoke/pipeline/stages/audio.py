"""The audio stage: the song's lead vocals separated from its music, and kept.

The music without the vocals is the karaoke track the song plays with; the
vocals are what the lyrics are lined up against and the note chart is made
from. Both are kept as AAC in the song's files folder, so processing again
(new lyrics, say) skips the separation.
"""

import logging
import os
import shutil
import subprocess
from pathlib import Path

from pikaraoke.pipeline.config import PipelineConfig
from pikaraoke.pipeline.context import CancelToken, KillProcess, Phase, StageContext
from pikaraoke.pipeline.workers.calls import model_call
from pikaraoke.pipeline.workers.protocol import Worker

VOCALS_FILE = "vocals.m4a"
KARAOKE_FILE = "karaoke.m4a"
# A separated "vocals" stem this much quieter than the music is the
# separator's leftovers: the song is already a karaoke track. Measured: a
# music video's vocals sit 4 dB under its music, a karaoke track's 77 dB.
NO_VOCALS_DB = 20.0


def run_ffmpeg(args: list[str], cancel: CancelToken, phase: Phase) -> None:
    """Run ffmpeg as a step the run can cancel; raises if it fails."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args]
    process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    with cancel.activity(phase, KillProcess(process)):
        _, stderr = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode('utf-8', 'replace')[-500:]}")


def to_wav(source: Path, wav: Path, cancel: CancelToken, phase: Phase = Phase.EXTRACT) -> None:
    """Any audio or video as the 16-bit 44.1 kHz stereo WAV the models read."""
    run_ffmpeg(
        ["-i", str(source), "-vn", "-ac", "2", "-ar", "44100", "-sample_fmt", "s16", str(wav)],
        cancel,
        phase,
    )


def stems(files_dir: Path) -> tuple[Path, Path] | None:
    """A song's kept (vocals, karaoke track), if it has them."""
    vocals, karaoke = files_dir / VOCALS_FILE, files_dir / KARAOKE_FILE
    return (vocals, karaoke) if vocals.is_file() and karaoke.is_file() else None


class SeparateStage:
    """Separate the vocals out, or reuse those kept; sets ``has_vocals``."""

    name = "separate"

    def __init__(self, stem_worker: Worker, config: PipelineConfig) -> None:
        self._worker = stem_worker
        self._config = config

    def run(self, ctx: StageContext) -> None:
        kept = stems(ctx.files_dir)
        if kept is not None:
            logging.info("Using the vocals separated before")
            ctx.artifacts["vocals_wav"] = ctx.tmp_dir / "vocals.wav"
            to_wav(kept[0], ctx.artifacts["vocals_wav"], ctx.cancel)
            ctx.artifacts["has_vocals"] = True
            return

        song_wav = ctx.tmp_dir / "song.wav"
        to_wav(ctx.song_path, song_wav, ctx.cancel)
        result = model_call(
            ctx.cancel,
            Phase.SEPARATE,
            self._worker,
            "separate",
            wav=str(song_wav),
            out_dir=str(ctx.tmp_dir),
        )
        ctx.artifacts["has_vocals"] = result["vocals_db"] > -NO_VOCALS_DB
        if not ctx.artifacts["has_vocals"]:
            logging.info(f"No lead vocals ({result['vocals_db']} dB): already a karaoke track")
            return
        logging.info(f"Vocals separated ({result['vocals_db']} dB against the music)")
        ctx.artifacts["vocals_wav"] = Path(result["vocals"])
        self._keep(ctx, Path(result["vocals"]), Path(result["rest"]))

    def _keep(self, ctx: StageContext, vocals: Path, rest: Path) -> None:
        """Encode both stems, then move them into place together, so a
        cancel or a failure never leaves one without the other."""
        encoded = []
        for wav, name in ((vocals, VOCALS_FILE), (rest, KARAOKE_FILE)):
            out = ctx.tmp_dir / name
            run_ffmpeg(
                ["-i", str(wav), "-c:a", "aac", "-q:a", self._config.aac_quality, str(out)],
                ctx.cancel,
                Phase.SAVE,
            )
            encoded.append(out)
        os.makedirs(ctx.files_dir, exist_ok=True)
        for path in encoded:
            shutil.move(path, ctx.files_dir / path.name)
