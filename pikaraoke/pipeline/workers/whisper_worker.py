"""The Whisper worker: lines lyrics up with a song's vocals, or writes them down.

    python -m pikaraoke.pipeline.workers.whisper_worker MODEL_DIR CONFIG_JSON

Runs stable-ts (Whisper with word timings) with the model loaded once. Jobs:

- ``align``: forced alignment of known lyrics, then refined word starts; one
  word per lyric token, the joint matcher's align candidates.
- ``transcribe``: what is sung, word by word, the matcher's other candidates.
- ``transcribe_lines``: what is sung, line by line, for songs with no lyrics.
- ``language``: the language sung, when the lyrics do not say.

Each job checks for a cancel before every encoder pass. See protocol.py.
"""

import gc
import json
import logging
import os
import threading
import warnings
from dataclasses import asdict

import numpy as np

from pikaraoke.pipeline.config import (
    AlignKwargs,
    RefineKwargs,
    TranscribeKwargs,
    WhisperConfig,
)
from pikaraoke.pipeline.workers.protocol import cancel_between_chunks, serve


def _kwargs(section) -> dict:
    """A config section as keyword arguments; None leaves stable-ts's default."""
    return {k: v for k, v in asdict(section).items() if v is not None}


def _words(result) -> list[dict]:
    """A stable-ts result as [{word, start, end, probability?}], in order."""
    words = []
    for segment in result.segments:
        for word in segment.words:
            entry = {"word": word.word.strip(), "start": word.start, "end": word.end}
            if getattr(word, "probability", None) is not None:
                entry["probability"] = round(word.probability, 4)
            words.append(entry)
    return words


def _lines(result) -> list[dict]:
    """Each transcribed segment as a lyric line with its word timings."""
    lines = []
    for segment in result.segments:
        if not segment.words:
            continue
        words = [{"word": w.word.strip(), "start": w.start, "end": w.end} for w in segment.words]
        lines.append(
            {
                "text": segment.text.strip(),
                "words": words,
                "start": words[0]["start"],
                "end": words[-1]["end"],
            }
        )
    return lines


class _State:
    def __init__(self, model_dir: str, config: WhisperConfig) -> None:
        import stable_whisper
        import torch

        self.config = config
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"Loading Whisper {config.model} on {device}")
        self.model = stable_whisper.load_model(config.model, device=device, download_root=model_dir)

    def run(self, cancel: threading.Event, fn):
        try:
            with cancel_between_chunks(self.model.encoder, cancel):
                return fn()
        finally:
            _end_job()

    def refine(self, audio: str, result, cancel: threading.Event):
        return self.run(
            cancel, lambda: self.model.refine(audio, result, **_kwargs(self.config.refine))
        )

    def transcribe(self, audio: str, language: str | None, cancel: threading.Event):
        result = self.run(
            cancel,
            lambda: self.model.transcribe(
                audio, language=language, **_kwargs(self.config.transcribe)
            ),
        )
        if self.config.regroup:
            result.regroup(self.config.regroup)
        return result


def _end_job() -> None:
    """Stop the audio decoders a cancelled job left running, and hand back
    the graphics memory the job used."""
    import torch

    try:
        from stable_whisper.audio import AudioLoader
    except ImportError:
        AudioLoader = None
    if AudioLoader is not None:
        # Looking at every object touches deprecated torch ones, which warn.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaders = [obj for obj in gc.get_objects() if isinstance(obj, AudioLoader)]
        for loader in loaders:
            for process in (
                getattr(loader, "_process", None),
                getattr(loader, "_extra_process", None),
            ):
                if process is not None and process.poll() is None:
                    process.kill()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect_language(state: _State, audio: str) -> str:
    """The language sung in the loudest 30 seconds of the vocals."""
    import whisper

    samples = whisper.load_audio(audio)
    window = whisper.audio.N_SAMPLES
    if len(samples) > window:
        second = whisper.audio.SAMPLE_RATE
        blocks = len(samples) // second
        energy = np.convolve(
            np.square(samples[: blocks * second]).reshape(blocks, second).sum(axis=1),
            np.ones(window // second),
            mode="valid",
        )
        start = int(np.argmax(energy)) * second
        samples = samples[start : start + window]
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(samples), state.model.dims.n_mels).to(
        state.model.device
    )
    _, probs = state.model.detect_language(mel)
    return max(probs, key=probs.get)


def _handle(state: _State, job: dict, cancel: threading.Event):
    op = job["op"]
    audio = job["audio"]
    if op == "language":
        return detect_language(state, audio)
    language = job["language"]
    if op == "align":
        aligned = state.run(
            cancel,
            lambda: state.model.align(
                audio, job["text"], language=language, **_kwargs(state.config.align)
            ),
        )
        return _words(state.refine(audio, aligned, cancel))
    if op == "transcribe":
        # Unrefined: lines the matcher takes from here are placed by it, and
        # their word timings are close enough for that.
        return _words(state.transcribe(audio, language, cancel))
    if op == "transcribe_lines":
        return _lines(state.refine(audio, state.transcribe(audio, language, cancel), cancel))
    raise ValueError(f"unknown job {op}")


def _load(args: list[str]) -> _State:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    raw = json.loads(args[1])
    config = WhisperConfig(
        model=raw["model"],
        align=AlignKwargs(**raw["align"]),
        transcribe=TranscribeKwargs(**raw["transcribe"]),
        refine=RefineKwargs(**raw["refine"]),
        regroup=raw["regroup"],
    )
    # stable-ts warns of every partly aligned pass; the joint matcher recovers
    # those lines and logs its own summary.
    logging.getLogger("stable_whisper").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module="stable_whisper")
    # Whisper loads its alignment heads with torch.jit, which torch says will go.
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
    state = _State(args[0], config)
    logging.info("Whisper worker ready")
    return state


def main() -> None:
    import torch

    serve(_load, _handle, fatal=(torch.cuda.OutOfMemoryError, MemoryError))


if __name__ == "__main__":
    main()
