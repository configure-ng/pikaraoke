"""Tests for the model workers' own code, with the models (the AI add-on) faked."""

import json
import math
import sys
import threading
import wave
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from pikaraoke.pipeline.config import DEREVERB_MODEL, SEPARATION_MODEL, WhisperConfig
from pikaraoke.pipeline.workers import calls, stem_worker, whisper_worker
from pikaraoke.pipeline.workers.protocol import Cancelled


def _wav(path, samples, rate=16000):
    with wave.Wave_write(str(path)) as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "NONE"))
        wav.writeframes((np.asarray(samples) * 32767).astype("<i2").tobytes())
    return str(path)


def _sine(hz, seconds=2.0, level=0.5, rate=16000):
    return level * np.sin(2 * np.pi * hz * np.arange(int(rate * seconds)) / rate)


# --- The stem worker ---


@pytest.mark.parametrize(
    "outputs, vocals",
    [
        (["song_(vocals)_x.wav", "song_(other)_x.wav"], 0),
        (["song_(Instrumental).wav", "song_(Vocals).wav"], 1),
        # De-reverbed vocals carry "(Vocals)" in both names.
        (["song_(Vocals)_(Reverb).wav", "song_(Vocals)_(Noreverb).wav"], 1),
    ],
)
def test_stems_are_told_apart_by_name(outputs, vocals):
    stems = stem_worker._identify_stems(outputs)

    assert stems == {"vocals": outputs[vocals], "rest": outputs[1 - vocals]}


def test_stems_that_cannot_be_told_apart_are_refused():
    with pytest.raises(RuntimeError, match="tell the stems apart"):
        stem_worker._identify_stems(["a.wav", "b.wav"])


@pytest.fixture
def audio(monkeypatch):
    """Recordings by path, in place of decoding files."""
    recordings = {}
    monkeypatch.setattr(stem_worker, "load_mono", lambda path: recordings[path])
    monkeypatch.setattr(stem_worker, "_free", lambda device: None)
    return recordings


class _Separator:
    """A separator state whose model runs its pre-hooks, as PyTorch's would."""

    def __init__(self):
        self.device = None
        self.used = []
        self.hooks = []
        handle = SimpleNamespace(remove=self.hooks.clear)
        run = SimpleNamespace(
            register_forward_pre_hook=lambda hook: (self.hooks.append(hook), handle)[1]
        )
        self.separator = MagicMock()
        self.separator.model_instance.model_run = run
        self.separator.separate.side_effect = self._separate

    def use_model(self, name):
        self.used.append(name)

    def _separate(self, wav):
        try:
            for hook in self.hooks:
                hook(None, None)
        except Cancelled:
            return []  # the real one swallows errors
        return ["song_(vocals).wav", "song_(other).wav"]


def test_separating_measures_how_quiet_the_vocals_are(audio):
    audio["/out/song_(vocals).wav"] = _sine(440, level=0.05)
    audio["/out/song_(other).wav"] = _sine(220, level=0.5)

    result = stem_worker.separate(_Separator(), "in.wav", "/out", "model", threading.Event())

    assert result["vocals"] == "/out/song_(vocals).wav"
    assert result["vocals_db"] == pytest.approx(-20.0, abs=0.2)


def test_separating_can_be_cancelled(audio):
    cancel = threading.Event()
    cancel.set()
    state = _Separator()

    with pytest.raises(Cancelled):
        stem_worker.separate(state, "in.wav", "/out", "model", cancel)
    assert state.hooks == []


@pytest.mark.parametrize("model", [None, DEREVERB_MODEL])
def test_songs_are_separated_with_the_model_asked_for(audio, model):
    audio["/out/song_(vocals).wav"] = audio["/out/song_(other).wav"] = _sine(440)
    state = _Separator()
    job = {"op": "separate", "wav": "in.wav", "out_dir": "/out", "model": model}

    stem_worker._handle(state, job, threading.Event())

    assert state.used == [model or SEPARATION_MODEL]


class _Tensor(np.ndarray):
    """A NumPy array with the little of a PyTorch tensor's interface used."""

    def unsqueeze(self, axis):
        return np.expand_dims(self, axis).view(_Tensor)

    def squeeze(self, axis):
        return np.squeeze(np.asarray(self), axis).view(_Tensor)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.fixture
def crepe(monkeypatch):
    """A pitch tracker that hears A4 throughout; the frames each call made."""
    made = []

    def predict(audio, rate, hop_length, **kwargs):
        frames = 1 + audio.shape[1] // hop_length
        made.append(frames)
        return (np.full((1, frames), 440.0).view(_Tensor), np.full((1, frames), 0.9).view(_Tensor))

    fake = SimpleNamespace(
        predict=predict,
        decode=SimpleNamespace(weighted_argmax=None),
        filter=SimpleNamespace(median=lambda x, n: x),
    )
    torch = SimpleNamespace(from_numpy=lambda a: a.view(_Tensor))
    monkeypatch.setitem(sys.modules, "torchcrepe", fake)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return made


@pytest.mark.parametrize("extra", [0, 1, 2, 159])
def test_pitch_is_tracked_whatever_the_length(crepe, extra):
    """Frames filling their batches exactly, samples left over, once failed."""
    hop = 160
    vocals = _sine(440, seconds=10)[: 511 * hop + extra]

    midi, confidence = stem_worker.track_pitch(vocals, None)

    assert len(midi) == len(confidence) == 512
    assert crepe[0] % stem_worker._PITCH_BATCH == 0
    assert midi[100] == pytest.approx(69)


def test_quiet_leftovers_of_the_music_are_not_singing(crepe):
    vocals = np.concatenate([_sine(440, level=0.5), _sine(440, level=0.001)])

    midi, confidence = stem_worker.track_pitch(vocals, None)

    assert confidence[50] > 0 and confidence[-50] == 0
    assert math.isnan(midi[-50])


def test_the_pitch_curve_is_written_as_json(monkeypatch, audio, tmp_path):
    audio["v.wav"] = _sine(440)
    monkeypatch.setattr(
        stem_worker,
        "track_pitch",
        lambda vocals, device: (np.array([69.004, np.nan]), np.array([0.91, 0.0])),
    )
    out = tmp_path / "pitch.json"

    stem_worker._handle(
        SimpleNamespace(device=None), {"op": "pitch", "vocals": "v.wav", "out": str(out)}, None
    )

    assert json.loads(out.read_text()) == {
        "hop": 0.01,
        "midi": [69.0, None],
        "confidence": [0.91, 0.0],
    }


# --- The Whisper worker ---


def _result(*segments):
    """A stable-ts result from [(word, start, end), ...] segments."""
    return SimpleNamespace(
        segments=[
            SimpleNamespace(
                text=" ".join(w for w, _, _ in words),
                words=[
                    SimpleNamespace(word=f" {w}", start=s, end=e, probability=0.5)
                    for w, s, e in words
                ],
            )
            for words in segments
        ],
        regroup=lambda how: None,
    )


@pytest.fixture
def whisper(monkeypatch):
    monkeypatch.setattr(whisper_worker, "_end_job", lambda: None)
    state = whisper_worker._State.__new__(whisper_worker._State)
    state.config = WhisperConfig()
    state.model = MagicMock()
    state.model.refine.side_effect = lambda audio, result, **kwargs: result
    return state


HEARD = _result([("hello", 1.0, 1.5), ("world", 1.5, 2.0)], [])


def _job(whisper, op, **params):
    job = {"op": op, "audio": "v.wav", "language": "en", **params}
    return whisper_worker._handle(whisper, job, threading.Event())


def test_lyrics_are_aligned_then_refined(whisper):
    whisper.model.align.return_value = HEARD

    words = _job(whisper, "align", text="hello world")

    assert words[0] == {"word": "hello", "start": 1.0, "end": 1.5, "probability": 0.5}
    whisper.model.refine.assert_called_once()
    # None leaves stable-ts's own default.
    assert "failure_threshold" not in whisper.model.align.call_args.kwargs


def test_transcribing_for_the_matcher_is_not_refined(whisper):
    whisper.model.transcribe.return_value = HEARD

    assert [w["word"] for w in _job(whisper, "transcribe")] == ["hello", "world"]
    whisper.model.refine.assert_not_called()


def test_transcribing_line_by_line_leaves_out_empty_ones(whisper):
    whisper.model.transcribe.return_value = HEARD

    (line,) = _job(whisper, "transcribe_lines")

    assert (line["text"], line["start"], line["end"]) == ("hello world", 1.0, 2.0)


@pytest.mark.parametrize("handle", [stem_worker._handle, whisper_worker._handle])
def test_an_unknown_job_is_refused(handle, whisper):
    with pytest.raises(ValueError, match="unknown job"):
        handle(whisper, {"op": "dance", "audio": "", "language": ""}, threading.Event())


def test_the_worker_is_started_with_the_servers_config(monkeypatch):
    started = MagicMock()
    monkeypatch.setattr(whisper_worker, "_State", started)
    config = WhisperConfig(model="tiny")

    whisper_worker._load(["/models", json.dumps(asdict(config))])

    started.assert_called_once_with("/models", config)


# --- Starting them ---


@pytest.mark.parametrize(
    "missing, charts, karaoke",
    [(None, True, True), ("stable_whisper", True, False), ("torch", False, False)],
)
def test_what_the_add_on_allows_goes_by_what_is_installed(monkeypatch, missing, charts, karaoke):
    monkeypatch.setattr(calls, "find_spec", lambda module: module != missing)

    assert calls.charts_available() is charts
    assert calls.available() is karaoke
