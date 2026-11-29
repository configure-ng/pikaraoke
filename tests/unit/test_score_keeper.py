"""Tests for ScoreKeeper: real singing scores from mic audio against the song."""

import zipfile

import numpy as np
import pytest

from pikaraoke.lib import pitch
from pikaraoke.lib import score_keeper as sk
from pikaraoke.lib.chart import Note
from pikaraoke.lib.events import EventSystem
from pikaraoke.lib.score_keeper import Melody, PlaybackState, ScoreKeeper

MIC_RATE = 16000
CHUNK = 800  # 50 ms, as the sound manager delivers it
# C, G, Am, F: two seconds each.
CHORDS = [[48, 60, 64, 67], [43, 59, 62, 67], [45, 60, 64, 69], [41, 60, 65, 69]]
SONG_S = 8.0
RNG = np.random.default_rng(3)


def _tone(midi: float, seconds: float, rate: int, harmonics: int = 6) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    phase = 2 * np.pi * 440 * 2 ** ((midi - 69) / 12) * t
    return sum(np.sin(k * phase) / k for k in range(1, harmonics + 1))


def _backing(semitones: int = 0) -> np.ndarray:
    rate = pitch.BACKING_SAMPLERATE
    x = np.concatenate([sum(_tone(m + semitones, 2.0, rate) for m in c) for c in CHORDS])
    return (x / np.abs(x).max()).astype(np.float32)


def _sing(notes_per_chord, semitones: int = 0, level: float = 0.3) -> np.ndarray:
    """Half-second notes with short breaths; notes_per_chord(chord) picks each note."""
    out = []
    for chord in CHORDS:
        for _ in range(4):
            note = _tone(notes_per_chord(chord) + semitones, 0.4, MIC_RATE, harmonics=8)
            out += [note / np.abs(note).max() * level, np.zeros(int(0.1 * MIC_RATE))]
    return np.concatenate(out) + RNG.normal(0, 0.002, int(SONG_S * MIC_RATE))


def in_tune(chord):
    return RNG.choice(chord[1:]) % 12 + 60


def off_key(chord):
    return RNG.uniform(55, 72)


def silence():
    return RNG.normal(0, 0.002, int(SONG_S * MIC_RATE))


class _Song:
    """A ScoreKeeper over a fake playback whose position the test drives."""

    def __init__(self, monkeypatch, semitones=0, enabled=True, backing=None, melody=None):
        monkeypatch.setattr(
            sk, "decode_audio", lambda path: _backing() if backing is None else backing
        )
        self.events = EventSystem()
        self.state = PlaybackState("PB1", "/songs/song.mp4", semitones, None, False)
        self.captures = []
        self.pitches = []
        self.keeper = ScoreKeeper(
            events=self.events,
            set_capture=self.captures.append,
            get_playback=lambda: self.state,
            is_enabled=lambda: enabled,
            spawn=lambda f, *args: f(*args),
            get_melody=lambda path: melody,
            on_pitch=self.pitches.append,
        )

    def play(self, **mics: np.ndarray) -> dict | None:
        self.events.emit("playback_started")
        for start in range(0, int(SONG_S * MIC_RATE), CHUNK):
            self.state.position = (start + CHUNK) / MIC_RATE
            for mic, signal in mics.items():
                chunk = np.clip(signal[start : start + CHUNK], -1, 1)
                self.keeper.feed(mic, (chunk * 32767).astype(np.int16).tobytes(), MIC_RATE)
        return self.keeper.result("PB1")


def test_singing_in_tune_beats_singing_off_key(monkeypatch):
    good = _Song(monkeypatch).play(mic=_sing(in_tune))
    bad = _Song(monkeypatch).play(mic=_sing(off_key))

    assert good["mics"][0]["score"] >= 85
    assert bad["mics"][0]["score"] <= 50


def test_no_mic_means_no_score(monkeypatch):
    """Nothing to measure skips the score screen, rather than inventing a number."""
    assert _Song(monkeypatch).play() is None


def test_a_mic_on_but_unsung_scores_zero(monkeypatch):
    assert _Song(monkeypatch).play(mic=silence()) == {
        "mics": [{"number": 1, "score": 0}],
        "combined": None,
    }


def test_duet_scores_each_mic_and_their_average(monkeypatch):
    result = _Song(monkeypatch).play(a=_sing(in_tune), b=_sing(off_key))

    first, second = result["mics"]
    assert (first["number"], second["number"]) == (1, 2)
    assert first["score"] > second["score"]
    assert result["combined"] == round((first["score"] + second["score"]) / 2)


def test_an_unused_mic_leaves_the_duet_but_keeps_numbering(monkeypatch):
    """Mic 2 stays Mic 2 when only it was sung into."""
    result = _Song(monkeypatch).play(a=silence(), b=_sing(in_tune))

    assert [mic["number"] for mic in result["mics"]] == [2]
    assert result["combined"] is None


def test_singing_follows_a_key_change(monkeypatch):
    """A transposed song is heard shifted; following it is in tune, ignoring it is not."""
    followed = _Song(monkeypatch, semitones=2).play(mic=_sing(in_tune, semitones=2))
    ignored = _Song(monkeypatch, semitones=2).play(mic=_sing(in_tune))

    assert followed["mics"][0]["score"] >= 85
    assert ignored["mics"][0]["score"] < followed["mics"][0]["score"] - 30


def test_audio_while_paused_is_not_scored(monkeypatch):
    song = _Song(monkeypatch)
    song.events.emit("playback_started")
    song.state.position, song.state.is_paused = 1.0, True

    song.keeper.feed("mic", (_sing(in_tune)[:CHUNK] * 32767).astype(np.int16).tobytes(), MIC_RATE)

    assert song.keeper.result("PB1") == {"mics": [{"number": 1, "score": 0}], "combined": None}


def test_result_is_only_for_the_song_that_played(monkeypatch):
    song = _Song(monkeypatch)
    song.play(mic=_sing(in_tune))

    assert song.keeper.result("PB0") is None
    assert song.keeper.result(None) is None


def test_mics_are_captured_only_while_a_song_plays(monkeypatch):
    song = _Song(monkeypatch)
    song.events.emit("playback_started")
    song.events.emit("song_ended", "complete")

    assert song.captures == [song.keeper.feed, None]


def test_disabled_scoring_listens_to_nothing(monkeypatch):
    decoded = []
    song = _Song(monkeypatch, enabled=False)
    monkeypatch.setattr(sk, "decode_audio", lambda path: decoded.append(path))

    song.events.emit("playback_started")

    assert song.captures == []
    assert decoded == []


def test_an_undecodable_song_has_no_score(monkeypatch):
    monkeypatch.setattr(sk, "decode_audio", lambda path: None)
    song = _Song(monkeypatch)
    monkeypatch.setattr(sk, "decode_audio", lambda path: None)

    assert song.play(mic=_sing(in_tune)) is None


class TestDecodeAudio:
    @pytest.fixture
    def ffmpeg(self, monkeypatch):
        calls = []

        def fake_run(cmd, input=None, **kwargs):
            calls.append((cmd, input))
            return type("Done", (), {"returncode": 0, "stdout": b"\x00\x40" * 4, "stderr": b""})

        monkeypatch.setattr(sk.subprocess, "run", fake_run)
        return calls

    def test_decodes_a_song_file_to_mono_floats(self, ffmpeg):
        samples = sk.decode_audio("/songs/song.mp4")

        cmd, stdin = ffmpeg[0]
        assert cmd[:2] == ["ffmpeg", "-nostdin"] and "/songs/song.mp4" in cmd and stdin is None
        assert cmd[cmd.index("-ar") + 1] == str(pitch.BACKING_SAMPLERATE)
        assert np.allclose(samples, 0.5)

    def test_streams_the_mp3_out_of_a_zipped_cdg(self, ffmpeg, tmp_path):
        archive = tmp_path / "Song.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("Song.cdg", b"graphics")
            z.writestr("Song.MP3", b"mp3 bytes")

        sk.decode_audio(str(archive))

        cmd, stdin = ffmpeg[0]
        assert "-nostdin" not in cmd and cmd[cmd.index("-i") + 1] == "pipe:0"
        assert stdin == b"mp3 bytes"


# The melody of the test song as a chart: each chord's notes in turn, half a
# second apart, as _sing() sings them.
MELODY_NOTES = [c[1 + i % 3] % 12 + 60 for c in CHORDS for i in range(4)]
CHART = Melody([Note(0.5 * i, 0.4, p) for i, p in enumerate(MELODY_NOTES)], offset=0.0)


def _melody_singer(shift=0.0):
    notes = iter(MELODY_NOTES)
    return lambda chord: next(notes) + shift


def test_with_a_chart_singing_the_melody_beats_singing_around_it(monkeypatch):
    melody = _Song(monkeypatch, melody=CHART).play(mic=_sing(_melody_singer()))
    chord_tones = _Song(monkeypatch, melody=CHART).play(mic=_sing(in_tune))
    off = _Song(monkeypatch, melody=CHART).play(mic=_sing(_melody_singer(1.0)))

    assert melody["mics"][0]["score"] >= 90
    # Harmony scoring rewards any chord tone; the chart wants the melody's.
    assert chord_tones["mics"][0]["score"] < melody["mics"][0]["score"] - 20
    assert off["mics"][0]["score"] < 50


def test_with_a_chart_the_melody_an_octave_down_is_right(monkeypatch):
    low = _Song(monkeypatch, melody=CHART).play(mic=_sing(_melody_singer(-12.0)))

    assert low["mics"][0]["score"] >= 90


def test_with_a_chart_the_key_change_moves_the_notes(monkeypatch):
    followed = _Song(monkeypatch, semitones=2, melody=CHART).play(
        mic=_sing(_melody_singer(), semitones=2)
    )

    assert followed["mics"][0]["score"] >= 90


def test_with_a_chart_the_backing_is_not_analysed(monkeypatch):
    song = _Song(monkeypatch, melody=CHART)
    decoded = []
    monkeypatch.setattr(sk, "decode_audio", lambda path: decoded.append(path))

    song.events.emit("playback_started")

    assert decoded == []


def test_pitch_goes_to_the_tv_as_it_is_sung(monkeypatch):
    song = _Song(monkeypatch)
    song.play(a=silence(), b=_sing(_melody_singer()))

    by_mic = {}
    for message in song.pitches:
        by_mic.setdefault(message["mic"], []).extend(message["frames"])
    assert set(by_mic) == {1, 2}
    # The silent mic sends no notes; the singing one sends the melody.
    assert all(note is None for _, note in by_mic[1])
    sung = [note for t, note in by_mic[2] if note is not None and 0.1 < t % 0.5 < 0.35]
    assert len(sung) > 100
    first = [note for t, note in by_mic[2] if note is not None and 0.1 < t < 0.35]
    assert first and abs(np.median(first) - MELODY_NOTES[0]) < 0.3


def _live(song):
    frames = []
    for message in song.pitches:
        frames.extend(message["frames"])
    return frames


def test_a_soft_low_note_after_loud_singing_still_shows(monkeypatch):
    """A baritone dropping to a soft low note: a sixth of the loud level, at 98 Hz."""
    loud = _tone(67, 2.0, MIC_RATE, harmonics=8)
    soft = _tone(43, 2.0, MIC_RATE, harmonics=8)
    voice = np.concatenate(
        [loud / np.abs(loud).max() * 0.4, soft / np.abs(soft).max() * 0.06, np.zeros(4 * MIC_RATE)]
    )
    song = _Song(monkeypatch)
    song.play(a=voice + RNG.normal(0, 0.002, len(voice)))

    low = [note for t, note in _live(song) if 2.3 < t < 3.8]
    shown = [note for note in low if note is not None]
    assert len(shown) > 0.9 * len(low)
    assert abs(np.median(shown) - 43) < 0.3


def test_a_note_is_followed_through_a_rough_patch_but_silence_ends_it(monkeypatch):
    """A held note with a breathy dip in the middle, then a rest."""
    note = _tone(57, 2.0, MIC_RATE, harmonics=8)
    note = note / np.abs(note).max() * 0.3
    dip = slice(int(0.9 * MIC_RATE), int(1.1 * MIC_RATE))
    note[dip] = note[dip] * 0.35 + RNG.normal(0, 0.03, dip.stop - dip.start)
    voice = np.concatenate([note, np.zeros(6 * MIC_RATE)])
    song = _Song(monkeypatch)
    song.play(a=voice + RNG.normal(0, 0.002, len(voice)))

    frames = _live(song)
    held = [n for t, n in frames if 0.2 < t < 1.9]
    assert all(n is not None and abs(n - 57) < 0.5 for n in held)
    assert all(n is None for t, n in frames if 2.3 < t < 7.5)


def test_an_octave_slip_inside_a_note_is_put_back():
    track = sk._MicTrack(samplerate=MIC_RATE)
    frame = _tone(60, 0.05, MIC_RATE)
    gate = 0.01
    assert sk._follow(track, frame, MIC_RATE, 1.0, 0.3, 60.0, gate) == 60.0
    assert sk._follow(track, frame, MIC_RATE, 1.02, 0.3, 72.1, gate) == pytest.approx(60.1)
    # After a rest, a new note an octave up is the singer's, not a slip.
    assert sk._follow(track, frame, MIC_RATE, 2.0, 0.3, 72.0, gate) == 72.0
