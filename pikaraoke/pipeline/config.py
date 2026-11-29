"""Tuning for the karaoke pipeline: the separator, Whisper and the joint matcher.

The Whisper sections are splatted into stable-ts calls as keyword arguments,
so adding a stable-ts option is a field here and nothing else. The values
come from the fork this pipeline was ported from, tuned on a 27-song corpus;
the comments say what each one bought there.
"""

from dataclasses import dataclass, field

# The separator model, shared with the note charts: the lead vocals out, the
# rest of the music left as the karaoke track.
SEPARATION_MODEL = "vocals_mel_band_roformer.ckpt"
# Same MelBand Roformer family and size, so swapping it in for a reverb-washed
# vocal never needs more graphics memory than separating did.
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
WHISPER_MODEL = "large-v3-turbo"


@dataclass
class AlignKwargs:
    """``model.align(audio, text, **kwargs)``: forced alignment, the joint
    matcher's align candidates. A low word-duration floor gives it more
    anchor words, and it interpolates between them."""

    # Silero VAD pre-pass: gates whisper to voiced regions only.
    vad: bool = True
    vad_threshold: float = 0.05
    suppress_silence: bool = True
    suppress_word_ts: bool = True
    # Mel features restricted to the human vocal range (~85-3000 Hz).
    only_voice_freq: bool = True
    min_word_dur: float = 0.1
    max_word_dur: float | None = 5.0
    # Zero-duration words are dropped rather than left as 0-cs entries.
    remove_instant_words: bool = True
    original_split: bool = False
    failure_threshold: float | None = None
    nonspeech_skip: float | None = None
    # Tokens aligned per pass: higher reduces misalignment (default 100).
    token_step: int | None = 150


@dataclass
class TranscribeKwargs:
    """``model.transcribe(audio, **kwargs)``. Singing has lower token
    probabilities and more repetition than speech, so the speech-tuned
    segment filters are relaxed."""

    vad: bool = True
    vad_threshold: float = 0.05
    suppress_silence: bool = True
    suppress_word_ts: bool = True
    only_voice_freq: bool = True
    min_word_dur: float = 0.1
    word_timestamps: bool = True
    temperature: float = 0.0
    beam_size: int = 5
    patience: float | None = 1.0
    length_penalty: float | None = 1.0
    no_speech_threshold: float | None = 0.3  # 0.6 dropped uncertain sung segments
    logprob_threshold: float | None = None  # -1.0 trips on singing
    compression_ratio_threshold: float | None = 3.0  # 2.4 rejected repeated choruses
    # Off: one wrong segment must not cascade into hallucinated or skipped ones.
    condition_on_previous_text: bool = False


@dataclass
class RefineKwargs:
    """``model.refine(audio, result, **kwargs)``, after either pass."""

    steps: str = "s"  # starts only: half the cost of "se"
    word_level: bool = True


@dataclass
class WhisperConfig:
    """Everything the Whisper worker needs, sent to it once at start."""

    model: str = WHISPER_MODEL
    align: AlignKwargs = field(default_factory=AlignKwargs)
    transcribe: TranscribeKwargs = field(default_factory=TranscribeKwargs)
    refine: RefineKwargs = field(default_factory=RefineKwargs)
    # Transcription regrouping (stable-ts shorthand): clamp_max, split at
    # punctuation, split at 0.3 s gaps, merge short gaps of up to 5 words.
    regroup: str = "cm_sp=.* /,/?/!/。_sg=.3_mg=.2+5"


@dataclass
class PipelineConfig:
    whisper: WhisperConfig = field(default_factory=WhisperConfig)

    # --- Joint matcher (pikaraoke.lib.joint_match) ---
    # Forced alignment and an independent transcription both place each lyric
    # line; an interval-scheduling DP picks the best non-overlapping set:
    #   score = transcribe_match + alpha * align_agreement * alpha_weight
    # 2.0 from a 27-song sweep: 4.0 kept lines misplaced into a spoken
    # interlude, and most songs are insensitive between the two.
    joint_alpha: float = 2.0
    # Time slack either side of a candidate window when counting transcribed
    # words inside it, and padding for collapsed align candidates.
    joint_margin_s: float = 0.3
    # Transcribed windows further than this (normalized edit ratio) from a
    # lyric line are never candidates; 0.25 -> 0.75 lifted lines placed from
    # 85.6% to 89.4% with no more gross misplacements.
    joint_max_edit_ratio: float = 0.75
    # Second pass: spans between trusted lines that hold a doubtful one are
    # re-aligned on their own (pikaraoke.lib.windowed_realign); gross
    # misplacements 77 -> 58 across 23 songs.
    joint_windowed_realign: bool = True
    # Line timings from captions or LRCLIB repair lines the audio misplaced
    # and fill ones it could not place (pikaraoke.lib.srt_prior), once an
    # anchor check confirms they follow this video; gross misplacements
    # 75 -> 50 across 22 songs.
    joint_timing_prior: bool = True
    # Under this many transcribed words a minute the vocal is taken to be
    # washed in reverb: it is de-reverbed and the alignment re-run (the one
    # such song measured 14.4; every other song 50.5 or more). 0 disables.
    dereverb_yield_wpm: float = 30.0

    # The karaoke track and vocals are kept as AAC; ~128 kbps VBR.
    aac_quality: str = "2"
