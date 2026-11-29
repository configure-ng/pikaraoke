"""The timing stage: when each word of the lyrics is sung, from the vocals.

With a lyric sheet, Whisper both force-aligns it to the vocals and, on its
own, transcribes them; the joint matcher (pikaraoke.lib.joint_match) then
places each line from whichever of the two placed it best. Then, in turn:

- A vocal washed in reverb starves the transcription, so when it yields too
  few words the vocal is de-reverbed and both passes run again.
- Stretches between trusted lines that hold a doubtful one are re-aligned on
  their own (pikaraoke.lib.windowed_realign).
- Timings from the captions or LRCLIB repair lines still misplaced and fill
  any left unplaced (pikaraoke.lib.srt_prior).

Each refinement keeps the last good result if it fails. With no sheet, what
is sung is transcribed line by line. Sets ``line_objects`` (each line's text,
start, end and words) and ``lyric_method``.
"""

import difflib
import logging
import wave
from collections.abc import Callable
from pathlib import Path

from pikaraoke.lib import japanese
from pikaraoke.lib.joint_match import match_words_to_lines_joint_with_stats
from pikaraoke.lib.lyrics import in_thread
from pikaraoke.lib.srt_prior import apply_srt_prior
from pikaraoke.lib.token_align import _normalize_token
from pikaraoke.lib.windowed_realign import (
    analyze_pass1,
    build_spans,
    merge_spans,
    replay_span,
    span_align_lines,
    span_needs_realign,
)
from pikaraoke.pipeline.config import DEREVERB_MODEL, PipelineConfig
from pikaraoke.pipeline.context import Phase, PipelineCancelled, StageContext
from pikaraoke.pipeline.stages.audio import run_ffmpeg
from pikaraoke.pipeline.stages.lyric_source import LyricSheet
from pikaraoke.pipeline.workers.calls import Workers, model_call


def regroup_words(words: list[dict], tokens: list[str]) -> list[dict]:
    """Whisper's timed words, cut again at other word boundaries over the
    same text: one timed word per token, in order.

    For Japanese, which Whisper times in its own sub-word pieces. The text is
    matched character by character (spaces ignored), so pieces Whisper drops
    leave their characters' tokens to be timed by their neighbours.
    """
    chars: list[tuple[str, float, float]] = []
    for w in words:
        text = "".join(w["word"].split())
        span = (w["end"] - w["start"]) / max(1, len(text))
        chars += [
            (c, w["start"] + i * span, w["start"] + (i + 1) * span) for i, c in enumerate(text)
        ]
    wanted = "".join("".join(t.split()) for t in tokens)
    timed = "".join(c for c, _, _ in chars)
    at: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(None, wanted, timed, autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            at[block.a + k] = block.b + k

    out, pos, last_end = [], 0, words[0]["start"] if words else 0.0
    for token in tokens:
        length = len("".join(token.split()))
        hits = [at[i] for i in range(pos, pos + length) if i in at]
        pos += length
        if hits:
            start, end = chars[min(hits)][1], chars[max(hits)][2]
        else:
            start = end = last_end
        out.append({"word": token, "start": start, "end": end})
        last_end = end
    return out


def sung_language(workers: Workers, ctx: StageContext) -> str:
    """The language the vocals are sung in, heard by Whisper; once a run."""
    if "language" not in ctx.artifacts:
        ctx.artifacts["language"] = model_call(
            ctx.cancel,
            Phase.TRANSCRIBE,
            workers.whisper,
            "language",
            audio=str(ctx.artifacts["vocals_wav"]),
        )
        logging.info(f"Lyrics: sung in {ctx.artifacts['language']}")
    return ctx.artifacts["language"]


def _wav_duration(path: Path) -> float:
    with wave.open(str(path)) as wav:
        return wav.getnframes() / wav.getframerate()


class LyricAlignStage:
    name = "align"

    def __init__(self, workers: Workers, config: PipelineConfig, run: Callable = in_thread) -> None:
        self._workers = workers
        self._config = config
        # The matcher is pure Python and can take seconds: off the server's loop.
        self._run = run

    def run(self, ctx: StageContext) -> None:
        sheet: LyricSheet | None = ctx.artifacts.get("sheet")
        vocals = Path(ctx.artifacts["vocals_wav"])
        if sheet is not None and sheet.japanese:
            language = ctx.artifacts["language"] = "ja"
        else:
            language = sung_language(self._workers, ctx)

        if sheet is None or not sheet.lines:
            lines = self._call(
                ctx, Phase.TRANSCRIBE, "transcribe_lines", audio=str(vocals), language=language
            )
            if language == "ja":
                for line in lines:
                    line["words"] = regroup_words(line["words"], japanese.split_words(line["text"]))
            ctx.artifacts["line_objects"] = lines
            ctx.artifacts["lyric_method"] = "transcribe"
            return
        ctx.artifacts["line_objects"] = self._joint(ctx, sheet, vocals, language)
        ctx.artifacts["lyric_method"] = f"{sheet.origin}+joint"

    def _call(self, ctx: StageContext, phase: Phase, op: str, **params):
        return model_call(ctx.cancel, phase, self._workers.whisper, op, **params)

    def _align(
        self,
        ctx: StageContext,
        audio: Path,
        lines: list[str],
        align_lines: list[str],
        language: str,
    ) -> list[dict]:
        """Forced alignment: one timed word per matched token of align_lines."""
        is_japanese = language == "ja"
        text = "\n".join(lines if is_japanese else align_lines)
        words = self._call(
            ctx, Phase.ALIGN, "align", audio=str(audio), text=text, language=language
        )
        if is_japanese:
            words = [
                w
                for w in regroup_words(words, [t for l in align_lines for t in l.split()])
                if _normalize_token(w["word"])
            ]
        return words

    def _transcribe(self, ctx: StageContext, audio: Path, language: str) -> list[dict]:
        words = self._call(ctx, Phase.TRANSCRIBE, "transcribe", audio=str(audio), language=language)
        if language == "ja" and words:
            words = regroup_words(words, japanese.split_words("".join(w["word"] for w in words)))
        return words

    def _joint(
        self, ctx: StageContext, sheet: LyricSheet, vocals: Path, language: str
    ) -> list[dict]:
        cfg = self._config
        align_words = self._align(ctx, vocals, sheet.lines, sheet.align_lines, language)
        transcribe_words = self._transcribe(ctx, vocals, language)

        if self._washed_in_reverb(transcribe_words, vocals):
            retried = self._dereverb_retry(ctx, sheet, vocals, language)
            if retried is not None:
                vocals, align_words, transcribe_words = retried

        line_objects, stats = self._run(
            lambda: match_words_to_lines_joint_with_stats(
                align_words,
                transcribe_words,
                sheet.lines,
                sheet.align_lines,
                alpha=cfg.joint_alpha,
                margin_s=cfg.joint_margin_s,
                max_edit_ratio=cfg.joint_max_edit_ratio,
            )
        )
        logging.info(f"Lyrics: joint match placed {_placed(line_objects)}/{len(sheet.lines)} lines")
        if cfg.joint_windowed_realign:
            try:
                line_objects = self._realign_windows(
                    ctx, sheet, vocals, language, line_objects, stats, align_words, transcribe_words
                )
            except PipelineCancelled:
                raise
            except Exception:  # a refinement must never fail the song
                logging.exception("Lyrics: re-aligning stretches failed, keeping the first pass")
        if cfg.joint_timing_prior and sheet.cues:
            try:
                line_objects, prior = self._run(
                    lambda: apply_srt_prior(
                        line_objects,
                        transcribe_words,
                        sheet.lines,
                        sheet.align_lines,
                        sheet.cues,
                        margin_s=cfg.joint_margin_s,
                        max_edit_ratio=cfg.joint_max_edit_ratio,
                        source=sheet.origin,
                    )
                )
                logging.info(f"Lyrics: {sheet.origin} timing {_describe_prior(prior)}")
            except Exception:  # a refinement must never fail the song
                logging.exception(f"Lyrics: the {sheet.origin} timing failed, keeping the audio's")
        return line_objects

    def _washed_in_reverb(self, transcribe_words: list[dict], vocals: Path) -> bool:
        if self._config.dereverb_yield_wpm <= 0:
            return False
        try:
            minutes = _wav_duration(vocals) / 60
        except (wave.Error, OSError, EOFError):
            return False
        if minutes <= 0:
            return False
        wpm = len(transcribe_words) / minutes
        if wpm >= self._config.dereverb_yield_wpm:
            return False
        logging.warning(f"Lyrics: only {wpm:.0f} words a minute heard; de-reverbing the vocals")
        return True

    def _dereverb_retry(
        self, ctx: StageContext, sheet: LyricSheet, vocals: Path, language: str
    ) -> tuple[Path, list[dict], list[dict]] | None:
        """Both passes again on the vocals de-reverbed, or None to keep the first."""
        try:
            dry = model_call(
                ctx.cancel,
                Phase.DEREVERB,
                self._workers.stem,
                "separate",
                wav=str(vocals),
                out_dir=str(ctx.tmp_dir),
                model=DEREVERB_MODEL,
            )["vocals"]
            dry = Path(dry)
            return (
                dry,
                self._align(ctx, dry, sheet.lines, sheet.align_lines, language),
                self._transcribe(ctx, dry, language),
            )
        except PipelineCancelled:
            raise
        except Exception as e:  # a refinement must never fail the song
            logging.warning(f"Lyrics: de-reverbing failed, keeping the vocals as they were: {e}")
            return None

    def _realign_windows(
        self,
        ctx: StageContext,
        sheet: LyricSheet,
        vocals: Path,
        language: str,
        line_objects: list[dict],
        stats: dict,
        align_words: list[dict],
        transcribe_words: list[dict],
    ) -> list[dict]:
        cfg = self._config
        anchors, suspects = analyze_pass1(
            sheet.align_lines,
            line_objects,
            stats,
            transcribe_words,
            margin_s=cfg.joint_margin_s,
            max_edit_ratio=cfg.joint_max_edit_ratio,
        )
        if not suspects or not anchors:
            # Nothing doubtful; or nothing trusted to bound a stretch, when
            # re-aligning the whole song would only repeat the first pass.
            return line_objects
        spans = build_spans(anchors, len(sheet.lines), _wav_duration(vocals))
        todo = [s for s in spans if span_needs_realign(s, suspects)]
        if not todo:
            return line_objects
        logging.info(f"Lyrics: re-aligning {len(todo)} of {len(spans)} stretches")
        results = [
            self._realign_span(ctx, sheet, vocals, language, span, k, transcribe_words)
            for k, span in enumerate(todo)
        ]
        return merge_spans(line_objects, todo, results, len(sheet.lines), align_words)

    def _realign_span(
        self,
        ctx: StageContext,
        sheet: LyricSheet,
        vocals: Path,
        language: str,
        span: dict,
        index: int,
        transcribe_words: list[dict],
    ):
        """One stretch re-aligned on its own; None keeps the first pass for it."""
        sub_align = span_align_lines(span, sheet.align_lines)
        if sub_align is None:
            return None
        sub_lines = sheet.lines[span["lid_lo"] : span["lid_hi"] + 1]
        piece = ctx.tmp_dir / f"stretch{index:02d}.wav"
        try:
            # Seeking as an input option is sample-exact on a WAV.
            run_ffmpeg(
                [
                    "-ss",
                    f"{span['t0']:.3f}",
                    "-to",
                    f"{span['t1']:.3f}",
                    "-i",
                    str(vocals),
                    str(piece),
                ],
                ctx.cancel,
                Phase.REALIGN,
            )
            words = self._align(ctx, piece, sub_lines, sub_align, language)
        except PipelineCancelled:
            raise
        except Exception as e:  # a refinement must never fail the song
            logging.warning(
                f"Lyrics: re-aligning lines {span['lid_lo']}-{span['lid_hi']} failed: {e}"
            )
            return None
        finally:
            piece.unlink(missing_ok=True)
        for w in words:
            w["start"] += span["t0"]
            w["end"] += span["t0"]
        return replay_span(
            span,
            words,
            transcribe_words,
            sheet.lines,
            sheet.align_lines,
            alpha=self._config.joint_alpha,
            margin_s=self._config.joint_margin_s,
            max_edit_ratio=self._config.joint_max_edit_ratio,
        )


def _placed(line_objects: list[dict]) -> int:
    return sum(1 for obj in line_objects if obj.get("words"))


def _describe_prior(stats: dict) -> str:
    if stats.get("bailed"):
        return f"not used ({stats['bailed']})"
    return f"moved {stats.get('n_snapped', 0)} lines, filled {stats.get('n_filled', 0)}"
