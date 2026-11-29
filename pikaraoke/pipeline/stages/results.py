"""The last stages: the timed lyrics and the note chart, into the song's record.

Both are timed to the video itself, unlike lyrics and charts made from an
original recording found elsewhere, so they need no offset to line up.
"""

import json
import logging

from pikaraoke.lib import chart
from pikaraoke.lib.chart_manager import notes_from_file
from pikaraoke.lib.karaoke_database import KaraokeDatabase
from pikaraoke.lib.lyrics import build_lyrics
from pikaraoke.pipeline.context import Phase, StageContext
from pikaraoke.pipeline.stages.lyric_source import lrclib_lines
from pikaraoke.pipeline.workers.calls import Workers, model_call


def lyrics_json(
    line_objects: list[dict],
    origin: str,
    method: str,
    language: str | None,
    lrclib: list[list],
) -> str | None:
    """The stored lyrics (see lyrics.py), each line with its words' timings:
    [start, end, word] rows the TV colours the line in by. The LRCLIB lyrics
    they replace are kept, for timing the song again from them."""
    timed = sorted((o for o in line_objects if o.get("words")), key=lambda o: o["start"])
    if not timed:
        return None
    lyrics = build_lyrics([(round(o["start"], 2), o["text"]) for o in timed])
    for line, obj in zip(lyrics["lines"], timed):
        line["end"] = round(obj["end"], 2)
        line["words"] = [
            [round(w["start"], 2), round(w["end"], 2), w["word"]] for w in obj["words"]
        ]
    lyrics["source"] = {"origin": origin, "method": method, "language": language}
    lyrics["lrclib"] = lrclib
    return json.dumps(lyrics, ensure_ascii=False)


class SaveLyricsStage:
    name = "save_lyrics"

    def __init__(self, db: KaraokeDatabase) -> None:
        self._db = db

    def run(self, ctx: StageContext) -> None:
        sheet = ctx.artifacts.get("sheet")
        stored = lyrics_json(
            ctx.artifacts["line_objects"],
            sheet.origin if sheet else "transcribed",
            ctx.artifacts["lyric_method"],
            ctx.artifacts.get("language"),
            lrclib_lines(self._db.get_lyrics(str(ctx.song_path))),
        )
        if stored is None:
            logging.info("Lyrics: no line could be timed, keeping what the song had")
            return
        song = str(ctx.song_path)
        self._db.set_lyrics(song, stored, 0.0)
        # The vocals are gone from the music: shown by default, they are what
        # there is to sing from.
        self._db.set_lyrics_display(song, "on", 0.0)
        ctx.artifacts["lyrics_saved"] = True


class NoteChartStage:
    """The note chart, from the separated vocals' pitch."""

    name = "chart"

    def __init__(self, db: KaraokeDatabase, workers: Workers) -> None:
        self._db = db
        self._workers = workers

    def run(self, ctx: StageContext) -> None:
        out = ctx.tmp_dir / "pitch.json"
        model_call(
            ctx.cancel,
            Phase.CHART,
            self._workers.stem,
            "pitch",
            vocals=str(ctx.artifacts["vocals_wav"]),
            out=str(out),
        )
        song = str(ctx.song_path)
        notes = notes_from_file(str(out))
        if not notes:
            self._db.set_chart(song, None, "missing")
            ctx.artifacts["chart"] = "missing"
            return
        # Charts are drawn shifted by the lyrics offset, which lyrics found
        # elsewhere (when timing these failed) may still have.
        row = self._db.get_chart(song)
        shift = row["offset"] if row else 0.0
        notes = [chart.Note(n.start - shift, n.length, n.pitch) for n in notes]
        self._db.set_chart(song, chart.to_json(notes, "generated"), "found")
        ctx.artifacts["chart"] = "found"
        logging.info(f"Chart: {len(notes)} notes")
