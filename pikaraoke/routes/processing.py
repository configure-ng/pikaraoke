"""The processing page: songs being made karaoke tracks, and redoing one.

For the host, like Settings: what the AI add-on is doing, its log, and the
lyrics a song is timed to when the ones picked by themselves were wrong.
"""

import flask_babel
from flask import jsonify, render_template, request
from flask_smorest import Blueprint

from pikaraoke.lib.current_app import get_karaoke_instance, get_site_name

_ = flask_babel.gettext

processing_bp = Blueprint("processing", __name__)

# Where a song's lyrics can come from when it is redone (lyric_source.py).
_SOURCES = ("captions", "lrclib", "transcribe")


@processing_bp.route("/processing")
def processing():
    """The processing dashboard. Admin-only by omission, as Settings is."""
    return render_template(
        "processing.html",
        site_title=get_site_name(),
        # MSG: Title of the page showing songs being made into karaoke tracks.
        title=_("Processing"),
    )


@processing_bp.route("/api/processing/status")
def status():
    """What is being processed, what waits, what was done, and the log."""
    k = get_karaoke_instance()
    playing = k.playback_controller.now_playing_filename
    progress = k.processing_manager.progress()
    progress["playing"] = (
        {
            "song": playing,
            "title": k.song_manager.display_name_from_path(playing),
            "status": k.processing_manager.status(playing),
        }
        if playing
        else None
    )
    progress["genius"] = bool(k.preferences.get_or_default("genius_token"))
    return jsonify(progress)


@processing_bp.route("/api/processing/cancel", methods=["POST"])
def cancel():
    """Stop processing a song, or take it out of the queue."""
    song = (request.get_json(silent=True) or {}).get("song", "")
    return jsonify({"success": get_karaoke_instance().processing_manager.cancel(song)})


@processing_bp.route("/api/processing/reprocess", methods=["POST"])
def reprocess():
    """Process a song again, its lyrics from a source picked here: one of
    _SOURCES, or a Genius song by id."""
    body = request.get_json(silent=True) or {}
    choice: dict = {}
    if body.get("genius"):
        try:
            choice["genius"] = int(body["genius"])
        except (TypeError, ValueError):
            return jsonify({"success": False}), 400
    elif body.get("source"):
        if body["source"] not in _SOURCES:
            return jsonify({"success": False}), 400
        choice["source"] = body["source"]
    done = get_karaoke_instance().processing_manager.reprocess(body.get("song", ""), choice)
    return jsonify({"success": done})


@processing_bp.route("/api/processing/genius")
def genius_search():
    """Songs on Genius matching a query, to time a song's lyrics to."""
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])
    hits = get_karaoke_instance().genius_client().search(query)
    return jsonify([{"id": h.id, "title": h.title, "artist": h.artist} for h in hits])
