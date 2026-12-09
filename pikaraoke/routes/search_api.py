"""API for previewing and downloading YouTube results, and finding lyrics for them."""

import flask_babel
from flask import jsonify
from flask_smorest import Blueprint
from marshmallow import Schema, ValidationError, fields, validate, validates_schema

from pikaraoke.lib.auth import public
from pikaraoke.lib.current_app import get_karaoke_instance
from pikaraoke.lib.lrclib import search_lrclib
from pikaraoke.lib.singer_manager import SINGER_NAME_MAX_LENGTH
from pikaraoke.lib.youtube_dl import canonical_youtube_url, get_stream_url

_ = flask_babel.gettext

search_api_bp = Blueprint("search_api", __name__)

# How many lyrics database matches the download dialog lists.
_LYRICS_HITS = 10


def _validate_youtube_target(value: str, field_name: str) -> str:
    canonical = canonical_youtube_url(value)
    if canonical is None:
        # MSG: Error when a download or preview URL is not a valid YouTube video URL or ID
        raise ValidationError(_("Invalid YouTube URL"), field_name)
    return canonical


class PreviewQuery(Schema):
    url = fields.String(required=True, metadata={"description": "YouTube video URL to preview"})

    @validates_schema
    def check_url(self, data, **kwargs):
        data["url"] = _validate_youtube_target(data["url"], "url")


class LyricsQuery(Schema):
    q = fields.String(
        required=True,
        validate=validate.Length(min=1, max=200),
        metadata={"description": "Song title and artist to find lyrics for"},
    )


class DownloadBody(Schema):
    song_url = fields.String(required=True, metadata={"description": "YouTube URL to download"})
    song_added_by = fields.String(
        required=True,
        validate=validate.Length(max=SINGER_NAME_MAX_LENGTH),
        metadata={"description": "Name of the user requesting the download"},
    )
    song_title = fields.String(
        required=True, metadata={"description": "Display title for the song"}
    )
    queue = fields.Boolean(
        load_default=False, metadata={"description": "Whether to queue the song after download"}
    )
    karaoke = fields.Boolean(
        load_default=False,
        metadata={"description": "Make the song karaoke (the AI add-on) rather than play it as is"},
    )
    lyrics_source = fields.String(
        load_default=None,
        allow_none=True,
        validate=validate.OneOf(["captions", "lrclib"]),
        metadata={
            "description": "Where a karaoke song's lyrics come from; the best found if unset"
        },
    )
    lrclib_id = fields.Integer(
        load_default=None,
        allow_none=True,
        validate=validate.Range(min=1),
        metadata={"description": "The LRCLIB entry picked, when lyrics_source is lrclib"},
    )

    @validates_schema
    def check_fields(self, data, **kwargs):
        name = data["song_added_by"]
        # Whitespace-only is blank: it would be truthy everywhere the name is read.
        if not name.strip():
            # MSG: Error when a download is requested without a name
            raise ValidationError(_("A name is required"), "song_added_by")
        if "<" in name or ">" in name:
            # MSG: Error when a singer name contains disallowed HTML angle brackets
            raise ValidationError(_("Invalid singer name"), "song_added_by")
        if (data["lyrics_source"] == "lrclib") != (data["lrclib_id"] is not None):
            raise ValidationError("lrclib_id goes with the lrclib source", "lrclib_id")
        data["song_url"] = _validate_youtube_target(data["song_url"], "song_url")


@search_api_bp.route("/api/preview")
@public
@search_api_bp.arguments(PreviewQuery, location="query")
def preview(query):
    """Get a direct stream URL for previewing a YouTube video."""
    stream_url = get_stream_url(query["url"])
    if stream_url is None:
        return jsonify({"error": "Could not fetch stream URL"}), 500
    return jsonify({"stream_url": stream_url})


@search_api_bp.route("/api/search_lyrics")
@public
@search_api_bp.arguments(LyricsQuery, location="query")
def search_lyrics(query):
    """Songs in the LRCLIB lyrics database matching a query."""
    hits = search_lrclib(query["q"])[:_LYRICS_HITS]
    return jsonify(
        [
            {
                "id": h["id"],
                "title": h["trackName"],
                "artist": h["artistName"],
                "duration": h.get("duration"),
            }
            for h in hits
        ]
    )


@search_api_bp.route("/api/download", methods=["POST"])
@public
@search_api_bp.arguments(DownloadBody, location="json")
def download(form):
    """Download a video from YouTube."""
    k = get_karaoke_instance()
    song = form["song_url"]
    user = form["song_added_by"]
    title = form["song_title"]
    queue = form.get("queue", False)

    # Queue the download (processed serially by the download worker)
    lyrics_choice = None
    if form["lyrics_source"]:
        lyrics_choice = {"source": form["lyrics_source"]}
        if form["lrclib_id"] is not None:
            lyrics_choice["lrclib_id"] = form["lrclib_id"]
    k.download_manager.queue_download(
        song, queue, user, title, form.get("karaoke", False), lyrics_choice
    )

    return jsonify({"status": "ok"})
