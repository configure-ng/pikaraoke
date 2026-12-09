"""Tests for the processing page's routes: the host follows and redoes karaoke tracks."""

from unittest.mock import MagicMock, patch

import pytest

from pikaraoke.lib.genius import GeniusHit
from pikaraoke.routes.processing import processing_bp
from tests.conftest import make_route_app

SONG = "/songs/Fukai Mori---abcdefghijk.mp4"


@pytest.fixture
def k():
    k = MagicMock()
    k.playback_controller.now_playing_filename = SONG
    k.song_manager.display_name_from_path.return_value = "Fukai Mori"
    k.processing_manager.progress.return_value = {
        "active": None,
        "queued": [],
        "recent": [],
        "log": [],
    }
    k.processing_manager.status.return_value = "ready"
    k.preferences.get_or_default.return_value = ""
    with patch("pikaraoke.routes.processing.get_karaoke_instance", return_value=k):
        yield k


@pytest.fixture
def host():
    return make_route_app(processing_bp, [], admin=True).test_client()


def test_the_page_renders_for_the_host(k, host):
    with patch("pikaraoke.routes.processing.get_site_name", return_value="PiKaraoke"):
        reply = host.get("/processing")
    assert reply.status_code == 200 and "processing-log" in reply.data.decode()


def test_the_page_is_not_for_guests(k):
    guest = make_route_app(processing_bp, [], admin=False).test_client()
    with patch("pikaraoke.routes.processing.get_site_name", return_value="PiKaraoke"):
        assert guest.get("/processing").status_code == 302
    assert guest.get("/api/processing/status").status_code in (401, 403)


def test_the_status_names_the_playing_song(k, host):
    status = host.get("/api/processing/status").get_json()

    assert status["playing"] == {"song": SONG, "title": "Fukai Mori", "status": "ready"}
    assert status["genius"] is False


def test_a_song_is_redone_with_the_lyrics_source_picked(k, host):
    k.processing_manager.reprocess.return_value = True

    reply = host.post("/api/processing/reprocess", json={"song": SONG, "source": "captions"})

    assert reply.get_json() == {"success": True}
    k.processing_manager.reprocess.assert_called_once_with(SONG, {"source": "captions"})


def test_a_song_is_redone_with_lyrics_from_genius(k, host):
    host.post("/api/processing/reprocess", json={"song": SONG, "genius": "42"})

    k.processing_manager.reprocess.assert_called_once_with(SONG, {"genius": 42})


def test_an_unknown_lyrics_source_is_refused(k, host):
    reply = host.post("/api/processing/reprocess", json={"song": SONG, "source": "anywhere"})

    assert reply.status_code == 400
    k.processing_manager.reprocess.assert_not_called()


def test_a_song_can_be_cancelled(k, host):
    k.processing_manager.cancel.return_value = True

    assert host.post("/api/processing/cancel", json={"song": SONG}).get_json() == {"success": True}
    k.processing_manager.cancel.assert_called_once_with(SONG)


def test_genius_is_searched(k, host):
    k.genius_client.return_value.search.return_value = [
        GeniusHit(1, "Fukai Mori", "Do As Infinity")
    ]

    hits = host.get("/api/processing/genius?q=fukai mori").get_json()

    assert hits == [{"id": 1, "title": "Fukai Mori", "artist": "Do As Infinity"}]


def test_library_songs_played_as_is_are_searched_to_make_karaoke(k, host):
    k.song_manager.songs = ["/songs/b---bbbbbbbbbbb.mp4", SONG, "/songs/Other---ccccccccccc.mp4"]
    k.song_manager.display_name_from_path.side_effect = lambda s: s.split("/")[-1].split("---")[0]
    k.db.is_karaoke.side_effect = lambda s: s == "/songs/b---bbbbbbbbbbb.mp4"

    assert host.get("/api/processing/library?q=FUKAI").get_json() == [
        {"song": SONG, "title": "Fukai Mori"}
    ]
    assert host.get("/api/processing/library?q=b").get_json() == []
    assert host.get("/api/processing/library?q=").get_json() == []


def test_a_library_song_is_made_karaoke(k, host):
    k.make_karaoke.return_value = True

    reply = host.post("/api/processing/make_karaoke", json={"song": SONG})

    assert reply.get_json() == {"success": True}
    k.make_karaoke.assert_called_once_with(SONG, None)


@pytest.mark.parametrize(
    "picked, choice",
    [
        ({"lyrics_source": "captions"}, {"source": "captions"}),
        ({"lyrics_source": "lrclib", "lrclib_id": 7}, {"source": "lrclib", "lrclib_id": 7}),
    ],
)
def test_a_library_song_is_made_again_with_lyrics_picked(k, host, picked, choice):
    k.make_karaoke.return_value = True

    host.post("/api/processing/make_karaoke", json={"song": SONG, **picked})

    k.make_karaoke.assert_called_once_with(SONG, choice)


@pytest.mark.parametrize("picked", [{"lyrics_source": "lrclib"}, {"lyrics_source": "other"}])
def test_a_malformed_lyrics_pick_is_refused(k, host, picked):
    reply = host.post("/api/processing/make_karaoke", json={"song": SONG, **picked})

    assert reply.status_code == 400
    k.make_karaoke.assert_not_called()
