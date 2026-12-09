"""Tests for songs made karaoke or kept as is, and getting karaoke songs ready
to sing ahead of time: lyrics, then karaoke track, then note chart."""

from unittest.mock import MagicMock

from pikaraoke.karaoke import Karaoke


def _karaoke(lyrics_status, processed=False):
    k = MagicMock()
    k.db.get_lyrics.return_value = {"status": lyrics_status}
    k.processing_manager.request.return_value = processed
    return k


def test_a_song_never_looked_up_gets_its_lyrics_first():
    k = _karaoke(None)

    Karaoke.prepare_song(k, "/songs/a.mp4")

    k.lyrics_manager.request.assert_called_once_with("/songs/a.mp4")
    k.chart_manager.request.assert_not_called()


def test_a_looked_up_song_gets_its_chart():
    k = _karaoke("found")

    Karaoke.prepare_song(k, "/songs/a.mp4")

    k.chart_manager.request.assert_called_once_with("/songs/a.mp4")
    k.chart_manager.retry_failed.assert_called_once_with("/songs/a.mp4")
    k.lyrics_manager.request.assert_not_called()


def test_a_song_with_its_own_vocals_is_made_a_karaoke_track_which_charts_it():
    k = _karaoke("found", processed=True)

    Karaoke.prepare_song(k, "/songs/a.mp4")

    k.processing_manager.request.assert_called_once_with("/songs/a.mp4")
    k.chart_manager.request.assert_not_called()


def test_only_karaoke_songs_are_got_ready():
    k = MagicMock()
    k.db.get_karaoke_paths_not_ready.return_value = ["/songs/a.mp4", "/songs/b.mp4"]

    assert Karaoke.make_all_charts(k) == 2

    assert [c.args[0] for c in k.prepare_song.call_args_list] == ["/songs/a.mp4", "/songs/b.mp4"]


def test_a_song_downloaded_as_is_is_left_as_it_is():
    k = MagicMock()

    Karaoke.register_downloaded_song(k, "/songs/a.mp4", "abcdefghijk")

    k.song_manager.register_download.assert_called_once_with("/songs/a.mp4")
    k.db.set_karaoke.assert_not_called()
    k.prepare_song.assert_not_called()
    k.lyrics_manager.request.assert_not_called()


def test_a_song_downloaded_to_make_karaoke_is_started_on():
    k = MagicMock()
    k.processing_manager.available = True

    Karaoke.register_downloaded_song(k, "/songs/a.mp4", "abcdefghijk", True)

    k.db.set_karaoke.assert_called_once_with("/songs/a.mp4")
    k.prepare_song.assert_called_once_with("/songs/a.mp4")


def test_a_library_song_can_be_made_karaoke():
    k = MagicMock()
    k.processing_manager.available = True
    k.db.get_song_identity.return_value = (7, None)

    assert Karaoke.make_karaoke(k, "/songs/a.mp4")

    k.db.set_karaoke.assert_called_once_with("/songs/a.mp4")
    k.prepare_song.assert_called_once_with("/songs/a.mp4")


def test_a_song_not_in_the_library_or_without_the_add_on_is_not_made_karaoke():
    k = MagicMock()
    k.processing_manager.available = True
    k.db.get_song_identity.return_value = (None, None)
    assert not Karaoke.make_karaoke(k, "/songs/gone.mp4")

    k.processing_manager.available = False
    k.db.get_song_identity.return_value = (7, None)
    assert not Karaoke.make_karaoke(k, "/songs/a.mp4")
    k.db.set_karaoke.assert_not_called()


def _ready(karaoke, status, available=True):
    k = MagicMock()
    k.db.is_karaoke.return_value = karaoke
    k.processing_manager.available = available
    k.processing_manager.status.return_value = status
    return Karaoke.is_ready_to_sing(k, "/songs/a.mp4")


def test_a_karaoke_song_waits_until_processed():
    assert not _ready(True, None)
    assert not _ready(True, "queued")
    assert not _ready(True, "processing")
    for status in ("ready", "instrumental", "failed", "cancelled"):
        assert _ready(True, status)


def test_a_song_as_is_or_without_the_add_on_never_waits():
    assert _ready(False, None)
    assert _ready(True, None, available=False)


def test_a_karaoke_song_plays_on_a_plain_background_with_its_karaoke_track():
    k = MagicMock()
    k.db.is_karaoke.return_value = True
    k.processing_manager.karaoke_track.return_value = ("/d/karaoke.m4a", "/d/vocals.m4a")
    k.preferences.get_or_default.return_value = 0.25

    version = Karaoke._karaoke_version(k, "/songs/a.mp4")

    assert version.background
    assert version.tracks.karaoke == "/d/karaoke.m4a" and version.tracks.vocals_volume == 0.25


def test_a_karaoke_song_with_no_vocals_keeps_its_audio_and_one_as_is_its_video():
    k = MagicMock()
    k.db.is_karaoke.return_value = True
    k.processing_manager.karaoke_track.return_value = None
    assert Karaoke._karaoke_version(k, "/songs/a.mp4").tracks is None

    k.db.is_karaoke.return_value = False
    assert Karaoke._karaoke_version(k, "/songs/a.mp4") is None


def test_queue_position():
    k = MagicMock()
    k.queue_manager.queue = [{"file": "/songs/a.mp4"}, {"file": "/songs/b.mp4"}]

    assert Karaoke._queue_position(k, "/songs/b.mp4") == 1
    assert Karaoke._queue_position(k, "/songs/c.mp4") is None


def test_lyrics_picked_with_the_download_are_set_before_it_is_started_on():
    k = MagicMock()
    k.processing_manager.available = True
    choice = {"source": "lrclib", "lrclib_id": 7}

    Karaoke.register_downloaded_song(k, "/songs/a.mp4", "abcdefghijk", True, choice)

    calls = [c[0] for c in k.mock_calls]
    k._choose_lyrics.assert_called_once_with("/songs/a.mp4", choice)
    assert calls.index("_choose_lyrics") < calls.index("prepare_song")


def test_a_picked_database_entry_goes_to_the_lookup_too():
    k = MagicMock()

    Karaoke._choose_lyrics(k, "/songs/a.mp4", {"source": "lrclib", "lrclib_id": 7})

    k.processing_manager.choose_lyrics.assert_called_once()
    k.lyrics_manager.pick.assert_called_once_with("/songs/a.mp4", 7)


def test_a_song_made_again_has_its_lyrics_looked_up_again():
    k = MagicMock()
    k.processing_manager.available = True
    k.processing_manager.status.return_value = "ready"
    k.db.get_song_identity.return_value = (7, None)

    assert Karaoke.make_karaoke(k, "/songs/a.mp4")

    k._choose_lyrics.assert_called_once_with("/songs/a.mp4", {})
    calls = [c[0] for c in k.mock_calls]
    assert calls.index("db.forget_lyrics") < calls.index("prepare_song")


def test_a_song_being_processed_is_not_started_again():
    k = MagicMock()
    k.processing_manager.available = True
    k.processing_manager.status.return_value = "processing"
    k.db.get_song_identity.return_value = (7, None)

    assert not Karaoke.make_karaoke(k, "/songs/a.mp4")
    k.db.forget_lyrics.assert_not_called()
