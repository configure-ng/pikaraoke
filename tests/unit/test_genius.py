"""Unit tests for pikaraoke.lib.genius — GeniusClient and sidecar I/O."""

import threading
from unittest.mock import MagicMock, patch

import pytest

from pikaraoke.lib.genius import (
    GeniusClient,
    GeniusHit,
    GeniusUnavailable,
)

# ---------------------------------------------------------------------------
# GeniusClient — construction
# ---------------------------------------------------------------------------


class TestGeniusClientConstruction:
    """GeniusClient is always constructed, even with an empty token (DD2)."""

    def test_empty_token_creates_instance(self):
        client = GeniusClient(api_token="")
        assert client is not None
        assert client._token == ""
        assert client._genius is None

    def test_nonempty_token_creates_genius_instance(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="test-token-123")
            mock_cls.assert_called_once_with("test-token-123", timeout=15.0)
            assert client._genius is mock_inst

    def test_default_timeout(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_cls.return_value = MagicMock()
            client = GeniusClient(api_token="tok")
            mock_cls.assert_called_once_with("tok", timeout=15.0)

    def test_custom_timeout(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_cls.return_value = MagicMock()
            client = GeniusClient(api_token="tok", timeout=30.0)
            mock_cls.assert_called_once_with("tok", timeout=30.0)

    def test_remove_section_headers_true(self):
        """Genius client strips section headers so the aligner sees only sung text."""
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            GeniusClient(api_token="tok")
            assert mock_inst.remove_section_headers is True

    def test_skip_non_songs_true(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            GeniusClient(api_token="tok")
            assert mock_inst.skip_non_songs is True


# ---------------------------------------------------------------------------
# GeniusClient.search
# ---------------------------------------------------------------------------


class TestGeniusClientSearch:
    """GeniusClient.search() returns [] on failure; filters by type and blocked term."""

    def test_empty_token_returns_empty_list(self):
        client = GeniusClient(api_token="")
        result = client.search("anything")
        assert result == []

    def test_search_returns_filtered_hits(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.return_value = {
                "sections": [
                    {
                        "hits": [
                            {
                                "type": "song",
                                "result": {
                                    "id": 100,
                                    "title": "Never Gonna Give You Up",
                                    "primary_artist": {"name": "Rick Astley"},
                                },
                            },
                            {
                                "type": "artist",
                                "result": {
                                    "id": 200,
                                    "title": "Rick Astley",
                                    "primary_artist": {"name": "Rick Astley"},
                                },
                            },
                            {
                                "type": "song",
                                "result": {
                                    "id": 300,
                                    "title": "Song 2",
                                    "primary_artist": {"name": "Blur"},
                                },
                            },
                        ]
                    }
                ]
            }

            hits = client.search("rick astley")
            assert len(hits) == 2
            assert hits[0].id == 100
            assert hits[0].title == "Never Gonna Give You Up"
            assert hits[0].artist == "Rick Astley"
            assert hits[1].id == 300

    def test_search_drops_translation_artist_when_query_has_genius(self):
        """When the query contains 'genius', drop hits with 'translation' in artist."""
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.return_value = {
                "sections": [
                    {
                        "hits": [
                            {
                                "type": "song",
                                "result": {
                                    "id": 1,
                                    "title": "Song",
                                    "primary_artist": {"name": "Genius English Translations"},
                                },
                            },
                            {
                                "type": "song",
                                "result": {
                                    "id": 2,
                                    "title": "Good Song",
                                    "primary_artist": {"name": "Real Artist"},
                                },
                            },
                        ]
                    }
                ]
            }

            hits = client.search("genius search term")
            assert len(hits) == 1
            assert hits[0].id == 2

    def test_search_drops_genius_artist_when_query_has_no_genius(self):
        """When the query doesn't contain 'genius', drop hits with 'genius' in artist."""
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.return_value = {
                "sections": [
                    {
                        "hits": [
                            {
                                "type": "song",
                                "result": {
                                    "id": 1,
                                    "title": "Lyrics",
                                    "primary_artist": {"name": "Genius"},
                                },
                            },
                            {
                                "type": "song",
                                "result": {
                                    "id": 2,
                                    "title": "Good Song",
                                    "primary_artist": {"name": "Real Artist"},
                                },
                            },
                        ]
                    }
                ]
            }

            hits = client.search("some song")
            assert len(hits) == 1
            assert hits[0].id == 2

    def test_search_respects_limit(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            hits_data = []
            for i in range(20):
                hits_data.append(
                    {
                        "type": "song",
                        "result": {
                            "id": i,
                            "title": f"Song {i}",
                            "primary_artist": {"name": f"Artist {i}"},
                        },
                    }
                )
            mock_inst.search.return_value = {"sections": [{"hits": hits_data}]}

            hits = client.search("query", limit=3)
            assert len(hits) == 3

    def test_search_returns_empty_on_exception(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.side_effect = Exception("network error")
            hits = client.search("query")
            assert hits == []

    def test_search_returns_empty_on_none_response(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.return_value = None
            hits = client.search("query")
            assert hits == []

    def test_search_returns_empty_on_empty_sections(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.return_value = {"sections": []}
            hits = client.search("query")
            assert hits == []

    def test_search_returns_empty_on_malformed_response(self):
        """Review-fix: parse errors on a malformed-but-truthy response honor
        the documented "[] on any failure" contract instead of escaping."""
        malformed = [
            {"sections": [None]},  # null section -> AttributeError
            # song hit with null primary_artist and no artist_names -> AttributeError
            {
                "sections": [
                    {"hits": [{"type": "song", "result": {"primary_artist": {"name": None}}}]}
                ]
            },
            # song hit missing id/title -> KeyError
            {"sections": [{"hits": [{"type": "song", "result": {"artist_names": "X"}}]}]},
        ]
        for payload in malformed:
            with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
                mock_inst = MagicMock()
                mock_cls.return_value = mock_inst
                client = GeniusClient(api_token="tok")
                mock_inst.search.return_value = payload
                assert client.search("query") == [], payload


# ---------------------------------------------------------------------------
# GeniusClient.fetch_song
# ---------------------------------------------------------------------------


class TestGeniusClientFetchLyrics:
    """GeniusClient.fetch_song() raises GeniusUnavailable on failure."""

    def test_empty_token_raises_genius_unavailable(self):
        client = GeniusClient(api_token="")
        with pytest.raises(GeniusUnavailable, match="not configured"):
            client.fetch_song(123)

    def test_fetch_returns_lyrics_text(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_song = MagicMock()
            mock_song.lyrics = "[Verse 1]\nHello world\n[Chorus]\nYeah\n"
            mock_inst.search_song.return_value = mock_song

            text = client.fetch_song(456).text
            assert "[Verse 1]" in text
            assert "Hello world" in text

    def test_fetch_raises_on_empty_lyrics(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_song = MagicMock()
            mock_song.lyrics = ""
            mock_inst.search_song.return_value = mock_song

            with pytest.raises(GeniusUnavailable, match="empty lyrics"):
                client.fetch_song(456)

    def test_fetch_raises_on_none_song(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search_song.return_value = None

            with pytest.raises(GeniusUnavailable, match="empty lyrics"):
                client.fetch_song(456)

    def test_fetch_raises_on_exception(self):
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search_song.side_effect = Exception("API error")

            with pytest.raises(GeniusUnavailable, match="fetch failed"):
                client.fetch_song(456)

    def test_fetch_uses_song_id_not_song_name(self):
        """fetch_song must call search_song(song_id=) — the page-scraping path."""
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_song = MagicMock()
            mock_song.lyrics = "lyrics"
            mock_inst.search_song.return_value = mock_song

            client.fetch_song(789)
            mock_inst.search_song.assert_called_once_with(song_id=789)


# ---------------------------------------------------------------------------
# GeniusClient thread safety
# ---------------------------------------------------------------------------


class TestGeniusClientThreadSafety:
    """Search and fetch_song share a threading.Lock."""

    def test_client_has_lock(self):
        client = GeniusClient(api_token="")
        assert isinstance(client._lock, type(threading.Lock()))

    def test_search_acquires_lock(self):
        """Verify search() acquires the lock — confirmed by it not crashing
        when two threads call it concurrently (basic smoke)."""
        with patch("pikaraoke.lib.genius.lyricsgenius.Genius") as mock_cls:
            mock_inst = MagicMock()
            mock_cls.return_value = mock_inst
            client = GeniusClient(api_token="tok")

            mock_inst.search.return_value = {"sections": [{"hits": []}]}

            results = []
            errors = []

            def do_search():
                try:
                    results.append(client.search("test"))
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=do_search) for _ in range(5)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            assert not errors
            assert len(results) == 5


# ---------------------------------------------------------------------------
# GeniusHit dataclass
# ---------------------------------------------------------------------------


class TestGeniusHit:
    def test_frozen(self):
        hit = GeniusHit(id=1, title="Song", artist="Artist")
        with pytest.raises(AttributeError):
            hit.id = 2

    def test_equality(self):
        a = GeniusHit(id=1, title="Song", artist="Artist")
        b = GeniusHit(id=1, title="Song", artist="Artist")
        assert a == b

    def test_inequality(self):
        a = GeniusHit(id=1, title="Song", artist="Artist")
        b = GeniusHit(id=2, title="Song", artist="Artist")
        assert a != b
