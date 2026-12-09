"""Tests for the Add New page: it acquires songs and flags ones already held."""

import json
from unittest.mock import MagicMock, patch

import pytest
from flask import Flask
from flask_babel import Babel

from pikaraoke.lib.singer_manager import SINGER_NAME_MAX_LENGTH
from pikaraoke.lib.youtube_dl import SearchResult
from pikaraoke.routes.search import search_bp
from pikaraoke.routes.search_api import search_api_bp
from tests.conftest import make_route_app

HELD = SearchResult("Held Song", "https://youtu.be/aaaaaaaaaaa", "aaaaaaaaaaa", "Chan", "3:21")
MISSING = SearchResult(
    "Missing Song", "https://youtu.be/zzzzzzzzzzz", "zzzzzzzzzzz", "Chan", "4:05"
)

# The rendered elements, not the bare class name -- that also appears in the page's CSS.
# The row carries the queue-or-not intent, so there is no global toggle to read.
QUEUE_BUTTON = 'class="button is-success search_result_items_download" data-queue="1"'
SAVE_BUTTON = 'class="button search_result_items_download" data-queue=""'


@pytest.fixture
def app():
    return make_route_app(
        search_bp,
        [
            ("/", "home.home"),
            ("/queue", "queue.queue"),
            ("/browse", "files.browse"),
            ("/info", "info.info"),
            ("/api/download", "search_api.download"),
            ("/api/preview", "search_api.preview"),
            ("/api/search_lyrics", "search_api.search_lyrics"),
        ],
    )


def _rows(response):
    """The rendered result rows only.

    The page's script block builds the in-library markup client-side for songs
    that finish downloading, so a whole-body search matches text that is not on
    screen.
    """
    body = response.data.decode()
    start = body.index('<ul id="search-results"')
    return body[start : body.index("</ul>", start)]


def _search(client, results, library_matches, karaoke_available=False):
    k = MagicMock()
    k.db.get_paths_by_youtube_ids.return_value = library_matches
    k.processing_manager.available = karaoke_available
    with (
        patch("pikaraoke.routes.search.get_karaoke_instance", return_value=k),
        patch("pikaraoke.routes.search.get_site_name", return_value="PiKaraoke"),
        patch("pikaraoke.routes.search.get_search_results", return_value=results),
    ):
        return client.get("/search?search_string=whatever"), k


class TestAcquisitionOnly:
    def test_page_renders_without_the_local_library_dropdown(self, client):
        response, _ = _search(client, [MISSING], {})
        body = response.data.decode()
        assert response.status_code == 200
        assert "selectize" not in body
        # The removed dropdown was the only element naming this field; the shared
        # queueing script in base.html posts it, so the bare name now matches that.
        assert 'id="song_to_add"' not in body
        assert "search_string_input" in body

    def test_autocomplete_endpoint_is_gone(self, client):
        assert client.get("/autocomplete?q=abba").status_code == 404


class TestLibraryMatches:
    def test_looked_up_once_for_the_whole_page(self, client):
        _, k = _search(client, [HELD, MISSING], {})
        k.db.get_paths_by_youtube_ids.assert_called_once_with(["aaaaaaaaaaa", "zzzzzzzzzzz"])

    def test_not_queried_when_there_are_no_results(self, client):
        with (
            patch("pikaraoke.routes.search.get_karaoke_instance") as get_k,
            patch("pikaraoke.routes.search.get_site_name", return_value="PiKaraoke"),
        ):
            client.get("/search")
            get_k.return_value.db.get_paths_by_youtube_ids.assert_not_called()

    def test_held_song_offers_a_queue_action_instead_of_a_download(self, client):
        response, _ = _search(client, [HELD], {"aaaaaaaaaaa": "/songs/Held Song.mp4"})
        rows = _rows(response)
        assert "In library" in rows
        assert "add-song-link" in rows
        assert QUEUE_BUTTON not in rows
        assert SAVE_BUTTON not in rows

    def test_missing_song_offers_both_queue_and_save(self, client):
        """The row carries the intent, so there is no global queue-once-downloaded toggle."""
        response, _ = _search(client, [MISSING], {})
        rows = _rows(response)
        assert "In library" not in rows
        assert QUEUE_BUTTON in rows
        assert SAVE_BUTTON in rows

    def test_no_global_queue_toggle_remains(self, client):
        """The removed checkboxes were #add-to-queue-direct and #add-to-queue-search."""
        response, _ = _search(client, [MISSING], {})
        assert "add-to-queue" not in response.data.decode()

    def test_a_mixed_page_renders_both(self, client):
        response, _ = _search(client, [HELD, MISSING], {"aaaaaaaaaaa": "/songs/Held Song.mp4"})
        rows = _rows(response)
        assert "In library" in rows
        assert "add-song-link" in rows
        assert QUEUE_BUTTON in rows
        assert SAVE_BUTTON in rows

    def test_every_result_field_reaches_the_row(self, client):
        """The download script reads value= and data-ytTitle, so a dropped field
        breaks downloading at click time on a page that still looks correct."""
        response, _ = _search(client, [MISSING], {})
        rows = _rows(response)
        assert 'data-ytTitle="Missing Song"' in rows
        assert 'value="https://youtu.be/zzzzzzzzzzz"' in rows
        assert "vi/zzzzzzzzzzz/mqdefault.jpg" in rows
        assert "4:05" in rows
        assert "Chan" in rows


class TestDownloadRequiresName:
    """A download must carry a name, the same invariant as the queue add: the
    song is attributed the moment it is requested."""

    @pytest.fixture
    def api_client(self):
        app = Flask(__name__)
        Babel(app)
        app.register_blueprint(search_api_bp)
        return app.test_client()

    def _download(self, client, body):
        return client.post("/api/download", data=json.dumps(body), content_type="application/json")

    @pytest.mark.parametrize("name", ["", "   ", "\t"])
    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_blank_name_refused(self, mock_get_instance, api_client, name):
        body = {
            "song_url": "https://youtu.be/dQw4w9WgXcQ",
            "song_title": "T",
            "song_added_by": name,
        }

        assert self._download(api_client, body).status_code == 422
        # Validation refuses before the view runs, so no download is queued.
        mock_get_instance.assert_not_called()

    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_absent_name_refused(self, mock_get_instance, api_client):
        body = {"song_url": "https://youtu.be/dQw4w9WgXcQ", "song_title": "T"}

        assert self._download(api_client, body).status_code == 422
        mock_get_instance.assert_not_called()

    @pytest.mark.parametrize(
        "bad_name",
        [
            '<img src=x onerror="console.log(document.domain)">',
            "Alice <script>",
            "Bob > Carol",
            "x" * (SINGER_NAME_MAX_LENGTH + 1),
        ],
    )
    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_angle_brackets_or_overlong_name_refused(self, mock_get_instance, api_client, bad_name):
        body = {
            "song_url": "https://youtu.be/dQw4w9WgXcQ",
            "song_title": "T",
            "song_added_by": bad_name,
        }

        assert self._download(api_client, body).status_code == 422
        mock_get_instance.assert_not_called()

    @pytest.mark.parametrize(
        "bad_url",
        [
            "--batch-file=/etc/hostname",
            "--config-locations=/etc/passwd",
            "http://127.0.0.1:8080/internal",
            "https://evil.com/watch?v=dQw4w9WgXcQ",
            "https://www.youtube.com/watch?v=short",
        ],
    )
    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_non_youtube_or_option_song_url_refused_on_download(
        self, mock_get_instance, api_client, bad_url
    ):
        body = {"song_url": bad_url, "song_title": "T", "song_added_by": "Tester"}

        assert self._download(api_client, body).status_code == 422
        mock_get_instance.assert_not_called()

    @pytest.mark.parametrize(
        "bad_url",
        [
            "--batch-file=/etc/hostname",
            "http://127.0.0.1:8080/internal",
            "https://evil.com/watch?v=dQw4w9WgXcQ",
        ],
    )
    @patch("pikaraoke.routes.search_api.get_stream_url")
    def test_non_youtube_or_option_url_refused_on_preview(
        self, mock_get_stream_url, api_client, bad_url
    ):
        assert api_client.get(f"/api/preview?url={bad_url}").status_code == 422
        mock_get_stream_url.assert_not_called()

    @pytest.mark.parametrize(
        "input_url",
        [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://youtu.be/dQw4w9WgXcQ?si=abc",
            "https://www.youtube.com/v/dQw4w9WgXcQ",
            "dQw4w9WgXcQ",
        ],
    )
    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_valid_youtube_url_or_id_canonicalized_on_download(
        self, mock_get_instance, api_client, input_url
    ):
        body = {"song_url": input_url, "song_title": "T", "song_added_by": "Tester"}

        resp = self._download(api_client, body)
        assert resp.status_code == 200
        mock_get_instance.return_value.download_manager.queue_download.assert_called_once_with(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False, "Tester", "T", False, None
        )


class TestAsIsOrKaraoke:
    @pytest.fixture
    def api_client(self):
        app = Flask(__name__)
        Babel(app)
        app.register_blueprint(search_api_bp)
        return app.test_client()

    def test_a_download_asks_as_is_or_karaoke_with_the_ai_add_on(self, client):
        resp, _ = _search(client, [], {}, karaoke_available=True)
        assert 'id="version-modal"' in resp.get_data(as_text=True)

    def test_without_the_add_on_a_download_is_as_is(self, client):
        resp, _ = _search(client, [], {})
        assert 'id="version-modal"' not in resp.get_data(as_text=True)

    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_the_choice_reaches_the_download(self, mock_get_instance, api_client):
        body = {
            "song_url": "dQw4w9WgXcQ",
            "song_title": "T",
            "song_added_by": "Tester",
            "karaoke": True,
        }

        resp = api_client.post("/api/download", json=body)

        assert resp.status_code == 200
        mock_get_instance.return_value.download_manager.queue_download.assert_called_once_with(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ", False, "Tester", "T", True, None
        )

    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_the_name_is_tidied_as_a_queue_add_tidies_it(self, mock_get_instance, api_client):
        body = {"song_url": "dQw4w9WgXcQ", "song_title": "T", "song_added_by": "  Ann\u200b  Lee "}

        api_client.post("/api/download", json=body)

        args = mock_get_instance.return_value.download_manager.queue_download.call_args.args
        assert args[2] == "Ann Lee"

    @pytest.mark.parametrize(
        "picked, choice",
        [
            ({"lyrics_source": "captions"}, {"source": "captions"}),
            (
                {"lyrics_source": "lrclib", "lrclib_id": 7},
                {"source": "lrclib", "lrclib_id": 7},
            ),
        ],
    )
    @patch("pikaraoke.routes.search_api.get_karaoke_instance")
    def test_picked_lyrics_reach_the_download(self, mock_get_instance, api_client, picked, choice):
        body = {"song_url": "dQw4w9WgXcQ", "song_title": "T", "song_added_by": "Tester"}

        resp = api_client.post("/api/download", json={**body, "karaoke": True, **picked})

        assert resp.status_code == 200
        queue_download = mock_get_instance.return_value.download_manager.queue_download
        assert queue_download.call_args.args[-1] == choice

    @pytest.mark.parametrize(
        "picked", [{"lyrics_source": "lrclib"}, {"lrclib_id": 7}, {"lyrics_source": "other"}]
    )
    def test_a_malformed_lyrics_pick_is_refused(self, api_client, picked):
        body = {"song_url": "dQw4w9WgXcQ", "song_title": "T", "song_added_by": "Tester"}

        assert api_client.post("/api/download", json={**body, **picked}).status_code == 422

    @patch("pikaraoke.routes.search_api.search_lrclib")
    def test_lyrics_search_lists_matches(self, mock_search, api_client):
        mock_search.return_value = [
            {
                "id": 7,
                "trackName": "Song",
                "artistName": "A",
                "duration": 200.0,
                "syncedLyrics": "x",
            }
        ]

        resp = api_client.get("/api/search_lyrics?q=song")

        assert resp.get_json() == [{"id": 7, "title": "Song", "artist": "A", "duration": 200.0}]
