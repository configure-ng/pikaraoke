"""Tests for the library's API and the system information."""

from unittest.mock import patch

import psutil
import pytest

from pikaraoke.routes.info import info_bp
from pikaraoke.routes.library_api import library_bp
from tests.conftest import make_route_app


@pytest.fixture
def client():
    app = make_route_app(info_bp, [])
    app.register_blueprint(library_bp)
    return app.test_client()


@pytest.fixture
def k():
    with patch("pikaraoke.routes.library_api.get_karaoke_instance") as get:
        yield get.return_value


def test_the_library_says_how_many_songs_it_has(client, k):
    k.song_manager.songs = ["/a.mp4", "/b.mp4"]

    assert client.get("/api/library_stats").json == {"song_count": 2}


@pytest.mark.parametrize("started, status", [(True, "started"), (False, "already_syncing")])
def test_a_sync_is_started_unless_one_runs(client, k, started, status):
    k.sync_library.return_value = started

    assert client.post("/api/sync_library").json == {"status": status}


def test_system_stats_survive_a_system_that_will_not_say_its_cpu_use(client):
    with patch("pikaraoke.routes.info.psutil.cpu_percent", side_effect=psutil.AccessDenied()):
        stats = client.get("/api/info/stats").json

    assert "unsupported" in stats["cpu"]
    assert "MB free" in stats["memory"] and "GB free" in stats["disk"]
