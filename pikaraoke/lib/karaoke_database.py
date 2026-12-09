"""SQLite database layer for persistent song library storage."""

import os
import sqlite3
import threading

from pikaraoke.lib.get_platform import get_data_directory

# Bump when the schema changes and add a branch to _migrate().
_SCHEMA_VERSION = 7

# Columns added since 1.20.0: (the version that added it, table, column, type).
_MIGRATIONS: tuple[tuple[int, str, str, str], ...] = (
    (2, "songs", "suggested_genre", "TEXT"),
    (2, "songs", "suggested_year", "INTEGER"),
    (2, "songs", "suggested_score", "INTEGER"),
    (2, "songs", "metadata_country", "TEXT"),
    (2, "songs", "musical_key", "TEXT"),
    (2, "songs", "audio_track", "INTEGER"),
    (2, "songs", "audio_channel", "TEXT"),
    (2, "songs", "loudness_lufs", "REAL"),
    (2, "songs", "duration", "INTEGER"),
    (2, "plays", "semitones", "INTEGER DEFAULT 0"),
    # singers is created after this; the reference resolves on write.
    (2, "plays", "singer_id", "INTEGER REFERENCES singers(id)"),
    # The merge tombstone and the reserved avatar path.
    (3, "singers", "merged_into", "INTEGER REFERENCES singers(id) ON DELETE CASCADE"),
    (3, "singers", "avatar_path", "TEXT"),
    (4, "songs", "lyrics", "TEXT"),
    (4, "songs", "lyrics_status", "TEXT"),
    (4, "songs", "lyrics_offset", "REAL DEFAULT 0"),
    (4, "songs", "lyrics_mode", "TEXT"),
    (5, "songs", "original_url", "TEXT"),
    (5, "songs", "chart", "TEXT"),
    (5, "songs", "chart_status", "TEXT"),
    (6, "songs", "processing_status", "TEXT"),
    (7, "songs", "karaoke", "INTEGER NOT NULL DEFAULT 0"),
)

_SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS songs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT UNIQUE NOT NULL,
    youtube_id TEXT,
    format TEXT NOT NULL,
    -- Whole seconds, from the container header; NULL until a file is probed.
    duration INTEGER,
    artist TEXT,
    title TEXT,
    variant TEXT,
    year INTEGER,
    genre TEXT,
    -- Detected from the audio in a future update: "A", "F#m".
    musical_key TEXT,
    -- Which track of a multi-track file is the backing track; NULL for the
    -- file's default.
    audio_track INTEGER,
    -- "left" or "right" when the other side carries the vocals; NULL for stereo.
    audio_channel TEXT,
    -- Measured once, so playback can be levelled without analysing it live.
    loudness_lufs REAL,
    metadata_status TEXT DEFAULT 'pending',
    enrichment_attempts INTEGER DEFAULT 0,
    last_enrichment_attempt TEXT,
    -- Disposable: cleared whenever suggestions are re-run, unlike the durable
    -- year/genre above. suggested_score is the API's 0-100 match confidence.
    suggested_genre TEXT,
    suggested_year INTEGER,
    suggested_score INTEGER,
    -- Storefront the suggestions came from, so a country change re-enriches
    -- only the rows matched against a different one.
    metadata_country TEXT,
    -- Timed lyrics found online, as JSON (see lyrics.py): NULL until looked
    -- up, so lyrics_status says whether a lookup found any.
    lyrics TEXT,
    -- 'found' or 'missing'; NULL until looked up.
    lyrics_status TEXT,
    -- Seconds the lyrics run late (+) or early (-) against this video.
    lyrics_offset REAL DEFAULT 0,
    -- How the TV shows them: 'off', 'on', 'romaji' or 'kana'. NULL is off.
    lyrics_mode TEXT,
    -- The original recording on YouTube that lyrics and the note chart are
    -- timed against; lyrics_offset lines it up with this video.
    original_url TEXT,
    -- The melody as notes to sing, as JSON (see chart.py), in the original's time.
    chart TEXT,
    -- 'found', 'missing' (no original to make it from) or 'failed'; NULL until made.
    chart_status TEXT,
    -- The karaoke pipeline (processing_manager.py): 'ready' (its vocals are
    -- separated out and it plays without them), 'instrumental' (it had no
    -- lead vocals), 'failed' or 'cancelled'; NULL until processed.
    processing_status TEXT,
    -- 1 for a song picked to be made karaoke: only these get lyrics, a note
    -- chart and the pipeline, and play on a plain background. 0 plays as is.
    karaoke INTEGER NOT NULL DEFAULT 0,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_youtube_id ON songs(youtube_id);
CREATE INDEX IF NOT EXISTS idx_artist ON songs(artist);
CREATE INDEX IF NOT EXISTS idx_title ON songs(title);
CREATE INDEX IF NOT EXISTS idx_metadata_status ON songs(metadata_status);

CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT
);

-- Timestamps are stored UTC (CURRENT_TIMESTAMP) and converted to local time on
-- read. Storing UTC keeps ordering correct across a daylight-saving rollback,
-- which local wall-clock times would not.
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid TEXT UNIQUE NOT NULL,
    name TEXT,
    started_at TEXT DEFAULT CURRENT_TIMESTAMP,
    ended_at TEXT
);

-- NOCASE so "Mike" and "mike" are one singer.
CREATE TABLE IF NOT EXISTS singers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    -- Optional name-lock hash, NULL until a singer protects their name; unused yet.
    secret_hash TEXT,
    -- A tombstone: the surviving singer's id once an admin merges this name
    -- away, NULL on a live singer. Kept rather than deleted so a device still on
    -- the old name is told to re-name rather than silently re-forking a row.
    -- ON DELETE CASCADE: deleting the survivor sweeps its redirect tombstones,
    -- which point nowhere once it is gone (a device on the old name re-forks).
    merged_into INTEGER REFERENCES singers(id) ON DELETE CASCADE,
    -- Relative path to an uploaded avatar; NULL until set. Reserved here, written
    -- only once avatars land behind the name lock (never on an unprotected name).
    avatar_path TEXT
);

-- Three ways of saying "which song", each for a different job:
--   song_id     the live link, for joining to current metadata. Goes NULL when
--               the song is deleted, and a re-added copy gets a fresh id, so
--               this is only ever a join -- never an identity.
--   youtube_id  the durable identity, a property of the video rather than of
--               the row or the file, so it survives rename, move, delete and
--               re-download. NULL for local rips, which have no such id.
--   song_title  the identity of last resort, and what the log displays. Kept
--               current through renames (PlayHistoryManager subscribes to
--               song_renamed) so a local rip stays one song in the rankings,
--               but never rewritten by a title-tidy toggle, which is a display
--               preference rather than a correction.
-- Reporting keys on COALESCE(youtube_id, song_title) -- see _SONG_KEY.
--
-- ended_at is NULL only while the song is actually playing, so the three states
-- (playing / played through / ended early) live in the row rather than in a
-- manager's memory, and survive a restart.
CREATE TABLE IF NOT EXISTS plays (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    song_id INTEGER,
    youtube_id TEXT,
    song_title TEXT NOT NULL,
    performer TEXT NOT NULL,
    -- Written for every play (record_play resolves the singer, backfill fills
    -- rows from before singers existed); every report joins singers on it.
    singer_id INTEGER,
    -- The shift the singer settled on, not the key the song is in: that is
    -- songs.musical_key. Written when the play ends, because it can change
    -- while the song runs.
    semitones INTEGER DEFAULT 0,
    played_at TEXT DEFAULT CURRENT_TIMESTAMP,
    ended_at TEXT,
    completed INTEGER DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    FOREIGN KEY (song_id) REFERENCES songs(id) ON DELETE SET NULL,
    -- No ON DELETE: a singer with plays cannot be deleted.
    FOREIGN KEY (singer_id) REFERENCES singers(id)
);

-- Composite rather than session_id alone: the play log filters by session and
-- orders by played_at, and one index serving both avoids a sort per page. The
-- leftmost prefix still covers the session_id lookups on its own.
CREATE INDEX IF NOT EXISTS idx_plays_session_played_at ON plays(session_id, played_at);
CREATE INDEX IF NOT EXISTS idx_plays_played_at ON plays(played_at);
-- Performer queries now join singers on singer_id, so nothing reads through a
-- performer index any more. Dropped here rather than merely uncreated, so an
-- upgraded database stops paying to maintain it on every play.
DROP INDEX IF EXISTS idx_plays_performer;
-- Foreign keys are enforced, so SQLite scans for referencing plays on every
-- song delete. Without this, a library sync that drops songs scans the whole
-- plays table once per deleted row.
CREATE INDEX IF NOT EXISTS idx_plays_song ON plays(song_id);
-- Likewise for a singer delete.
CREATE INDEX IF NOT EXISTS idx_plays_singer ON plays(singer_id);

-- One row per (singer, song): what this singer has saved about it. The same
-- three ways of naming a song as plays, for the same reasons -- song_id the
-- live link, youtube_id the durable identity, song_title the label of last
-- resort, kept current through renames (SingerManager subscribes to
-- song_renamed). Either a star or a saved key creates the row.
CREATE TABLE IF NOT EXISTS singer_songs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    singer_id INTEGER NOT NULL,
    song_id INTEGER,
    youtube_id TEXT,
    song_title TEXT NOT NULL,
    -- Starred: the singer marked this a favourite. One preference, not the
    -- row's only reason to exist.
    starred INTEGER NOT NULL DEFAULT 0,
    -- Saved key: the shift this singer wants this song in. NULL = none saved.
    -- Present but unwritten until a pitch UI exists, as plays.singer_id shipped.
    semitones INTEGER,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (singer_id) REFERENCES singers(id) ON DELETE CASCADE,
    FOREIGN KEY (song_id) REFERENCES songs(id) ON DELETE SET NULL
);
-- Identity, not row: a second star on the same song is an upsert, keyed the
-- way _SONG_KEY groups plays so a youtube song is one favourite across its
-- redownloads and a local rip one across renames.
CREATE UNIQUE INDEX IF NOT EXISTS idx_singer_songs_identity
    ON singer_songs(singer_id, COALESCE('y:' || youtube_id, 't:' || LOWER(song_title)));
-- As idx_plays_song: foreign keys are enforced, so a library sync that drops a
-- song would otherwise scan this table once per deleted row.
CREATE INDEX IF NOT EXISTS idx_singer_songs_song ON singer_songs(song_id);

-- Singer-level preferences as key/value, the shape the metadata table already
-- uses for the same open-ended reason. Created here; first written in stage E
-- (a saved language), so nothing reads it yet.
CREATE TABLE IF NOT EXISTS singer_preferences (
    singer_id INTEGER NOT NULL,
    key TEXT NOT NULL,
    value TEXT,
    PRIMARY KEY (singer_id, key),
    FOREIGN KEY (singer_id) REFERENCES singers(id) ON DELETE CASCADE
);
"""


class KaraokeDatabase:
    """Persistent song library backed by SQLite.

    Pure data layer with no filesystem operations. All paths are stored as
    native OS strings (str(path), never as_posix()).
    """

    def __init__(self, db_path: str | None = None) -> None:
        if db_path is None:
            db_path = os.path.join(get_data_directory(), "pikaraoke.db")
        self._db_path = db_path
        # All operations (including reads) share a single connection, so the
        # lock is required for thread safety -- Python's sqlite3.Connection is
        # not thread-safe even with check_same_thread=False. WAL mode benefits
        # crash recovery and write performance; Python-level read concurrency
        # would require separate connections per reader.
        self._lock = threading.Lock()
        self._conn = self._connect()
        self._create_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # Per-connection, not persisted in the file, so it cannot live in _SCHEMA.
        # Without it the ON DELETE clauses on `plays` are parsed and ignored.
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _create_schema(self) -> None:
        # user_version 0 is a fresh DB: no table to alter, just run the schema.
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version and version < _SCHEMA_VERSION:
            self._migrate(version)
        self._conn.executescript(_SCHEMA)
        with self._conn:
            # Never a literal: re-stamping the old version would re-run the
            # migration and crash on the next launch.
            self._conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    def _migrate(self, from_version: int) -> None:
        """Add columns to an existing database, preserving its rows.

        The songs table shipped in 1.20.0 as version 1, and CREATE TABLE IF NOT
        EXISTS is a no-op once it exists, so new columns need ALTER TABLE. A
        column already there is skipped: other PiKaraoke builds sharing the
        data directory stamp their own versions, so one can report an old
        version on a table that already has newer columns.
        """
        with self._conn:
            for version, table, column, coltype in _MIGRATIONS:
                # 1.20.0 stamped version 1 before `plays` existed, and a v1
                # database has no singers table: _SCHEMA creates those complete
                # straight after this runs.
                if from_version >= version or not self._table_exists(table):
                    continue
                if column in self._columns(table):
                    continue
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")

    def _columns(self, table: str) -> set[str]:
        return {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}

    def _table_exists(self, name: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
        ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    def get_all_song_paths(self) -> list[str]:
        """Return all song file paths (unsorted; SongList handles sort order)."""
        with self._lock:
            rows = self._conn.execute("SELECT file_path FROM songs").fetchall()
            return [row[0] for row in rows]

    def get_song_count(self) -> int:
        """Return the total number of songs in the library."""
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM songs").fetchone()[0]

    def get_format(self, file_path: str) -> str | None:
        """Return the format string for a song, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT format FROM songs WHERE file_path = ?", (file_path,)
            ).fetchone()
            return row[0] if row else None

    def get_duration(self, file_path: str) -> int | None:
        """Return a song's stored duration in seconds, or None if unset or absent.

        Lets a caller skip the probe for a row already filled, so a downloaded
        song is not re-probed when it is then auto-queued.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT duration FROM songs WHERE file_path = ?", (file_path,)
            ).fetchone()
            return row[0] if row else None

    def get_song_identity(self, file_path: str) -> tuple[int | None, str | None]:
        """Return (song_id, youtube_id) for a path, both None if not found.

        One lookup rather than two: a play records both -- the id as the live
        link to current metadata, the YouTube id as the identity that outlives
        the song being renamed or removed.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT id, youtube_id FROM songs WHERE file_path = ?", (file_path,)
            ).fetchone()
            return (row[0], row[1]) if row else (None, None)

    def get_paths_by_youtube_ids(self, youtube_ids: list[str]) -> dict[str, str]:
        """Map YouTube IDs to local file paths for those already in the library.

        One indexed query per search page rather than one per result.
        """
        if not youtube_ids:
            return {}
        placeholders = ",".join("?" * len(youtube_ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT youtube_id, file_path FROM songs WHERE youtube_id IN ({placeholders})",
                tuple(youtube_ids),
            ).fetchall()
        return {row[0]: row[1] for row in rows}

    # ------------------------------------------------------------------
    # Batch write operations (used by LibraryScanner)
    # ------------------------------------------------------------------

    def insert_songs(self, songs: list[dict]) -> None:
        """Batch-insert song records. Silently ignores duplicate file_paths."""
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO songs (file_path, youtube_id, format)
                VALUES (:file_path, :youtube_id, :format)
                """,
                songs,
            )

    def update_paths(self, moves: list[tuple[str, str]]) -> None:
        """Batch-update file paths for moved songs.

        Args:
            moves: List of (old_path, new_path) tuples.
        """
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE songs SET file_path = ?, updated_at = CURRENT_TIMESTAMP WHERE file_path = ?",
                [(new, old) for old, new in moves],
            )

    def delete_by_paths(self, file_paths: list[str]) -> None:
        """Batch-delete songs by file path."""
        with self._lock, self._conn:
            self._conn.executemany(
                "DELETE FROM songs WHERE file_path = ?",
                [(p,) for p in file_paths],
            )

    def apply_scan_diff(
        self,
        moves: list[tuple[str, str]],
        inserts: list[dict],
        deletes: list[str],
    ) -> None:
        """Apply a complete scan diff atomically in a single transaction."""
        with self._lock, self._conn:
            if moves:
                self._conn.executemany(
                    "UPDATE songs SET file_path = ?, updated_at = CURRENT_TIMESTAMP WHERE file_path = ?",
                    [(new, old) for old, new in moves],
                )
            if inserts:
                self._conn.executemany(
                    """
                    INSERT OR IGNORE INTO songs (file_path, youtube_id, format)
                    VALUES (:file_path, :youtube_id, :format)
                    """,
                    inserts,
                )
            if deletes:
                self._conn.executemany(
                    "DELETE FROM songs WHERE file_path = ?",
                    [(p,) for p in deletes],
                )

    # ------------------------------------------------------------------
    # Single-record write operations (delegate to batch methods)
    # ------------------------------------------------------------------

    def delete_by_path(self, file_path: str) -> None:
        """Delete a single song by file path (UI-triggered delete)."""
        self.delete_by_paths([file_path])

    def update_path(self, old_path: str, new_path: str) -> None:
        """Update a single song's file path (UI-triggered rename)."""
        self.update_paths([(old_path, new_path)])

    def get_lyrics(self, file_path: str) -> dict | None:
        """A song's lyrics row: lyrics (JSON text or None), status, offset, mode,
        and the artist and title metadata enrichment found, if any.

        None if the song is not in the library.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT lyrics, lyrics_status, lyrics_offset, lyrics_mode, artist, title "
                "FROM songs "
                "WHERE file_path = ?",
                (file_path,),
            ).fetchone()
        if row is None:
            return None
        return {
            "lyrics": row[0],
            "status": row[1],
            "offset": row[2] or 0.0,
            "mode": row[3] or "off",
            "artist": row[4],
            "title": row[5],
        }

    def set_lyrics(self, file_path: str, lyrics: str | None, offset: float = 0.0) -> None:
        """Store a lookup's result; None records that no lyrics were found."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET lyrics = ?, lyrics_status = ?, lyrics_offset = ? "
                "WHERE file_path = ?",
                (lyrics, "found" if lyrics else "missing", offset, file_path),
            )

    def forget_lyrics(self, file_path: str) -> None:
        """Clear a lookup's result, so the song is looked up again."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET lyrics = NULL, lyrics_status = NULL WHERE file_path = ?",
                (file_path,),
            )

    def set_lyrics_display(self, file_path: str, mode: str, offset: float) -> None:
        """Remember how this song's lyrics are shown, for the next time it plays."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET lyrics_mode = ?, lyrics_offset = ? WHERE file_path = ?",
                (mode, offset, file_path),
            )

    def set_original(self, file_path: str, url: str, offset: float) -> None:
        """Record the original recording found for a song and how it lines up."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET original_url = ?, lyrics_offset = ? WHERE file_path = ?",
                (url, offset, file_path),
            )

    def get_chart(self, file_path: str) -> dict | None:
        """A song's chart row: chart (JSON text or None), status, original_url, offset.

        None if the song is not in the library.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT chart, chart_status, original_url, lyrics_offset, artist, title "
                "FROM songs WHERE file_path = ?",
                (file_path,),
            ).fetchone()
        if row is None:
            return None
        return {
            "chart": row[0],
            "status": row[1],
            "original_url": row[2],
            "offset": row[3] or 0.0,
            "artist": row[4],
            "title": row[5],
        }

    def set_chart(self, file_path: str, chart: str | None, status: str | None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET chart = ?, chart_status = ? WHERE file_path = ?",
                (chart, status, file_path),
            )

    def forget_chart(self, file_path: str) -> None:
        """Clear a chart, so it is made again."""
        self.set_chart(file_path, None, None)

    def get_karaoke_paths_not_ready(self) -> list[str]:
        """Songs picked to be made karaoke and not yet processed or charted."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT file_path FROM songs WHERE karaoke = 1"
                " AND (chart_status IS NULL OR processing_status IS NULL) ORDER BY file_path"
            ).fetchall()
        return [row[0] for row in rows]

    def is_karaoke(self, file_path: str) -> bool:
        """Whether a song was picked to be made karaoke, rather than played as is."""
        with self._lock:
            row = self._conn.execute(
                "SELECT karaoke FROM songs WHERE file_path = ?", (file_path,)
            ).fetchone()
        return bool(row and row[0])

    def get_karaoke_paths(self) -> set[str]:
        """Every song picked to be made karaoke."""
        with self._lock:
            rows = self._conn.execute("SELECT file_path FROM songs WHERE karaoke = 1").fetchall()
        return {row[0] for row in rows}

    def set_karaoke(self, file_path: str) -> None:
        """Pick a song to be made karaoke."""
        with self._lock, self._conn:
            self._conn.execute("UPDATE songs SET karaoke = 1 WHERE file_path = ?", (file_path,))

    def get_processing_status(self, file_path: str) -> str | None:
        """Where the karaoke pipeline is with a song; None if not yet processed."""
        with self._lock:
            row = self._conn.execute(
                "SELECT processing_status FROM songs WHERE file_path = ?", (file_path,)
            ).fetchone()
        return row[0] if row else None

    def set_processing_status(self, file_path: str, status: str | None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET processing_status = ? WHERE file_path = ?", (status, file_path)
            )

    def set_duration(self, file_path: str, seconds: float) -> None:
        """Store a duration in whole seconds, only if the row has none yet.

        The NULL guard lives here so the several sources that fill a row never
        race each other over the same value. Rounded like file_resolver.
        """
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE songs SET duration = ? WHERE file_path = ? AND duration IS NULL",
                (round(seconds), file_path),
            )

    # ------------------------------------------------------------------
    # Metadata (app-level key-value store)
    # ------------------------------------------------------------------

    def get_metadata(self, key: str) -> str | None:
        """Return the value for a metadata key, or None if not set."""
        with self._lock:
            row = self._conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None

    def set_metadata(self, key: str, value: str) -> None:
        """Set a metadata key-value pair (upsert)."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                (key, value),
            )

    # ------------------------------------------------------------------
    # Generic access (used by PlayHistoryManager for its own tables)
    # ------------------------------------------------------------------
    #
    # The single connection is shared by every thread and is only safe under
    # self._lock, so managers owning tables outside the song library run their
    # SQL through these rather than reaching for self._conn.

    def query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        """Run a read query and return all rows."""
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Run a write statement in a transaction and return its cursor."""
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def check_integrity(self) -> tuple[bool, str]:
        """Run PRAGMA integrity_check. Returns (ok, message)."""
        with self._lock:
            result = self._conn.execute("PRAGMA integrity_check").fetchone()[0]
            return result == "ok", result

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()
