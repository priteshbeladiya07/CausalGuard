-- CausalGuard database schema (SQLite).
-- Applied once by causalguard.db.init_db; later changes go in db.MIGRATIONS.

CREATE TABLE IF NOT EXISTS users (
    id             INTEGER PRIMARY KEY,
    email          TEXT    NOT NULL UNIQUE COLLATE NOCASE,
    name           TEXT    NOT NULL,
    password_hash  TEXT    NOT NULL,
    role           TEXT    NOT NULL DEFAULT 'member' CHECK (role IN ('member', 'admin')),
    created_at     TEXT    NOT NULL,
    last_login_at  TEXT
);

-- A saved run of one of the four tools. Anonymous visitors own runs through a
-- random session token until they create an account, at which point the runs
-- are attached to the user.
CREATE TABLE IF NOT EXISTS runs (
    id             INTEGER PRIMARY KEY,
    slug           TEXT    NOT NULL UNIQUE,
    user_id        INTEGER REFERENCES users (id) ON DELETE CASCADE,
    owner_session  TEXT,
    kind           TEXT    NOT NULL CHECK (kind IN ('simulation', 'benchmark', 'sensitivity', 'real_log')),
    title          TEXT    NOT NULL,
    notes          TEXT    NOT NULL DEFAULT '',
    config_json    TEXT    NOT NULL,
    summary_json   TEXT    NOT NULL,
    result_json    TEXT    NOT NULL,
    is_public      INTEGER NOT NULL DEFAULT 0 CHECK (is_public IN (0, 1)),
    elapsed_ms     INTEGER,
    created_at     TEXT    NOT NULL,
    updated_at     TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_user ON runs (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs (owner_session, created_at DESC);

-- Background work. Progress is written here so any worker process can report it.
CREATE TABLE IF NOT EXISTS jobs (
    id                TEXT    PRIMARY KEY,
    user_id           INTEGER REFERENCES users (id) ON DELETE CASCADE,
    owner_session     TEXT,
    kind              TEXT    NOT NULL,
    title             TEXT    NOT NULL,
    config_json       TEXT    NOT NULL,
    status            TEXT    NOT NULL DEFAULT 'queued'
                      CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    progress          REAL    NOT NULL DEFAULT 0,
    stage             TEXT,
    message           TEXT,
    error             TEXT,
    run_slug          TEXT,
    cancel_requested  INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT    NOT NULL,
    started_at        TEXT,
    finished_at       TEXT,
    heartbeat_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status);

-- Uploaded logs, parsed into the shared contract and stored as .npz files.
CREATE TABLE IF NOT EXISTS datasets (
    id                 INTEGER PRIMARY KEY,
    slug               TEXT    NOT NULL UNIQUE,
    user_id            INTEGER REFERENCES users (id) ON DELETE CASCADE,
    name               TEXT    NOT NULL,
    original_filename  TEXT,
    campaign           TEXT    NOT NULL DEFAULT '',
    policy             TEXT    NOT NULL DEFAULT '',
    is_demo            INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0, 1)),
    storage_name       TEXT    NOT NULL,
    stats_json         TEXT    NOT NULL,
    size_bytes         INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_datasets_user ON datasets (user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS contact_messages (
    id            INTEGER PRIMARY KEY,
    name          TEXT    NOT NULL,
    email         TEXT    NOT NULL,
    organization  TEXT    NOT NULL DEFAULT '',
    topic         TEXT    NOT NULL,
    message       TEXT    NOT NULL,
    status        TEXT    NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'read', 'archived')),
    user_id       INTEGER REFERENCES users (id) ON DELETE SET NULL,
    created_at    TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_status ON contact_messages (status, created_at DESC);
