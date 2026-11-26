"""SQLite storage for the nvidb job queue.

This file *is* the coordination channel. Several unrelated processes open the
same database concurrently, so every mutation runs inside an explicit
`BEGIN IMMEDIATE` transaction and the connection is opened in WAL mode with a
generous busy timeout. Readers never block writers and a writer that loses the
race retries instead of failing.
"""
from __future__ import annotations

import json
import os
import random
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .. import config
from .model import TERMINAL_JOB_STATES, GpuState, Job, Lane, Node, join_ids, utcnow

SCHEMA_VERSION = 2
DEFAULT_BUSY_TIMEOUT_MS = 15000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS nodes (
    name       TEXT PRIMARY KEY,
    hostname   TEXT,
    port       INTEGER DEFAULT 22,
    username   TEXT,
    state      TEXT NOT NULL DEFAULT 'unknown',
    enabled    INTEGER NOT NULL DEFAULT 1,
    ignored    INTEGER NOT NULL DEFAULT 0,
    last_seen  TEXT,
    last_error TEXT,
    gpu_count  INTEGER DEFAULT 0,
    probed_at  TEXT,
    -- Position in config.yml's server list, so every listing shows nodes in
    -- the same order as the monitor TUI instead of alphabetically.
    sort_order INTEGER
);

CREATE TABLE IF NOT EXISTS gpus (
    node            TEXT NOT NULL,
    gpu_index       INTEGER NOT NULL,
    name            TEXT,
    mem_total_mb    INTEGER DEFAULT 0,
    mem_used_mb     INTEGER DEFAULT 0,
    util_percent    INTEGER,
    mem_util_percent INTEGER,
    temperature_c   INTEGER,
    external_mem_mb INTEGER DEFAULT 0,
    external_procs  INTEGER DEFAULT 0,
    queue_mem_mb    INTEGER DEFAULT 0,
    reserved_mb     INTEGER DEFAULT 0,
    queue_jobs      INTEGER DEFAULT 0,
    attribution     TEXT DEFAULT 'processes',
    processes_json  TEXT,
    updated_at      TEXT,
    PRIMARY KEY (node, gpu_index)
);

CREATE TABLE IF NOT EXISTS jobs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT,
    command         TEXT NOT NULL,
    workdir         TEXT,
    env             TEXT,
    state           TEXT NOT NULL DEFAULT 'pending',
    priority        INTEGER NOT NULL DEFAULT 0,
    gpus            INTEGER NOT NULL DEFAULT 1,
    vram_mb         INTEGER NOT NULL DEFAULT 0,
    node_constraint TEXT,
    -- Physical GPU indices on `node_constraint` the job must run on, in
    -- the order they become CUDA_VISIBLE_DEVICES. NULL lets the scheduler
    -- choose the cards.
    gpu_constraint  TEXT,
    depends_on      TEXT,
    -- Dependencies that only have to finish, whatever they finished as.
    depends_any     TEXT,
    max_runtime_s   INTEGER,
    submitter       TEXT,
    tags            TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    started_at      TEXT,
    finished_at     TEXT,
    node            TEXT,
    gpu_ids         TEXT,
    -- The serial queue this job belongs to, and its place in it.
    lane            TEXT,
    lane_seq        INTEGER,
    -- The named GPU pool this job may run anywhere in. Resolved against the
    -- configuration at each placement, so the job never records its members.
    pool            TEXT,
    remote_pid      INTEGER,
    remote_pgid     INTEGER,
    run_dir         TEXT,
    exit_code       INTEGER,
    attempt         INTEGER NOT NULL DEFAULT 0,
    max_retries     INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    heartbeat_at    TEXT,
    gpu_mem_mb      INTEGER,
    result          TEXT,
    -- `notes` is what a person or a client says about the job; `progress` is
    -- what the job says about itself. Keeping them apart means a job's own
    -- status line can never overwrite a human's annotation.
    notes           TEXT,
    progress        TEXT,
    progress_at     TEXT,
    -- Set while a dependency that ended badly parks this job. It stays pending
    -- and keeps its place; a person decides whether to release or drop it.
    held_reason     TEXT,
    -- The node whose agent spool holds this pending attempt, and the digest
    -- of the script it was given. Set before the spool is written, so an
    -- edit knows the node may already have the attempt.
    synced_node     TEXT,
    script_sha256   TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_state ON jobs(state);
CREATE INDEX IF NOT EXISTS idx_jobs_node ON jobs(node);

-- One serial queue, normally one GPU. A lane holds the answer to "what does
-- this card run next", which priorities and dependency chains could only
-- imply. Rows are created on demand and outlive the jobs that filled them.
CREATE TABLE IF NOT EXISTS lanes (
    name        TEXT PRIMARY KEY,
    node        TEXT NOT NULL,
    gpu_ids     TEXT NOT NULL DEFAULT '',
    paused      INTEGER NOT NULL DEFAULT 0,
    concurrency INTEGER NOT NULL DEFAULT 1,
    -- Whether this lane's jobs are started by a resident runner on the node
    -- rather than by whichever client happens to run a scheduler pass.
    runner      INTEGER NOT NULL DEFAULT 1,
    -- The runner's last published state, and when it was read. Cached so the
    -- UIs can say what a lane is doing without a round trip of their own.
    runner_state TEXT,
    runner_seen_at TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lanes_node ON lanes(node);

CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    kind    TEXT NOT NULL,
    job_id  INTEGER,
    node    TEXT,
    message TEXT,
    data    TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_job ON events(job_id);

CREATE TABLE IF NOT EXISTS locks (
    name        TEXT PRIMARY KEY,
    owner       TEXT,
    acquired_at TEXT,
    expires_at  TEXT
);

-- Something went wrong on a node and a person should know. Alerts outlive the
-- process that noticed them: whichever client happens to run the scheduler pass
-- records the alert, and it stays until someone acknowledges it.
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    kind            TEXT NOT NULL,
    severity        TEXT NOT NULL DEFAULT 'error',
    job_id          INTEGER,
    node            TEXT,
    title           TEXT NOT NULL,
    detail          TEXT,
    acknowledged_at TEXT,
    notified_at     TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_open ON alerts(acknowledged_at);

-- A job's record was closed without proof its remote process died: cancelled or
-- timed out while the node was unreachable. The pid is kept here rather than on
-- the job row because it has to outlive both `job requeue` (which clears the
-- placement) and `job purge` (which deletes the row entirely) - otherwise the
-- process keeps its GPU with nothing left that knows about it.
CREATE TABLE IF NOT EXISTS orphans (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     INTEGER,
    node       TEXT NOT NULL,
    run_dir    TEXT,
    pid        INTEGER,
    pgid       INTEGER,
    reason     TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orphans_node ON orphans(node);
"""

_local = threading.local()


def default_db_path() -> Path:
    """Queue database path, overridable with NVIDB_QUEUE_DB for tests/sandboxes."""
    override = os.environ.get("NVIDB_QUEUE_DB")
    if override:
        return Path(override).expanduser()
    return Path(config.WORKING_DIR).expanduser() / "queue.db"


def connection_path(conn: sqlite3.Connection) -> str:
    """The file a connection is actually attached to.

    Reads that say which database they came from have to ask the connection:
    a caller may have opened one explicitly with `--db-path`, in which case the
    default location is the wrong answer.
    """
    # Row 0 of the list is always the main database.
    return str(conn.execute("PRAGMA database_list").fetchone()["file"])


def _retry_while_locked(action, *, attempts: int = 60, delay: float = 0.05):
    """Run `action`, retrying while SQLite reports the database as locked.

    The busy timeout covers ordinary statements, but not all of them: SQLite
    refuses `PRAGMA journal_mode=WAL` immediately rather than consulting the
    busy handler. Several clients opening a brand-new queue at the same moment
    therefore all try to convert the journal and every loser fails outright -
    which is exactly the moment this queue is designed for, since a burst of
    independent agent sessions is how it gets used.
    """
    for attempt in range(attempts):
        try:
            return action()
        except sqlite3.OperationalError as error:
            if "locked" not in str(error) and "busy" not in str(error):
                raise
            if attempt == attempts - 1:
                raise
            # Jittered, so a herd of clients does not retry in lockstep.
            time.sleep(delay * (1 + random.random()))


def open_db(path=None) -> sqlite3.Connection:
    """Open (and if needed create) the queue database."""
    db_path = Path(path or default_db_path()).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        timeout=DEFAULT_BUSY_TIMEOUT_MS / 1000.0,
        isolation_level=None,  # explicit transactions only
    )
    conn.row_factory = sqlite3.Row
    _retry_while_locked(lambda: conn.execute("PRAGMA journal_mode=WAL"))
    conn.execute("PRAGMA synchronous=NORMAL")
    _retry_while_locked(lambda: init_schema(conn))
    return conn


# Columns added after a table first shipped. `CREATE TABLE IF NOT EXISTS` will
# not add them to a database that already exists, so they are applied here.
_ADDED_COLUMNS = {
    "nodes": {
        "ignored": "INTEGER NOT NULL DEFAULT 0",
        "sort_order": "INTEGER",
    },
    "gpus": {
        "attribution": "TEXT DEFAULT 'processes'",
        "mem_util_percent": "INTEGER",
        "queue_mem_mb": "INTEGER DEFAULT 0",
        "processes_json": "TEXT",
    },
    "jobs": {
        "notes": "TEXT",
        "progress": "TEXT",
        "progress_at": "TEXT",
        "depends_any": "TEXT",
        "held_reason": "TEXT",
        "lane": "TEXT",
        "lane_seq": "INTEGER",
        "overdue_at": "TEXT",
        "allocation_mode": "TEXT",
        "pool": "TEXT",
        "gpu_constraint": "TEXT",
        "synced_node": "TEXT",
        "script_sha256": "TEXT",
    },
    "lanes": {
        "runner": "INTEGER NOT NULL DEFAULT 1",
        "runner_state": "TEXT",
        "runner_seen_at": "TEXT",
    },
}


# Indexes over columns that were added after their table first shipped. These
# cannot live in `_SCHEMA`: it runs before the columns are added, so on an
# existing database the index would name a column that is not there yet.
_ADDED_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_jobs_lane ON jobs(lane, lane_seq)",
)


def init_schema(conn: sqlite3.Connection) -> None:
    """Create tables when missing, add new columns, and stamp the version."""
    # executescript() commits whatever is open before it runs, so it must stay
    # outside the transaction helper.
    conn.executescript(_SCHEMA)
    for table, columns in _ADDED_COLUMNS.items():
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table})")
        }
        for name, definition in columns.items():
            if name in existing:
                continue
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
            except sqlite3.OperationalError as error:
                # Another client added the column between the read above and
                # this write. Its work is ours; anything else is a real fault.
                if "duplicate column" not in str(error).lower():
                    raise
    for statement in _ADDED_INDEXES:
        conn.execute(statement)
    with transaction(conn):
        # Created once, by whichever client opens the database first; OR
        # IGNORE makes a concurrent first open keep a single identity.
        conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES('queue_id', ?)",
            (secrets.token_hex(6),),
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES('node_layout', ?)",
            (_initial_node_layout(conn),),
        )
        conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES('lane_runners', ?)",
            (_initial_lane_runners(conn),),
        )
    set_meta(conn, "schema_version", SCHEMA_VERSION)


def _initial_lane_runners(conn: sqlite3.Connection) -> str:
    """`legacy` when this queue may have lane runners on its nodes from
    before node agents, `none` for a queue created since.

    Only a queue that existed before can have them, or older processes still
    ticking it that would start them; its nodes are checked once each.
    """
    if conn.execute("SELECT 1 FROM lanes LIMIT 1").fetchone():
        return "legacy"
    return "legacy" if _initial_node_layout(conn) == "flat" else "none"


def _initial_node_layout(conn: sqlite3.Connection) -> str:
    """Where a queue keeps its files on its nodes, decided once and kept.

    A queue that has ever launched a job keeps the flat layout it has always
    used: processes still running an older nvidb tick the same database and
    know only that layout, and one of them looking for a lane's runner in the
    old place would start a second runner on the same card. Only a queue with
    no history moves into a directory of its own on every node.
    """
    if conn.execute("SELECT 1 FROM jobs LIMIT 1").fetchone():
        return "flat"
    try:
        launched = conn.execute(
            "SELECT 1 FROM sqlite_sequence WHERE name = 'jobs' AND seq > 0"
        ).fetchone()
    except sqlite3.OperationalError:  # no AUTOINCREMENT row was ever written
        launched = None
    return "flat" if launched else "queue"


@contextmanager
def transaction(conn: sqlite3.Connection):
    """Run a block inside `BEGIN IMMEDIATE`, so writers serialize cleanly.

    Nesting is tracked per connection and per thread: an inner `with` block
    joins the transaction the outermost caller already owns, which lets the
    scheduler compose the small single-purpose helpers below into one atomic
    step without any of them knowing about the others.
    """
    depths = getattr(_local, "depths", None)
    if depths is None:
        depths = _local.depths = {}
    key = id(conn)

    if depths.get(key):
        depths[key] += 1
        try:
            yield conn
        finally:
            depths[key] -= 1
        return

    conn.execute("BEGIN IMMEDIATE")
    depths[key] = 1
    try:
        yield conn
    except BaseException:
        # KeyboardInterrupt too: an interrupted block that kept its transaction
        # open would swallow every later write on this connection, including
        # the lease release that runs on the way out.
        depths[key] = 0
        conn.execute("ROLLBACK")
        raise
    else:
        depths[key] = 0
        conn.execute("COMMIT")


# --- meta ------------------------------------------------------------------

def get_meta(conn: sqlite3.Connection, key: str):
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def queue_id(conn: sqlite3.Connection) -> str:
    """This queue's stable identity, recorded on every node it launches on.

    Job ids are only unique within one database, and several machines may
    each run their own queue on the same nodes. A copy of the database is the
    same queue and keeps the identity.
    """
    return str(get_meta(conn, "queue_id"))


def node_layout(conn: sqlite3.Connection) -> str:
    """`flat` or `queue`: see `records.queue_root`."""
    return str(get_meta(conn, "node_layout") or "flat")


def set_meta(conn: sqlite3.Connection, key: str, value) -> None:
    with transaction(conn):
        conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, str(value)),
        )


def delete_meta(conn: sqlite3.Connection, key: str) -> None:
    with transaction(conn):
        conn.execute("DELETE FROM meta WHERE key = ?", (key,))


# --- locks -----------------------------------------------------------------

def acquire_lock(conn: sqlite3.Connection, name: str, owner: str, ttl_seconds: int) -> bool:
    """Take a lease-style lock, stealing it only once the holder's TTL expired.

    A crashed client cannot wedge the queue: its lease simply ages out.
    """
    now = datetime.now(timezone.utc)
    expires = (now + timedelta(seconds=ttl_seconds)).isoformat(timespec="seconds")
    now_text = now.isoformat(timespec="seconds")
    with transaction(conn):
        row = conn.execute("SELECT * FROM locks WHERE name = ?", (name,)).fetchone()
        if row is not None and row["owner"] and row["owner"] != owner:
            if (row["expires_at"] or "") > now_text:
                return False
        conn.execute(
            "INSERT INTO locks(name, owner, acquired_at, expires_at) VALUES(?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET owner=excluded.owner, "
            "acquired_at=excluded.acquired_at, expires_at=excluded.expires_at",
            (name, owner, now_text, expires),
        )
        return True


def release_lock(conn: sqlite3.Connection, name: str, owner: str) -> None:
    with transaction(conn):
        conn.execute(
            "UPDATE locks SET owner=NULL, expires_at=NULL WHERE name = ? AND owner = ?",
            (name, owner),
        )


def lock_holder(conn: sqlite3.Connection, name: str) -> Optional[sqlite3.Row]:
    return conn.execute("SELECT * FROM locks WHERE name = ?", (name,)).fetchone()


# --- events ----------------------------------------------------------------

def add_event(
    conn: sqlite3.Connection,
    kind: str,
    *,
    job_id: Optional[int] = None,
    node: Optional[str] = None,
    message: Optional[str] = None,
    data: Optional[dict] = None,
) -> int:
    with transaction(conn):
        cursor = conn.execute(
            "INSERT INTO events(ts, kind, job_id, node, message, data) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (
                utcnow(),
                kind,
                job_id,
                node,
                message,
                json.dumps(data, ensure_ascii=False) if data else None,
            ),
        )
        return int(cursor.lastrowid)


def list_events(
    conn: sqlite3.Connection,
    *,
    since_id: Optional[int] = None,
    job_id: Optional[int] = None,
    limit: int = 100,
) -> List[dict]:
    clauses = []
    params: List[Any] = []
    if since_id is not None:
        clauses.append("id > ?")
        params.append(int(since_id))
    if job_id is not None:
        clauses.append("job_id = ?")
        params.append(int(job_id))
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    # Paging forward from a cursor must return the *oldest* unseen rows: a
    # client that catches up with `--since <last id>` would otherwise jump to
    # the newest few and silently skip everything in between. Without a cursor
    # the newest rows are the interesting ones, but callers want them
    # oldest-first either way.
    order = "ASC" if since_id is not None else "DESC"
    rows = conn.execute(
        f"SELECT * FROM events {where} ORDER BY id {order} LIMIT ?",
        (*params, int(limit)),
    ).fetchall()
    if since_id is None:
        rows.reverse()
    out = []
    for row in rows:
        item = dict(row)
        if item.get("data"):
            item["data"] = json.loads(item["data"])
        out.append(item)
    return out


# --- alerts ----------------------------------------------------------------

def add_alert(
    conn: sqlite3.Connection,
    kind: str,
    title: str,
    *,
    severity: str = "error",
    job_id: Optional[int] = None,
    node: Optional[str] = None,
    detail: Optional[str] = None,
) -> int:
    with transaction(conn):
        cursor = conn.execute(
            "INSERT INTO alerts(ts, kind, severity, job_id, node, title, detail) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (utcnow(), kind, severity, job_id, node, title, detail),
        )
        return int(cursor.lastrowid)


def list_alerts(
    conn: sqlite3.Connection,
    *,
    open_only: bool = True,
    limit: int = 100,
) -> List[dict]:
    where = "WHERE acknowledged_at IS NULL" if open_only else ""
    rows = conn.execute(
        f"SELECT * FROM alerts {where} ORDER BY id DESC LIMIT ?", (int(limit),)
    ).fetchall()
    return [dict(row) for row in reversed(rows)]


def open_alert_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute(
        "SELECT COUNT(*) AS n FROM alerts WHERE acknowledged_at IS NULL"
    ).fetchone()["n"])


def acknowledge_alerts(
    conn: sqlite3.Connection,
    ids: Optional[Sequence[int]] = None,
    *,
    all_open: bool = False,
) -> int:
    now = utcnow()
    with transaction(conn):
        if all_open:
            cursor = conn.execute(
                "UPDATE alerts SET acknowledged_at = ? WHERE acknowledged_at IS NULL",
                (now,),
            )
        elif ids:
            placeholders = ", ".join("?" for _ in ids)
            cursor = conn.execute(
                f"UPDATE alerts SET acknowledged_at = ? WHERE acknowledged_at IS NULL "
                f"AND id IN ({placeholders})",
                (now, *[int(i) for i in ids]),
            )
        else:
            return 0
        return int(cursor.rowcount)


def resolve_job_alerts(conn: sqlite3.Connection, job_id: int, kind: str) -> None:
    """Resolve only the obsolete alert, leaving unrelated warnings open."""
    with transaction(conn):
        conn.execute(
            "UPDATE alerts SET acknowledged_at = ? WHERE job_id = ? "
            "AND kind = ? AND acknowledged_at IS NULL",
            (utcnow(), job_id, kind),
        )


def undelivered_alerts(conn: sqlite3.Connection, limit: int = 50) -> List[dict]:
    """Alerts nobody has pushed to a notification channel yet."""
    rows = conn.execute(
        "SELECT * FROM alerts WHERE notified_at IS NULL ORDER BY id LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [dict(row) for row in rows]


def mark_alerts_delivered(conn: sqlite3.Connection, ids: Sequence[int]) -> None:
    if not ids:
        return
    placeholders = ", ".join("?" for _ in ids)
    with transaction(conn):
        conn.execute(
            f"UPDATE alerts SET notified_at = ? WHERE id IN ({placeholders})",
            (utcnow(), *[int(i) for i in ids]),
        )


def upsert_node(
    conn: sqlite3.Connection,
    name: str,
    *,
    hostname: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    sort_order: Optional[int] = None,
) -> None:
    """Register a node from config.yml without disturbing its runtime state.

    `sort_order` is the node's position in the config's server list; None
    leaves any stored position alone.
    """
    with transaction(conn):
        conn.execute(
            "INSERT INTO nodes(name, hostname, port, username, sort_order) "
            "VALUES(?, ?, ?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET hostname=excluded.hostname, "
            "port=excluded.port, username=excluded.username, "
            "sort_order=COALESCE(excluded.sort_order, nodes.sort_order)",
            (name, hostname, port or 22, username, sort_order),
        )


def set_node_state(
    conn: sqlite3.Connection,
    name: str,
    state: str,
    *,
    error: Optional[str] = None,
    gpu_count: Optional[int] = None,
) -> Optional[str]:
    """Update a node's reachability and return the state it had before."""
    with transaction(conn):
        row = conn.execute("SELECT state FROM nodes WHERE name = ?", (name,)).fetchone()
        previous = row["state"] if row else None
        now = utcnow()
        fields = ["state = ?", "probed_at = ?", "last_error = ?"]
        params: List[Any] = [state, now, error]
        if state == "up":
            fields.append("last_seen = ?")
            params.append(now)
        if gpu_count is not None:
            fields.append("gpu_count = ?")
            params.append(int(gpu_count))
        params.append(name)
        conn.execute(f"UPDATE nodes SET {', '.join(fields)} WHERE name = ?", params)
        return previous


def set_node_enabled(conn: sqlite3.Connection, name: str, enabled: bool) -> None:
    """Drain or resume a node.

    Only `enabled` moves: `state` means reachability, and a drained node is
    still probed so its running jobs can be seen to finish. Writing 'drain' into
    `state` here would also fake a state change, making the next probe look like
    the node had just come back online.
    """
    with transaction(conn):
        conn.execute(
            "UPDATE nodes SET enabled = ? WHERE name = ?",
            (1 if enabled else 0, name),
        )


def set_node_ignored(conn: sqlite3.Connection, name: str, ignored: bool) -> None:
    """Hide a node from normal views and suspend all contact with it.

    This is deliberately separate from draining. A drained node keeps being
    probed so work already running there can finish; an ignored node is treated
    as administratively absent until it is explicitly unignored.
    """
    with transaction(conn):
        conn.execute(
            "UPDATE nodes SET ignored = ? WHERE name = ?",
            (1 if ignored else 0, name),
        )


def replace_node_gpus(conn: sqlite3.Connection, node: str, gpus: Sequence[dict]) -> None:
    """Overwrite the cached GPU rows for one node."""
    now = utcnow()
    with transaction(conn):
        conn.execute("DELETE FROM gpus WHERE node = ?", (node,))
        conn.executemany(
            "INSERT INTO gpus(node, gpu_index, name, mem_total_mb, mem_used_mb, "
            "util_percent, mem_util_percent, temperature_c, external_mem_mb, "
            "external_procs, queue_mem_mb, reserved_mb, queue_jobs, attribution, "
            "processes_json, updated_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    node,
                    gpu["index"],
                    gpu["name"],
                    gpu["mem_total_mb"],
                    gpu["mem_used_mb"],
                    gpu.get("util_percent"),
                    gpu.get("mem_util_percent"),
                    gpu.get("temperature_c"),
                    gpu["external_mem_mb"],
                    gpu["external_procs"],
                    gpu["queue_mem_mb"],
                    gpu["reserved_mb"],
                    gpu["queue_jobs"],
                    gpu["attribution"],
                    json.dumps(gpu["processes"], ensure_ascii=False),
                    now,
                )
                for gpu in gpus
            ],
        )


# Nodes everywhere list in the order config.yml declares them, matching the
# monitor TUI; nodes no config mentions (dropped, or made by hand) go last.
_NODE_ORDER = "ORDER BY sort_order IS NULL, sort_order, name"


def get_nodes(
    conn: sqlite3.Connection,
    *,
    with_gpus: bool = True,
    include_ignored: bool = True,
) -> List[Node]:
    where = "" if include_ignored else "WHERE ignored = 0"
    nodes = [Node.from_row(row) for row in conn.execute(
        f"SELECT * FROM nodes {where} {_NODE_ORDER}"
    ).fetchall()]
    if with_gpus:
        by_name = {node.name: node for node in nodes}
        for row in conn.execute("SELECT * FROM gpus ORDER BY node, gpu_index"):
            node = by_name.get(row["node"])
            if node is not None:
                node.gpus.append(GpuState.from_row(row))
    return nodes


def get_node(conn: sqlite3.Connection, name: str) -> Optional[Node]:
    row = conn.execute("SELECT * FROM nodes WHERE name = ?", (name,)).fetchone()
    if row is None:
        return None
    node = Node.from_row(row)
    node.gpus = [
        GpuState.from_row(gpu)
        for gpu in conn.execute(
            "SELECT * FROM gpus WHERE node = ? ORDER BY gpu_index", (name,)
        )
    ]
    return node


def resolve_node_name(conn: sqlite3.Connection, query: str) -> Optional[str]:
    """Match a node by exact name, then case-insensitively, then by substring.

    Lets a client say `--node lab2` instead of `lab2.example.org`.
    """
    return _resolve_name(conn, "nodes", query)


def _resolve_name(conn: sqlite3.Connection, table: str, query: str) -> Optional[str]:
    if not query:
        return None
    names = [row["name"] for row in conn.execute(f"SELECT name FROM {table} ORDER BY name")]
    if query in names:
        return query
    lowered = query.lower()
    exact = [name for name in names if name.lower() == lowered]
    if len(exact) == 1:
        return exact[0]
    partial = [name for name in names if lowered in name.lower()]
    if len(partial) == 1:
        return partial[0]
    return None


# --- lanes -----------------------------------------------------------------

# The gap left between neighbouring jobs when a lane is renumbered. Wide enough
# that a reorder is a handful of writes rather than a rewrite of the lane.
LANE_STEP = 1000


def ensure_lane(
    conn: sqlite3.Connection,
    name: str,
    *,
    node: str,
    gpu_ids: Sequence[int],
) -> None:
    """Register a lane if it is new, leaving an existing one's settings alone.

    Called for every schedulable GPU on every refresh, so it must never
    overwrite a lane a person has paused or reconfigured.
    """
    now = utcnow()
    with transaction(conn):
        conn.execute(
            "INSERT INTO lanes(name, node, gpu_ids, created_at, updated_at) "
            "VALUES(?, ?, ?, ?, ?) ON CONFLICT(name) DO NOTHING",
            (name, node, join_ids(gpu_ids), now, now),
        )


def get_lane(conn: sqlite3.Connection, name: str) -> Optional[Lane]:
    row = conn.execute("SELECT * FROM lanes WHERE name = ?", (name,)).fetchone()
    return Lane.from_row(row) if row else None


def get_lanes(conn: sqlite3.Connection, node: Optional[str] = None) -> List[Lane]:
    """All lanes, grouped by node in config.yml order, then by GPU index.

    Sorted in Python rather than SQL because the GPU part of a lane name is
    numeric: "box:10" belongs after "box:2", not before it.
    """
    where, params = ("WHERE node = ?", (node,)) if node else ("", ())
    rows = conn.execute(f"SELECT * FROM lanes {where}", params)
    lanes = [Lane.from_row(row) for row in rows]
    positions = {
        row["name"]: index
        for index, row in enumerate(
            conn.execute(f"SELECT name FROM nodes {_NODE_ORDER}")
        )
    }
    lanes.sort(
        key=lambda lane: (
            positions.get(lane.node, len(positions)),
            lane.gpu_ids,
            lane.name,
        )
    )
    return lanes


def update_lane(conn: sqlite3.Connection, name: str, **fields) -> None:
    if not fields:
        return
    for flag in ("paused", "runner"):
        if flag in fields:
            fields[flag] = 1 if fields[flag] else 0
    if fields.get("runner_state") is not None:
        fields["runner_state"] = json.dumps(fields["runner_state"], ensure_ascii=False)
    fields["updated_at"] = utcnow()
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with transaction(conn):
        conn.execute(
            f"UPDATE lanes SET {assignments} WHERE name = ?",
            (*fields.values(), name),
        )


def resolve_lane_name(conn: sqlite3.Connection, query: str) -> Optional[str]:
    """Match a lane by exact name, then case-insensitively, then by substring.

    Lets a person say `lane lab1` instead of `lab1.example.org:0` when only one
    lane could be meant.
    """
    return _resolve_name(conn, "lanes", query)


def lane_jobs(
    conn: sqlite3.Connection, lane: str, *, states: Optional[Iterable[str]] = None
) -> List[Job]:
    """A lane's jobs in the order it will run them.

    `lane_seq` is the schedule, so it orders the result; the id only breaks
    ties between rows that were never given distinct places.
    """
    states = list(states) if states else ["pending", "running"]
    placeholders = ", ".join("?" for _ in states)
    return _select_jobs(
        conn,
        f"SELECT * FROM jobs WHERE lane = ? AND state IN ({placeholders}) "
        "ORDER BY lane_seq IS NULL, lane_seq ASC, id ASC",
        (lane, *states),
    )


def next_lane_seq(conn: sqlite3.Connection, lane: str) -> int:
    """The place at the end of a lane, past everything already queued there.

    Terminal jobs count: reusing a finished job's slot would silently put a new
    submission ahead of work that is already waiting.
    """
    top = conn.execute(
        "SELECT MAX(lane_seq) AS top FROM jobs WHERE lane = ?", (lane,)
    ).fetchone()["top"]
    return int(top or 0) + LANE_STEP


def renumber_lane(conn: sqlite3.Connection, lane: str, ordered_ids: Sequence[int]) -> None:
    """Write an explicit order over a lane's pending jobs.

    Rewriting all of them costs one small write each and removes every way the
    numbering can run out of room, which matters more here than the writes: a
    reorder that silently failed would be indistinguishable from one that
    worked until the wrong job started.
    """
    with transaction(conn):
        base = int(conn.execute(
            "SELECT MAX(lane_seq) AS top FROM jobs "
            "WHERE lane = ? AND state = 'running'",
            (lane,),
        ).fetchone()["top"] or 0)
        now = utcnow()
        conn.executemany(
            "UPDATE jobs SET lane_seq = ?, updated_at = ? WHERE id = ?",
            [(base + position * LANE_STEP, now, int(job_id))
             for position, job_id in enumerate(ordered_ids, start=1)],
        )


# --- jobs ------------------------------------------------------------------

def insert_job(conn: sqlite3.Connection, **fields) -> int:
    now = utcnow()
    payload = {
        "name": fields.get("name") or "",
        "command": fields["command"],
        "workdir": fields.get("workdir"),
        "env": json.dumps(fields.get("env") or {}, ensure_ascii=False),
        "state": "pending",
        "priority": int(fields.get("priority") or 0),
        "gpus": int(fields.get("gpus", 1)),
        "vram_mb": int(fields.get("vram_mb") or 0),
        "node_constraint": fields.get("node_constraint"),
        "gpu_constraint": join_ids(fields.get("gpu_constraint")) or None,
        "depends_on": join_ids(fields.get("depends_on")) or None,
        "depends_any": join_ids(fields.get("depends_any")) or None,
        "max_runtime_s": fields.get("max_runtime_s"),
        "submitter": fields.get("submitter"),
        "tags": json.dumps(fields.get("tags") or [], ensure_ascii=False),
        "created_at": now,
        "updated_at": now,
        "max_retries": int(fields.get("max_retries") or 0),
        "notes": fields.get("notes") or None,
        "lane": fields.get("lane") or None,
        "lane_seq": fields.get("lane_seq"),
        "pool": fields.get("pool") or None,
    }
    columns = ", ".join(payload)
    placeholders = ", ".join("?" for _ in payload)
    with transaction(conn):
        cursor = conn.execute(
            f"INSERT INTO jobs({columns}) VALUES({placeholders})",
            tuple(payload.values()),
        )
        return int(cursor.lastrowid)


def update_job(conn: sqlite3.Connection, job_id: int, **fields) -> None:
    if not fields:
        return
    if isinstance(fields.get("gpu_ids"), (list, tuple)):
        fields["gpu_ids"] = join_ids(fields["gpu_ids"])
    for key in ("gpu_constraint", "depends_on", "depends_any"):
        if isinstance(fields.get(key), (list, tuple)):
            fields[key] = join_ids(fields[key]) or None
    # Callers pass decoded values; a plain string is a result, not JSON text.
    if fields.get("result") is not None:
        fields["result"] = json.dumps(fields["result"], ensure_ascii=False)
    fields["updated_at"] = utcnow()
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with transaction(conn):
        conn.execute(
            f"UPDATE jobs SET {assignments} WHERE id = ?",
            (*fields.values(), int(job_id)),
        )


def get_job(conn: sqlite3.Connection, job_id: int) -> Optional[Job]:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (int(job_id),)).fetchone()
    return Job.from_row(row) if row else None


def _select_jobs(conn: sqlite3.Connection, sql: str, params: Sequence = ()) -> List[Job]:
    return [Job.from_row(row) for row in conn.execute(sql, params)]


def list_jobs(
    conn: sqlite3.Connection,
    *,
    states: Optional[Iterable[str]] = None,
    node: Optional[str] = None,
    limit: Optional[int] = None,
    newest_first: bool = False,
) -> List[Job]:
    clauses = []
    params: List[Any] = []
    if states:
        states = list(states)
        clauses.append(f"state IN ({', '.join('?' for _ in states)})")
        params.extend(states)
    if node:
        clauses.append("node = ?")
        params.append(node)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order = "DESC" if newest_first else "ASC"
    sql = f"SELECT * FROM jobs {where} ORDER BY id {order}"
    if limit:
        sql += " LIMIT ?"
        params.append(int(limit))
    return _select_jobs(conn, sql, params)


def pending_jobs(conn: sqlite3.Connection) -> List[Job]:
    """Pending jobs in dispatch order: highest priority first, then FIFO."""
    return _select_jobs(
        conn,
        "SELECT * FROM jobs WHERE state = 'pending' ORDER BY priority DESC, id ASC",
    )


def dependents_of(conn: sqlite3.Connection, job_id: int) -> List[Job]:
    """Unfinished jobs that are waiting on this one, either way of waiting.

    Used to say what a cancellation is about to park, before it happens.
    """
    job_id = int(job_id)
    return [
        job for job in _waiting_jobs(conn)
        if job_id in job.depends_on or job_id in job.depends_any
    ]


def _waiting_jobs(conn: sqlite3.Connection) -> List[Job]:
    """Unfinished jobs that wait on at least one other job."""
    return _select_jobs(
        conn,
        "SELECT * FROM jobs WHERE state IN ('pending', 'running') "
        "AND (depends_on IS NOT NULL OR depends_any IS NOT NULL) ORDER BY id",
    )


def held_jobs(conn: sqlite3.Connection) -> List[Job]:
    return _select_jobs(
        conn,
        "SELECT * FROM jobs WHERE state = 'pending' AND held_reason IS NOT NULL "
        "ORDER BY id",
    )


# --- orphaned processes ----------------------------------------------------

def add_orphan(
    conn: sqlite3.Connection,
    *,
    node: str,
    job_id: Optional[int] = None,
    run_dir: Optional[str] = None,
    pid: Optional[int] = None,
    pgid: Optional[int] = None,
    reason: Optional[str] = None,
) -> Optional[int]:
    """Remember a process that must be killed once its node answers again."""
    if not run_dir:
        return None  # the attempt directory is required to identify it safely
    with transaction(conn):
        cursor = conn.execute(
            "INSERT INTO orphans(job_id, node, run_dir, pid, pgid, reason, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (job_id, node, run_dir, int(pid) if pid else None, pgid, reason, utcnow()),
        )
        return int(cursor.lastrowid)


def list_orphans(
    conn: sqlite3.Connection, node: Optional[str] = None
) -> List[Dict[str, Any]]:
    where, params = ("WHERE node = ?", (node,)) if node else ("", ())
    rows = conn.execute(f"SELECT * FROM orphans {where} ORDER BY id", params)
    return [dict(row) for row in rows]


def drop_orphan(conn: sqlite3.Connection, orphan_id: int) -> None:
    with transaction(conn):
        conn.execute("DELETE FROM orphans WHERE id = ?", (int(orphan_id),))


def orphan_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) AS n FROM orphans").fetchone()["n"])


def live_jobs(conn: sqlite3.Connection, node: Optional[str] = None) -> List[Job]:
    """Jobs currently occupying resources (running)."""
    return list_jobs(conn, states=["running"], node=node)


def job_counts(conn: sqlite3.Connection) -> Dict[str, int]:
    rows = conn.execute("SELECT state, COUNT(*) AS n FROM jobs GROUP BY state")
    return {row["state"]: int(row["n"]) for row in rows}


def purge_jobs(
    conn: sqlite3.Connection,
    *,
    states: Optional[Iterable[str]] = None,
) -> int:
    """Delete unreferenced terminal jobs. Active jobs are never removed."""
    states = list(states) if states else sorted(TERMINAL_JOB_STATES)
    states = [state for state in states if state in TERMINAL_JOB_STATES]
    if not states:
        return 0
    clauses = [f"state IN ({', '.join('?' for _ in states)})"]
    params: List[Any] = list(states)
    with transaction(conn):
        # A pending/running job still needs its completed prerequisites to
        # exist so dependency checks remain meaningful. Keep those rows until
        # the dependent itself becomes terminal.
        protected = {
            dep for job in _waiting_jobs(conn)
            for dep in (*job.depends_on, *job.depends_any)
        }
        if protected:
            placeholders = ", ".join("?" for _ in protected)
            clauses.append(f"id NOT IN ({placeholders})")
            params.extend(sorted(protected))
        where = " AND ".join(clauses)
        cursor = conn.execute(f"DELETE FROM jobs WHERE {where}", params)
        return int(cursor.rowcount)
