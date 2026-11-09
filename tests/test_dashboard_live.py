"""Regression tests for the web dashboard's live cache and log cache.

Most cover the parts of nvidb.dashboard that run without Dash/plotly
installed (Dash is an optional dependency); the rest skip without Dash.
"""

import contextlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from nvidb import dashboard


def _wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


class _FakePool:
    def __init__(self, server_list):
        self.pool = []
        self.calls = 0
        self._lock = threading.Lock()

    def get_client_gpus_info(self, return_raw=False):
        with self._lock:
            self.calls += 1
        return "", {"_nvidb": {}}


def test_live_cache_resume_and_manual_refresh_fetch_while_paused(monkeypatch):
    monkeypatch.setattr(dashboard, "NVClientPool", _FakePool)
    cache = dashboard.LiveCache(False)
    pool = cache.pool
    try:
        assert _wait_for(lambda: pool.calls >= 1)
        time.sleep(0.2)
        assert pool.calls == 1  # one startup fetch, not two

        cache.configure(interval_seconds=5, enabled=False)
        time.sleep(0.2)
        assert pool.calls == 1  # pausing triggers no fetch

        cache.refresh_now()
        assert _wait_for(lambda: pool.calls == 2)
        time.sleep(0.2)
        assert pool.calls == 2  # a manual refresh while paused fetches once

        cache.refresh_now()
        assert _wait_for(lambda: pool.calls == 3)  # ...and the next one is not swallowed

        cache.configure(interval_seconds=0.25, enabled=True)
        assert _wait_for(lambda: pool.calls >= 5)  # resuming fetches without a click
    finally:
        cache.configure(interval_seconds=5, enabled=False)


def test_a_paused_manual_refresh_reports_when_its_own_fetch_lands(monkeypatch):
    monkeypatch.setattr(dashboard, "NVClientPool", _FakePool)
    cache = dashboard.LiveCache(False)
    pool = cache.pool
    try:
        assert _wait_for(lambda: pool.calls >= 1)
        cache.configure(interval_seconds=5, enabled=False)
        time.sleep(0.1)
        before = cache.snapshot()["last_updated"]

        landed = cache.refresh_now()
        assert landed.wait(timeout=3)
        assert pool.calls == 2
        assert cache.snapshot()["last_updated"] > before
    finally:
        cache.configure(interval_seconds=5, enabled=False)


def test_live_signature_hides_renderer_only_columns():
    table = pd.DataFrame([{"GPU": 0, "util": "5%", "_nvidb_rx_percent": 1.0, "_nvidb_link_max": "Gen4"}])
    cache = SimpleNamespace(
        snapshot=lambda: {"raw": {0: (table, {}), "_nvidb": {}}},
        pool=SimpleNamespace(pool=[SimpleNamespace(description="node")]),
        include_remote=False,
    )
    sig = dashboard._live_signature(cache)
    assert sig["servers"][0]["cols"] == ["GPU", "util"]


def test_logs_cache_drops_expired_entries(monkeypatch):
    monkeypatch.setattr(dashboard, "_logs_cache", {("logs", "db", 1): (time.monotonic() - 60, "old")})
    assert dashboard._cached(("logs", "db", 2), lambda: "new") == "new"
    assert list(dashboard._logs_cache) == [("logs", "db", 2)]


class _FakeFigure:
    def __init__(self, *args, **kwargs):
        self.yaxes = {}

    def add_trace(self, trace):
        pass

    def update_layout(self, **kwargs):
        pass

    def update_xaxes(self, **kwargs):
        pass

    def update_yaxes(self, **kwargs):
        self.yaxes.update(kwargs)


def test_rolling_vram_range_fits_the_largest_gpu(monkeypatch):
    monkeypatch.setattr(dashboard, "go", SimpleNamespace(Figure=_FakeFigure, Scatter=dict), raising=False)
    rows = [
        {"server": "lab1", "gpu": "GPU 0", "util": 10.0, "mem_used_gib": 4.0, "mem_total_gib": 32.0},
        {"server": "lab1", "gpu": "GPU 1", "util": 90.0, "mem_used_gib": 60.0, "mem_total_gib": 72.0},
    ]
    history = [{"ts": datetime(2026, 1, 1), "rows": rows}]
    _util_fig, mem_fig = dashboard._live_history_figs(history, "lab1", dashboard._pal("dark"))
    assert mem_fig.yaxes["range"] == [0, 72.0 * 1.05]


def _make_log_db(path):
    with contextlib.closing(sqlite3.connect(str(path))) as conn, conn:
        conn.execute(
            "CREATE TABLE log_sessions (id INTEGER PRIMARY KEY, start_time TEXT, end_time TEXT, status TEXT, "
            "interval_seconds INTEGER, include_remote INTEGER)"
        )
        conn.execute(
            "CREATE TABLE gpu_logs (id INTEGER PRIMARY KEY, session_id INTEGER, timestamp TEXT, node TEXT, "
            "gpu_id INTEGER, name TEXT, fan_speed TEXT, util_gpu TEXT, util_mem TEXT, temperature TEXT, rx TEXT, "
            "tx TEXT, power TEXT, memory_used TEXT, memory_total TEXT, processes TEXT)"
        )
        conn.execute("INSERT INTO log_sessions VALUES (1, '2026-01-01T00:00:00', NULL, 'running', 5, 0)")


def _append_logs(path, timestamps):
    with contextlib.closing(sqlite3.connect(str(path))) as conn, conn:
        conn.executemany(
            "INSERT INTO gpu_logs (session_id, timestamp, node, gpu_id, name, util_gpu, memory_used, processes) "
            "VALUES (1, ?, 'lab1', 0, 'RTX 3090', '50%', '1000MiB', 'alice(1000M)')",
            [(ts,) for ts in timestamps],
        )


def test_a_logged_session_is_parsed_once_per_window_until_new_rows_land(tmp_path, monkeypatch):
    pytest.importorskip("dash")
    from plotly.utils import PlotlyJSONEncoder

    db = tmp_path / "gpu_log.db"
    _make_log_db(db)
    _append_logs(db, ["2026-01-01T00:00:00", "2026-01-01T00:00:05"])
    # Every render re-reads the rows, as it does once the 5 s TTL lapses.
    monkeypatch.setattr(dashboard, "_LOGS_TTL_SECONDS", 0)
    monkeypatch.setattr(dashboard, "_logs_cache", {})
    monkeypatch.setattr(dashboard, "_parsed_cache", OrderedDict())

    parsed = []
    parse_percent = dashboard._LOG_METRICS["util_gpu"]["parser"]
    monkeypatch.setitem(dashboard._LOG_METRICS["util_gpu"], "parser", lambda v: parsed.append(v) or parse_percent(v))
    shared = []
    time_share = dashboard._user_time_share_df
    monkeypatch.setattr(dashboard, "_user_time_share_df", lambda rows: shared.append(len(rows)) or time_share(rows))

    def render(theme, snapshot_ts=None):
        body = dashboard._render_session_body(db, 1, None, ["util_gpu"], None, snapshot_ts, theme)
        return json.dumps(body, cls=PlotlyJSONEncoder)

    assert "2 snapshots" in render("dark")
    assert (len(parsed), shared) == (2, [2])

    # A chart click or a theme switch changes no data, so nothing is parsed again.
    render("light", snapshot_ts="2026-01-01T00:00:00")
    assert (len(parsed), shared) == (2, [2])

    # A session still recording shows its new rows.
    _append_logs(db, ["2026-01-01T00:00:10"])
    assert "3 snapshots" in render("light")
    assert (len(parsed), shared) == (5, [2, 3])
