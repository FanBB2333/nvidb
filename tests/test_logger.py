"""Tests for the SQLite GPU logger against fake clients (no NVML, no SSH)."""

import sqlite3
import time
from types import SimpleNamespace

import logging

import pandas as pd

from nvidb import logger as nvlogger
from nvidb.connection import BaseClient


class _FakeClient:
    def __init__(self, description="node", gpu_ids=None, gpu_count=2):
        self.description = description
        self.gpu_ids = gpu_ids
        self.gpu_count = gpu_count
        self.full_info_calls = []
        self.summary_calls = 0

    def get_full_gpu_info(self, *, include_advanced=True):
        self.full_info_calls.append(include_advanced)
        rows = [
            {
                "gpu_index": i,
                "product_name": f"GPU{i}",
                "fan_speed": "30 %",
                "gpu_util": f"{10 * i} %",
                "memory_util": "5 %",
                "gpu_temp": "50 C",
                "rx_util": "1 KB/s",
                "tx_util": "2 KB/s",
                "power_state": "P2",
                "power_draw": "100.00 W",
                "current_power_limit": "300.00 W",
                "used": "1000 MiB",
                "total": "24564 MiB",
                "processes": [{"pid": 100 + i, "used_memory": "500 MiB", "username": f"user{i}"}],
            }
            for i in range(self.gpu_count)
        ]
        return pd.DataFrame(rows), {"attached_gpus": str(self.gpu_count)}

    def get_process_summary(self, gpu_stats, *, per_gpu=False):
        assert per_gpu
        self.summary_calls += 1
        users_by_gpu = {}
        for _label, row in gpu_stats.iterrows():
            for process in row["processes"]:
                users = users_by_gpu.setdefault(int(row["gpu_index"]), {})
                users[process["username"]] = users.get(process["username"], 0) + 500
        return [], users_by_gpu

    def format_user_memory_compact(self, user_summary):
        return " ".join(f"{u}({m}M)" for u, m in user_summary.items())


def _logger(tmp_path, *clients, interval=5):
    log = nvlogger.NVLoggerSQLite(db_path=str(tmp_path / "gpu_log.db"), interval=interval)
    log.client_pool = SimpleNamespace(pool=list(clients))
    log.session_id = log._start_session()
    return log


def _rows(db_path):
    with sqlite3.connect(db_path) as conn:
        return conn.execute("SELECT node, gpu_id, name, power, processes FROM gpu_logs ORDER BY id").fetchall()


def test_rows_reach_the_db_while_the_session_runs(tmp_path, monkeypatch):
    client = _FakeClient()
    log = _logger(tmp_path, client, interval=0.05)
    monkeypatch.setattr(log, "initialize_client_pool", lambda: True)
    log.session_id = None
    assert log.start_logging()
    deadline = time.monotonic() + 3
    while len(_rows(log.db_path)) < 6 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(_rows(log.db_path)) >= 6  # three ticks written before stop
    log.stop_logging()
    assert log.data_buffer == []
    assert _rows(log.db_path)[:2] == [
        ("node", 0, "GPU0", "P2 100.00 W/300.00 W", "user0(500M)"),
        ("node", 1, "GPU1", "P2 100.00 W/300.00 W", "user1(500M)"),
    ]
    assert set(client.full_info_calls) == {False}
    assert client.summary_calls == len(client.full_info_calls)  # one per host per tick
    with sqlite3.connect(log.db_path) as conn:
        assert conn.execute("SELECT status FROM log_sessions WHERE id = ?", (log.session_id,)).fetchone() == (
            "completed",
        )


def test_only_allowlisted_gpus_are_logged(tmp_path):
    log = _logger(tmp_path, _FakeClient(gpu_ids=[1], gpu_count=3))
    log._collect_data()
    log._flush_buffer()
    assert _rows(log.db_path) == [("node", 1, "GPU1", "P2 100.00 W/300.00 W", "user1(500M)")]


class _ShellClient(BaseClient):
    """The real process summary over a fake shell that records each command."""

    def __init__(self, stats):
        super().__init__()
        self.description = "lab1"
        self.stats = stats
        self.commands = []

    def connect(self, *, allow_prompt=True, announce=True):
        return True

    def execute_command(self, command):
        self.commands.append(command)
        return "101 alice\n102 bob\n103 alice\n" if command.startswith("ps ") else ""

    def get_full_gpu_info(self, *, include_advanced=True):
        return self.stats.copy(), {}


def _process(pid, mib, username=None):
    return {"pid": pid, "used_memory": f"{mib} MiB", "username": username}


def test_one_user_lookup_per_host_and_each_gpu_keeps_its_own_users(tmp_path):
    # alice runs on both GPUs: a host-wide summary leaking into a row would
    # show her 900M, not the 700M/200M each GPU holds.
    client = _ShellClient(pd.DataFrame([
        {"gpu_index": 0, "product_name": "GPU0", "processes": [_process(101, 700), _process(102, 300)]},
        {"gpu_index": 1, "product_name": "GPU1", "processes": [_process(103, 200), _process(104, 50, "carol")]},
        {"gpu_index": 2, "product_name": "GPU2", "processes": []},
    ]))
    log = _logger(tmp_path, client)
    log._collect_data()
    log._flush_buffer()
    assert [command for command in client.commands if command.startswith("ps ")] == [
        "ps -o pid=,user= -p 101,102,103"
    ]
    assert [(gpu, users) for _node, gpu, _name, _power, users in _rows(log.db_path)] == [
        (0, "alice(700M) bob(300M)"),
        (1, "alice(200M) carol(50M)"),
        (2, "-"),
    ]


def test_a_failed_user_lookup_blanks_every_gpu_of_that_host(tmp_path, monkeypatch, caplog):
    client = _FakeClient()

    def unreachable(gpu_stats, *, per_gpu=False):
        raise OSError("ssh dropped")

    monkeypatch.setattr(client, "get_process_summary", unreachable)
    log = _logger(tmp_path, client)
    with caplog.at_level(logging.WARNING):
        log._collect_data()
    log._flush_buffer()
    assert [row[-1] for row in _rows(log.db_path)] == ["-", "-"]
    assert [record.getMessage() for record in caplog.records] == [
        "Failed to get process info for GPU 0: ssh dropped",
        "Failed to get process info for GPU 1: ssh dropped",
    ]


def test_a_failed_write_keeps_the_rows_for_the_next_tick(tmp_path, monkeypatch):
    log = _logger(tmp_path, _FakeClient(gpu_count=1))
    real_execute = log._execute

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    log._collect_data()
    monkeypatch.setattr(log, "_execute", locked)
    log._flush_buffer()
    assert len(log.data_buffer) == 1
    monkeypatch.setattr(log, "_execute", real_execute)
    log._collect_data()
    log._flush_buffer()
    assert log.data_buffer == []
    assert len(_rows(log.db_path)) == 2
