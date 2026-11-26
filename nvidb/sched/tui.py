"""Interactive terminal UI for the nvidb job queue.

The default overview puts jobs first, with a short server summary and detail
or logs on demand. Task flow and node capacity remain available as extra views.

All database and SSH work happens on one worker thread that owns the scheduler;
the render thread only reads an immutable snapshot and posts actions onto a
queue. That keeps SQLite on a single thread and means a slow or unreachable
node can never freeze the interface.
"""
from __future__ import annotations

import json
import queue as queue_module
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from blessed import Terminal

from .. import config as nvidb_config
from ..tui_controls import (
    PAGE_DOWN_KEYS,
    PAGE_UP_KEYS,
    ActionMenu,
    HoverState,
    action_bar,
    cycle_option,
)
from ..mouse import (
    MouseSequenceParser,
    start_mouse_reporting,
    stop_mouse_reporting,
)
from ..tui_theme import (
    ANSI_THEMES,
    DiffScreen,
    SELECTION_BG,
    TABLE_HEADER_STYLE,
    display_width,
    fit_display,
    frame_bottom,
    frame_top,
    pad_display,
    smooth_bar,
    wrap_display,
)
from . import db as dbm
from . import records as records_mod
from .model import (
    ACTIVE_JOB_STATES,
    TERMINAL_JOB_STATES,
    GpuProcess,
    age_seconds,
    display_state,
    format_duration,
    format_mb,
    gpu_source_label,
    job_cells,
    join_ids,
    requested_place,
    utcnow,
)
from .scheduler import Scheduler

FILTERS = ("active", "all", "running", "pending", "finished")
# summary: only the processes the queue does not manage, which is what explains
# a card being full; all: those plus this queue's own jobs; off: neither.
PROC_VIEWS = ("summary", "all", "off")
PROC_SUMMARY_LIMIT = 2
# Start with jobs; drill into per-GPU queues or capacity when needed.
RESOURCE_VIEWS = ("overview", "flow", "servers")
FILTER_STATES = {
    "active": ("pending", "running"),
    "running": ("running",),
    "pending": ("pending",),
    "finished": ("completed", "failed", "cancelled", "timeout", "lost"),
}
# Empty pane rows accept wheel/focus input but are not actionable hover targets.
HOVER_ROW_KINDS = frozenset({
    "job", "node", "job_log", "node_name", "detail", "close_help",
})

# Keep the monitor and queue themes identical; Blessed handles terminal depth.
THEMES = ANSI_THEMES
THEME_ORDER = tuple(THEMES)


@dataclass(frozen=True)
class LayoutProfile:
    """Space policy for a terminal size.

    The renderer still owns the exact row counts.  A profile only states how
    much of the body the resource overview may claim, which keeps the job
    table and its controls usable as the terminal shrinks.
    """

    name: str
    resource_fraction: float
    resource_limit: int

    @classmethod
    def for_terminal(cls, width: int, height: int) -> "LayoutProfile":
        if width < 72 or height < 24:
            return cls("compact", 0.30, 10)
        if width < 120 or height < 32:
            return cls("standard", 0.34, 14)
        return cls("wide", 0.50, height)


@dataclass(frozen=True)
class Command:
    """One keyboard command shared by dispatch, help, and the action bar."""

    name: str
    action: str
    text_keys: Tuple[str, ...] = ()
    key_names: Tuple[str, ...] = ()
    contexts: Tuple[str, ...] = ("jobs", "nodes")
    value: Any = None
    help_key: Optional[str] = None
    description: Optional[str] = None
    footer_order: Optional[int] = None

    def matches(self, text: str, key_name: str, context: str) -> bool:
        return (
            context in self.contexts
            and (text in self.text_keys or key_name in self.key_names)
        )


COMMANDS = (
    Command(
        "cursor_down",
        "move_cursor",
        ("j",),
        ("KEY_DOWN",),
        value=1,
        help_key="j / k / ↑ / ↓",
        description="Move the selection in the focused pane",
    ),
    Command("cursor_up", "move_cursor", ("k",), ("KEY_UP",), value=-1),
    Command(
        "gpu_next", "gpu_cursor", key_names=("KEY_RIGHT",),
        contexts=("nodes",), value=1, help_key="← / →",
        description="Select a GPU on this node; Enter scopes its jobs",
    ),
    Command(
        "gpu_previous", "gpu_cursor", key_names=("KEY_LEFT",),
        contexts=("nodes",), value=-1,
    ),
    Command(
        "page_down",
        "move_cursor",
        key_names=PAGE_DOWN_KEYS,
        value=10,
        help_key="PgUp / PgDn",
        description="Move a page at a time",
    ),
    Command(
        "page_up",
        "move_cursor",
        key_names=PAGE_UP_KEYS,
        value=-10,
    ),
    Command(
        "first",
        "move_edge",
        ("g",),
        value=-1,
        help_key="g / G",
        description="Select the first / last item",
    ),
    Command("last", "move_edge", ("G",), value=1),
    Command(
        "switch_pane",
        "switch_pane",
        key_names=("KEY_TAB",),
        help_key="Tab",
        description="Switch focus between nodes and jobs",
        footer_order=20,
    ),
    Command(
        "job_detail",
        "detail",
        ("\n", "\r"),
        ("KEY_ENTER", "KEY_RETURN"),
        ("jobs",),
        help_key="Enter",
        description="Show or hide job detail",
        footer_order=10,
    ),
    Command(
        "node_scope",
        "scope_node",
        ("\n", "\r"),
        ("KEY_ENTER", "KEY_RETURN"),
        ("nodes",),
        help_key="Enter",
        description="Show jobs running on the selected node",
    ),
    Command(
        "detail_previous",
        "scroll_detail",
        ("[",),
        contexts=("jobs",),
        value=-1,
        help_key="[ / ]",
        description="Page through detail or log text",
    ),
    Command(
        "detail_next",
        "scroll_detail",
        ("]",),
        contexts=("jobs",),
        value=1,
    ),
    Command(
        "log",
        "log",
        ("L",),
        contexts=("jobs",),
        help_key="L",
        description="Toggle the selected job's log tail",
        footer_order=30,
    ),
    Command(
        "cancel",
        "cancel",
        ("c",),
        contexts=("jobs",),
        help_key="c",
        description="Cancel the selected job (press twice)",
        footer_order=11,
    ),
    Command(
        "requeue",
        "requeue",
        ("r",),
        contexts=("jobs",),
        help_key="r",
        description="Re-queue the selected finished job",
        footer_order=11,
    ),
    Command(
        "priority_up",
        "priority",
        ("+", "="),
        contexts=("jobs",),
        value=1,
        help_key="+ / -",
        description="Raise or lower the selected job's priority",
        footer_order=31,
    ),
    Command(
        "priority_down",
        "priority",
        ("-",),
        contexts=("jobs",),
        value=-1,
        footer_order=32,
    ),
    Command(
        "queue_up",
        "move",
        text_keys=("K",),
        key_names=("KEY_SR",),
        contexts=("jobs",),
        value=-1,
        help_key="K / J",
        description="Move a pending job in dispatch order",
        footer_order=33,
    ),
    Command(
        "queue_down",
        "move",
        text_keys=("J",),
        key_names=("KEY_SF",),
        contexts=("jobs",),
        value=1,
        footer_order=34,
    ),
    Command(
        "filter",
        "filter",
        ("f",),
        help_key="f",
        description="Cycle the job filter",
        footer_order=40,
    ),
    Command(
        "sort",
        "sort",
        ("s",),
        help_key="s / S",
        description="Cycle the sort column / flip direction",
        footer_order=41,
    ),
    Command("sort_reverse", "reverse_sort", ("S",)),
    Command(
        "resource_view",
        "resource_view",
        ("v",),
        help_key="v",
        description="Switch overview / task flow / server capacity",
        footer_order=42,
    ),
    Command(
        "process_view",
        "procs",
        ("p",),
        help_key="p",
        description="Open capacity view; cycle process detail",
        footer_order=43,
    ),
    Command(
        "tick",
        "tick",
        ("t",),
        help_key="t",
        description="Force a scheduler tick now",
        footer_order=44,
    ),
    Command(
        "auto_tick",
        "auto",
        ("a",),
        help_key="a",
        description="Toggle automatic ticking",
        footer_order=45,
    ),
    Command(
        "theme",
        "theme",
        ("T",),
        help_key="T",
        description="Switch colour theme (classic / muted)",
        footer_order=46,
    ),
    Command(
        "node_toggle",
        "node_toggle",
        ("d",),
        contexts=("nodes",),
        help_key="d",
        description="Drain or resume the selected node",
        footer_order=11,
    ),
    Command(
        "scope_all",
        "scope_all",
        ("x",),
        help_key="x / Esc",
        description="Clear a server or GPU job scope",
        footer_order=12,
    ),
    Command("escape", "escape", key_names=("KEY_ESCAPE",)),
    Command("menu", "menu", ("m",), value="actions", help_key="m",
            description="Open the actions hidden under More"),
    Command(
        "acknowledge",
        "ack",
        ("A",),
        help_key="A",
        description="Acknowledge every open alert",
        footer_order=47,
    ),
    Command(
        "help",
        "help",
        ("?",),
        help_key="?",
        description="Show this context-sensitive help",
        footer_order=21,
    ),
    Command(
        "quit",
        "quit",
        ("q",),
        help_key="q",
        description="Quit",
        footer_order=22,
    ),
)

STATE_STYLE = {
    "running": "green",
    "pending": "yellow",
    # Held jobs are pending in the database but waiting on a person, so they
    # get the colour of something that needs attention rather than of a queue.
    "held": "magenta",
    "completed": "cyan",
    "failed": "red",
    "timeout": "red",
    "lost": "red",
    "cancelled": "bright_black",
}

# A glyph plus a four-letter word reads at a glance and costs six columns
# where the full state name cost nine.
STATE_BADGE = {
    "running": "● run",
    "pending": "· pend",
    "held": "⏸ held",
    "completed": "✓ done",
    "failed": "✗ fail",
    "cancelled": "⊘ canc",
    "timeout": "! tout",
    "lost": "? lost",
}

# Words the overview and its menus use for filters, states, views and sorts.
FILTER_TITLES = {"active": "Active", "running": "Running", "pending": "Waiting",
                 "finished": "Finished", "all": "All"}
STATUS_LABELS = {"running": "Running", "pending": "Waiting", "held": "Held",
                 "completed": "Done", "failed": "Failed", "cancelled": "Cancelled",
                 "timeout": "Timed out", "lost": "Lost"}
VIEW_LABELS = {"overview": "Overview", "flow": "Task flow", "servers": "Server capacity"}
SORT_TITLES = {"queue": "Queue", "time": "Runtime", "pri": "Priority",
               "id": "ID", "state": "Status", "name": "Name", "node": "Node",
               "vram": "VRAM", "used": "Used VRAM"}
SORT_MENU_LABELS = {"time": "Runtime", "queue": "Queue order", "id": "Job ID", "state": "State",
                    "pri": "Priority", "name": "Name", "node": "Node", "vram": "Requested VRAM",
                    "used": "Used VRAM"}

# Upstream state -> colour of a dependency edge in the task flow.
_DEPENDENCY_EDGE_STYLE = {
    "completed": "green",
    "failed": "red",
    "cancelled": "red",
    "timeout": "red",
    "lost": "red",
    "running": "cyan",
    "pending": "yellow",
}

_TITLE = " nvidb queue "

# The action bar's commands in display order; sorted() keeps equal orders in
# COMMANDS order.
FOOTER_COMMANDS = tuple(sorted(
    (command for command in COMMANDS if command.footer_order is not None),
    key=lambda command: command.footer_order,
))


# Queue order keeps running work first and respects independent lane ordering.
# Runtime and the other fields remain available through the sort menu.
SORT_KEYS = (
    "time",
    "queue",
    "id",
    "state",
    "pri",
    "name",
    "node",
    "vram",
    "used",
)

# (title, width, sort key or None when the column is not worth sorting by).
JOB_COLUMNS = (
    ("ID", 4, "id"),
    ("ST", 6, "state"),
    ("PRI", 3, "pri"),
    ("NAME", 16, "name"),
    ("NODE", 14, "node"),
    ("GPU", 4, None),
    ("VRAM", 6, "vram"),
    ("USED", 6, "used"),
    ("TIME", 9, "time"),
    ("RC", 3, None),
)
RIGHT_ALIGNED_COLUMNS = frozenset({"ID", "PRI", "VRAM", "USED", "TIME", "RC"})

CONFIRM_SECONDS = 5.0
# Actions on the selected job; they need the job pane focused.
_JOB_ACTIONS = frozenset({"detail", "log", "cancel", "requeue", "priority", "move"})


def _free_style(free_mb: int) -> Optional[str]:
    """Scarcity colour for a card's free VRAM; plenty stays unstyled."""
    return None if free_mb >= 4096 else "yellow" if free_mb >= 1024 else "red"


class _Worker(threading.Thread):
    """Owns the scheduler: ticks, refreshes the snapshot, runs user actions."""

    def __init__(self, db_path=None, refresh: float = 3.0):
        super().__init__(daemon=True)
        self.db_path = db_path
        self.refresh = max(1.0, float(refresh))
        self.actions: "queue_module.Queue[Tuple]" = queue_module.Queue()
        self.state_lock = threading.Lock()
        self.snapshot: Optional[Dict[str, Any]] = None
        self.notice: Optional[Tuple[str, str]] = None
        self.log_request: Optional[Tuple[int, str]] = None
        self.log_text: str = ""
        self.log_job: Optional[int] = None
        self.busy = False
        self.auto_tick = True
        self.error: Optional[str] = None
        # Thread.join() calls Thread._stop() internally. Keep our event under a
        # distinct name so quitting the TUI cannot replace that method.
        self._stop_event = threading.Event()
        self._scheduler: Optional[Scheduler] = None

    # --- public API (render thread) --------------------------------------

    def post(self, *action) -> None:
        self.actions.put(action)

    def stop(self) -> None:
        self._stop_event.set()
        self.actions.put(("quit",))

    def set_notice(self, message: str, style: str = "yellow") -> None:
        with self.state_lock:
            self.notice = (message, style)

    def set_log_request(self, request: Optional[Tuple[int, str]]) -> None:
        with self.state_lock:
            if request != self.log_request:
                self.log_request = request
                self.log_text = ""
                self.log_job = None

    def read_state(self) -> Dict[str, Any]:
        with self.state_lock:
            return {
                "snapshot": self.snapshot,
                "notice": self.notice,
                "log_text": self.log_text,
                "log_job": self.log_job,
                "busy": self.busy,
                "auto_tick": self.auto_tick,
                "error": self.error,
            }

    # --- worker thread ----------------------------------------------------

    def run(self) -> None:
        try:
            conn = dbm.open_db(self.db_path)
        except Exception as error:
            with self.state_lock:
                self.error = f"cannot open queue database: {error}"
            return
        self._scheduler = Scheduler(conn)
        try:
            self._scheduler.sync_nodes_from_config()
        except Exception as error:
            with self.state_lock:
                self.error = f"cannot sync nodes from config: {error}"

        next_refresh = 0.0
        while not self._stop_event.is_set():
            try:
                action = self.actions.get(timeout=0.2)
            except queue_module.Empty:
                action = None

            if action is not None:
                if action[0] == "quit":
                    break
                self._run_action(action)
                next_refresh = 0.0

            if time.time() >= next_refresh:
                self._refresh()
                next_refresh = time.time() + self.refresh

        self._scheduler.close()
        conn.close()

    def _set_busy(self, value: bool) -> None:
        with self.state_lock:
            self.busy = value

    def _refresh(self) -> None:
        scheduler = self._scheduler
        self._set_busy(True)
        try:
            if self.auto_tick:
                scheduler.tick()
            snapshot = scheduler.snapshot()
            log_text, log_job = self._fetch_log(scheduler)
            with self.state_lock:
                self.snapshot = snapshot
                self.error = None
                if log_job is not None:
                    self.log_text = log_text
                    self.log_job = log_job
        except Exception as error:
            with self.state_lock:
                self.error = f"{type(error).__name__}: {error}"
        finally:
            self._set_busy(False)

    def _fetch_log(self, scheduler: Scheduler) -> Tuple[str, Optional[int]]:
        with self.state_lock:
            request = self.log_request
        if not request:
            return "", None
        job_id, stream = request
        try:
            return scheduler.job_logs(job_id, stream=stream, lines=200), job_id
        except Exception as error:
            return f"(log unavailable: {error})", job_id

    def _run_action(self, action: Tuple) -> None:
        scheduler = self._scheduler
        name = action[0]
        self._set_busy(True)
        try:
            if name == "tick":
                summary = scheduler.tick(force=True)
                started = len(summary.get("dispatched") or [])
                done = len(summary.get("finished") or [])
                self.set_notice(
                    f"tick: {started} started, {done} finished, "
                    f"{summary.get('nodes_up', 0)} node(s) up",
                    "cyan",
                )
            elif name == "cancel":
                ok = scheduler.cancel(action[1])
                self.set_notice(
                    f"job {action[1]} cancelled" if ok else f"job {action[1]} is not cancellable",
                    "green" if ok else "yellow",
                )
            elif name == "requeue":
                ok = scheduler.requeue(action[1])
                if ok:
                    scheduler.tick(force=True)
                self.set_notice(
                    f"job {action[1]} requeued" if ok else f"job {action[1]} is not requeueable",
                    "green" if ok else "yellow",
                )
            elif name == "drain":
                scheduler.set_node_enabled(action[1], False)
                self.set_notice(f"{action[1]} drained", "yellow")
            elif name == "resume":
                scheduler.set_node_enabled(action[1], True)
                scheduler.tick(force=True)
                self.set_notice(f"{action[1]} resumed", "green")
            elif name == "ack":
                count = dbm.acknowledge_alerts(scheduler.conn, all_open=True)
                self.set_notice(
                    f"acknowledged {count} alert(s)" if count else "no open alerts",
                    "green" if count else "bright_black",
                )
            elif name == "auto":
                self.auto_tick = bool(action[1])
                self.set_notice(
                    f"auto tick {'on' if self.auto_tick else 'off'}", "cyan"
                )
            elif name == "priority":
                value = scheduler.adjust_priority(action[1], action[2])
                self.set_notice(
                    f"job {action[1]} priority → {value}"
                    if value is not None
                    else f"job {action[1]} is finished; priority no longer matters",
                    "cyan" if value is not None else "yellow",
                )
            elif name == "move":
                job = dbm.get_job(scheduler.conn, action[1])
                if job is None or job.state != "pending":
                    self.set_notice(f"job {action[1]} is no longer pending", "yellow")
                    return
                if job.lane:
                    result = scheduler.lane_move(job.id, delta=int(action[2]))
                    self.set_notice(
                        f"job {job.id} → {result['lane']} slot {result['position']}"
                        if result["moved"] else f"job {job.id} is already at that end of lane {job.lane}",
                        "cyan" if result["moved"] else "yellow",
                    )
                    return
                ok = scheduler.move_pending(job.id, action[2])
                self.set_notice(
                    f"job {action[1]} moved {'up' if action[2] < 0 else 'down'}"
                    if ok
                    else f"job {action[1]} is already at that end of the queue",
                    "cyan" if ok else "yellow",
                )
        except Exception as error:
            self.set_notice(f"{type(error).__name__}: {error}", "red")
        finally:
            self._set_busy(False)


# --- the node-local view -------------------------------------------------------

# Finished jobs shown in the node view. The node keeps every job it ever ran;
# the TUI is for what is happening now and lately, `job ls --here` for the rest.
HERE_RECENT_LIMIT = 300


def here_snapshot(root: str, *, recent_limit: int = HERE_RECENT_LIMIT,
                  spool_root: Optional[str] = None):
    """A TUI snapshot of this machine's own job directories.

    Returns `(snapshot, run_dirs, hidden)`: the snapshot has the shape the TUI
    renders, with no nodes, lanes or alerts - those belong to queues -
    `run_dirs` maps each shown job id to its directory for reading logs, and
    `hidden` counts jobs left out because another queue's newer job here has
    the same id. The TUI tells jobs apart by id alone. With `spool_root`,
    jobs a node agent here holds and has not started are shown as queued.
    """
    newest: Dict[int, Any] = {}
    hidden = 0
    for record in records_mod.scan(root, spool_root=spool_root):  # oldest first, so newest wins
        previous = newest.get(record.job_id)
        if previous is not None and previous.queue_id != record.queue_id:
            hidden += 1
        newest[record.job_id] = record
    shown = sorted(newest.values(), key=lambda record: (record.sort_epoch, record.job_id))
    counts: Dict[str, int] = {}
    for record in shown:
        counts[record.state] = counts.get(record.state, 0) + 1
    live = [record for record in shown if record.state in ("pending", "running")]
    finished = [record for record in reversed(shown) if record.state not in ("pending", "running")]
    now = utcnow()
    snapshot = {
        "generated_at": now,
        "db_path": root,
        # A node view has no scheduler pass; this is when it was last read.
        "last_tick_at": now,
        "last_backup_at": None,
        "tick_lock": None,
        "keeper": {"installed": False, "running": False},
        "counts": counts,
        "held": [],
        "nodes": [],
        "lanes": [],
        "pools": [],
        "jobs": [record.to_dict() for record in live],
        "recent": [record.to_dict() for record in finished[:recent_limit]],
        "dependencies": [],
        "alerts": [],
        "open_alerts": 0,
        "pending_reaps": 0,
    }
    return snapshot, {record.job_id: record.run_dir for record in shown}, hidden


class _HereWorker(_Worker):
    """Feeds the TUI from this machine's job directories instead of a queue.

    Read-only: changing a job is the business of the queue that launched it,
    which may be on another machine. No database is opened and no node is
    contacted, so this works on a node with no queue of its own.
    """

    def __init__(self, root: str, refresh: float = 3.0, spool_root: Optional[str] = None):
        super().__init__(db_path=None, refresh=refresh)
        self.root = root
        self.spool_root = spool_root
        self.auto_tick = False
        self._run_dirs: Dict[int, str] = {}
        self._intro = f"node view: jobs that ran on this machine, from {root} (read-only)"
        self.notice = (self._intro, "cyan")

    def run(self) -> None:
        next_refresh = 0.0
        while not self._stop_event.is_set():
            try:
                action = self.actions.get(timeout=0.2)
            except queue_module.Empty:
                action = None
            if action is not None:
                if action[0] == "quit":
                    break
                if action[0] == "tick":
                    next_refresh = 0.0
                else:
                    self.set_notice(
                        "read-only node view: change jobs through the queue that launched them",
                        "yellow",
                    )
            if time.time() >= next_refresh:
                self._refresh()
                next_refresh = time.time() + self.refresh

    def _refresh(self) -> None:
        self._set_busy(True)
        try:
            snapshot, run_dirs, hidden = here_snapshot(self.root, spool_root=self.spool_root)
            self._run_dirs = run_dirs
            log_text, log_job = self._fetch_log(None)
            with self.state_lock:
                self.snapshot = snapshot
                self.error = None
                if log_job is not None:
                    self.log_text = log_text
                    self.log_job = log_job
                if hidden and self.notice and self.notice[0] == self._intro:
                    self.notice = (
                        f"{self._intro}; {hidden} older job(s) from other queues share an id "
                        "with a newer one - `nvidb job ls --here` lists them all",
                        "cyan",
                    )
        except Exception as error:
            with self.state_lock:
                self.error = f"{type(error).__name__}: {error}"
        finally:
            self._set_busy(False)

    def _fetch_log(self, scheduler) -> Tuple[str, Optional[int]]:
        with self.state_lock:
            request = self.log_request
        if not request:
            return "", None
        job_id, stream = request
        run_dir = self._run_dirs.get(job_id)
        if run_dir is None:
            return "(log unavailable: no such job here)", job_id
        return records_mod.read_log(run_dir, stream=stream, lines=200), job_id


class QueueTUI:
    def __init__(
        self,
        db_path=None,
        refresh: float = 3.0,
        *,
        mouse_enabled: bool = True,
        theme: str = "classic",
        here_root: Optional[str] = None,
        here_spool: Optional[str] = None,
    ):
        self.term = Terminal()
        self.worker = (
            _HereWorker(here_root, refresh=refresh, spool_root=here_spool)
            if here_root is not None
            else _Worker(db_path=db_path, refresh=refresh)
        )
        self.mouse_enabled = bool(mouse_enabled)
        self.theme = theme if theme in THEMES else "classic"
        self._mouse_reporting = False
        self.focus = "jobs"  # jobs | nodes
        self.job_index = 0
        self.node_index = 0
        self._resource_scroll: Optional[int] = None
        self._resource_start = 0
        self._resource_content_size = 0
        self._resource_page_size = 1
        self._cursor_gpu: Optional[int] = None
        self.filter = "active"
        self.sort_key = "queue"
        self.sort_reverse = False
        # A node/GPU click scopes the lower table to work that is running on
        # that resource.  Keep this separate from node_index: the latter is a
        # keyboard cursor and must not silently hide jobs just because focus
        # moved into the server pane.
        self.job_scope_node: Optional[str] = None
        self.job_scope_gpu: Optional[int] = None
        self.job_scope_pool: Optional[str] = None
        self.resource_view = "overview"
        # The cursor follows a job, not a row number: a refresh or a priority
        # change may reorder the table under the selection.
        self._selected_job_id: Optional[int] = None
        self.proc_view = "summary"
        # Start with the table as the primary view.  Detail is one Enter away
        # and no longer consumes most of a short terminal before it is asked
        # for.
        self.show_detail = False
        self.show_log = False
        self.show_help = False
        self.help_offset = 0
        self._help_page_size = 1
        self._help_max_offset = 0
        self.detail_page = 0
        self.detail_pages = 1
        self._detail_job_id: Optional[int] = None
        self.log_offset = 0
        self._last_log_request: Optional[Tuple[int, str]] = None
        self._log_max_offset = 0
        self._log_page_height = 1
        self.pending_confirm: Optional[Tuple[str, int, float]] = None
        self.jobs: List[Dict[str, Any]] = []
        self.nodes: List[Dict[str, Any]] = []
        self._snapshot: Optional[Dict[str, Any]] = None
        # Mouse coordinates are stored as zero-based screen rows/columns. A
        # region wins over a whole-row target so buttons embedded in the footer
        # remain clickable without changing how wheel routing works.
        self._click_regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        self._row_targets: Dict[int, Tuple[str, Any]] = {}
        self._hover = HoverState()
        self._base_frame = None
        self._base_frame_size = None
        self._base_frame_menu = None
        self._header_regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        self._alert_targets: Dict[int, Tuple[str, Any]] = {}
        self._node_line_targets: Dict[int, int] = {}
        # (row offset within the server pane, start col, end col, target).
        # Regions take precedence over the containing server card, allowing a
        # click on a GPU cell to drill down one level further.
        self._node_gpu_regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        self._node_header_regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        self._job_line_targets: Dict[int, int] = {}
        # (row offset within the job pane, start col, end col, target).
        self._job_header_regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        self._footer_regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        self._menu = None
        self._overflow_controls = []
        self._overview_header_overflow = []
        self._panel_framed = False

    # --- data -------------------------------------------------------------

    def _visible_jobs(self, snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
        pool = list(snapshot["jobs"]) + list(snapshot["recent"])
        if self.job_scope_pool is not None:
            jobs = [job for job in pool if job.get("state") == "pending"]
            if self.job_scope_pool == "shared":
                jobs = [job for job in jobs if not job.get("lane") and job["gpus"] > 0]
            elif self.job_scope_pool == "cpu":
                jobs = [job for job in jobs if job["gpus"] <= 0]
            else:
                jobs = [job for job in jobs if job.get("lane") == self.job_scope_pool]
        elif self.job_scope_node is not None:
            jobs = [
                job
                for job in pool
                if job.get("state") == "running"
                and job.get("node") == self.job_scope_node
                and (
                    self.job_scope_gpu is None
                    or self.job_scope_gpu in (job.get("gpu_ids") or [])
                )
            ]
        elif self.filter == "all":
            jobs = pool
        else:
            wanted = FILTER_STATES[self.filter]
            jobs = [job for job in pool if job["state"] in wanted]
        self._sort_jobs(jobs, snapshot)
        return jobs

    def _sort_jobs(self, jobs: List[Dict[str, Any]], snapshot: Dict[str, Any]) -> None:
        lane_order = {
            lane["name"]: index
            for index, lane in enumerate(snapshot.get("lanes") or [])
        }

        def queue_key(job):
            # Each lane has its own schedule. Priorities order only the free
            # pool; never use them to reshuffle a lane in the displayed order.
            rank = {"running": 0, "pending": 1}.get(job["state"], 2)
            pri = -(job.get("priority") or 0) if job["state"] == "pending" else 0
            lane = job.get("lane")
            if lane and job["state"] == "pending":
                return (rank, 1, lane_order.get(lane, len(lane_order)), lane,
                        job.get("lane_seq") is None, job.get("lane_seq") or 0, job["id"])
            return (rank, 0, 0, "", False, pri, job["id"])

        def time_key(job):
            elapsed = job.get("elapsed_s")
            # Jobs without a runtime (normally pending jobs) follow every
            # measured job.  Durations then descend, matching the TIME column's
            # opening arrow and keeping the longest-running work at the top.
            return (elapsed is None, -(elapsed or 0.0), job["id"])

        key_funcs = {
            "queue": queue_key,
            "id": lambda job: job["id"],
            "state": lambda job: (job["state"], job["id"]),
            "pri": lambda job: (-(job.get("priority") or 0), job["id"]),
            "name": lambda job: ((job.get("name") or "").lower(), job["id"]),
            "node": lambda job: (
                job.get("node") or requested_place(job) or "~",
                job["id"],
            ),
            # Sizes and durations start biggest-first; S flips them.
            "vram": lambda job: (-(job.get("vram_mb") or 0), job["id"]),
            "used": lambda job: (-(job.get("gpu_mem_mb") or 0), job["id"]),
            "time": time_key,
        }
        jobs.sort(key=key_funcs.get(self.sort_key, queue_key))
        if self.sort_reverse:
            jobs.reverse()

    def _reanchor_selection(self) -> None:
        """Put the cursor back on the job it was on before rows moved."""
        for position, job in enumerate(self.jobs):
            if job["id"] == self._selected_job_id:
                self.job_index = position
                return
        self._set_job_index(self.job_index)

    def _set_job_index(self, position: int) -> None:
        if not self.jobs:
            self.job_index = 0
            self._selected_job_id = None
            return
        self.job_index = max(0, min(position, len(self.jobs) - 1))
        self._selected_job_id = self.jobs[self.job_index]["id"]

    def selected_job(self) -> Optional[Dict[str, Any]]:
        if not self.jobs:
            return None
        self.job_index = max(0, min(self.job_index, len(self.jobs) - 1))
        return self.jobs[self.job_index]

    def selected_node(self) -> Optional[Dict[str, Any]]:
        if not self.nodes:
            return None
        self.node_index = max(0, min(self.node_index, len(self.nodes) - 1))
        return self.nodes[self.node_index]

    def _reanchor_node_scope(self) -> None:
        """Keep a resource scope attached to its node across live refreshes."""
        if not self.nodes:
            self.node_index = 0
            self.job_scope_node = None
            self.job_scope_gpu = None
            return
        if self.job_scope_node is not None:
            for position, node in enumerate(self.nodes):
                if node.get("name") == self.job_scope_node:
                    self.node_index = position
                    if self.job_scope_gpu not in {gpu.get("index") for gpu in node.get("gpus") or []}:
                        self.job_scope_gpu = None
                    return
            self.job_scope_node = None
            self.job_scope_gpu = None
        self.node_index = max(0, min(self.node_index, len(self.nodes) - 1))

    def _scope_label(self) -> Optional[str]:
        if self.job_scope_pool is not None:
            return {"shared": "ANY GPU", "cpu": "CPU"}.get(
                self.job_scope_pool, f"lane {self.job_scope_pool}"
            )
        if self.job_scope_node is None:
            return None
        if self.job_scope_gpu is None:
            return self.job_scope_node
        return f"{self.job_scope_node}/GPU{self.job_scope_gpu}"

    def _scope_description(self) -> str:
        return f"{'queued in' if self.job_scope_pool is not None else 'running on'} {self._scope_label()}"

    def _gpu_selected(self, node_name: str, gpu_index: int) -> bool:
        if self.focus == "nodes" and self._cursor_gpu is not None:
            return (
                node_name == (self.selected_node() or {}).get("name")
                and gpu_index == self._cursor_gpu
            )
        return node_name == self.job_scope_node and gpu_index == self.job_scope_gpu

    def _set_scope(self, node=None, gpu=None, pool=None) -> None:
        """Scope the job table to a node/GPU, a queue pool, or (no args) nothing."""
        self.job_scope_node, self.job_scope_gpu, self.job_scope_pool = node, gpu, pool

    def _set_pool_scope(self, pool: str) -> None:
        self._set_scope(pool=pool)
        self.sort_key = "queue"
        self.sort_reverse = False
        self.focus = "jobs"
        self.show_detail = False
        self._reset_job_selection_for_view()

    def _follow_log(self) -> None:
        """Keep an open log pane on the selected job."""
        if self.show_log:
            job = self.selected_job()
            self._request_log((job["id"], "stdout") if job is not None else None)

    def _job_selection_changed(self) -> None:
        self.detail_page = 0
        self.log_offset = 0
        self.pending_confirm = None
        self._follow_log()

    def _reset_job_selection_for_view(self) -> None:
        self.job_index = 0
        self._selected_job_id = None
        if self._snapshot is not None:
            self.jobs = self._visible_jobs(self._snapshot)
            self._reanchor_selection()
        self._job_selection_changed()

    def _set_job_scope(self, node_name: str, gpu_index: Optional[int] = None) -> None:
        if (
            node_name == self.job_scope_node
            and gpu_index == self.job_scope_gpu
        ):
            return
        self._set_scope(node_name, gpu_index)
        self._reset_job_selection_for_view()

    def _clear_job_scope(self) -> bool:
        if self._scope_label() is None:
            return False
        self._set_scope()
        self._reset_job_selection_for_view()
        return True

    # --- rendering --------------------------------------------------------

    @property
    def _palette(self) -> Dict[str, str]:
        return THEMES[self.theme]

    def _style(self, text: str, style: Optional[str]) -> str:
        if not style:
            return text
        # Compound attributes still use the shared theme's base colour.
        if style.startswith("bold_"):
            style = "bold_" + self._palette.get(style[5:], style[5:])
        else:
            style = self._palette.get(style, style)
        return getattr(self.term, style)(text)

    def _rule(self, title: str, width: int, style: str = "bright_black") -> str:
        """A section title continued by a horizontal rule to `width`."""
        return self._style(
            fit_display(title + "─" * max(0, width - display_width(title)), width), style
        )

    def _field_lines(
        self,
        label: str,
        value: Any,
        width: int,
        *,
        style: Optional[str] = None,
    ) -> List[str]:
        """Render a labeled detail field without truncating its value."""
        prefix = f"  {label:<4} "
        continuation = " " * display_width(prefix)
        available = max(1, width - display_width(prefix))
        values = wrap_display(value, available)
        return [
            self._compose(
                [
                    (prefix if index == 0 else continuation, "bright_black"),
                    (line, style),
                ],
                width,
            )
            for index, line in enumerate(values)
        ]

    def _compose(self, segments, width: int, *, highlight: bool = False) -> str:
        """Join `(text, style)` pairs, truncating on plain text before styling.

        Truncating first is what keeps escape sequences from being counted as
        visible columns, and every measurement is in terminal columns so a
        Chinese note cannot push the line past the right edge.
        """
        plain_parts = []
        remaining = width
        for text, _style in segments:
            if remaining <= 0:
                plain_parts.append("")
                continue
            plain_parts.append(fit_display(text, remaining))
            remaining -= display_width(plain_parts[-1])
        if highlight:
            return self._highlight_row(plain_parts, segments, width)
        return "".join(
            self._style(part, style)
            for part, (_text, style) in zip(plain_parts, segments)
        )

    def _highlight_row(self, plain_parts, segments, width: int) -> str:
        """Use the monitor table's grey selection band, retaining status colour."""
        out = []
        for part, (_text, style) in zip(plain_parts, segments):
            if not part:
                continue
            fg = self._palette.get(style, style) if style else None
            # Dim text would disappear against the same grey background.
            if fg == SELECTION_BG:
                fg = "white"
            attr = f"{fg}_on_{SELECTION_BG}" if fg else f"on_{SELECTION_BG}"
            out.append(getattr(self.term, attr)(part))
        used = sum(display_width(part) for part in plain_parts)
        pad = " " * max(0, width - used)
        if pad:
            out.append(getattr(self.term, f"on_{SELECTION_BG}")(pad))
        return "".join(out)

    def _title_line(self, meta: str, width: int, *, meta_style="bright_black") -> str:
        """Keep the version at the right edge, as in the monitor header."""
        if self._panel_framed:
            width += 4  # This one line stays above the panel, at terminal width.
        version = f"v{nvidb_config.VERSION}"
        room = max(0, width - display_width(version) - 1)
        title = fit_display(_TITLE, room)
        meta_room = max(0, room - display_width(title) - 1)
        status = fit_display(meta, meta_room) if meta_room >= 12 else ""
        gap = max(0, room - display_width(title) - display_width(status))
        return self._compose([
            (title, "bold_cyan"), (" " * gap, None), (status, meta_style),
            (" ", None), (version, "bright_black"),
        ], width)

    def _header_lines(self, state: Dict[str, Any], width: int) -> List[str]:
        if self.resource_view == "overview":
            return self._overview_header_lines(state, width)
        self._overview_header_overflow = []
        snapshot = state["snapshot"]
        counts = snapshot.get("counts") or {}
        self._header_regions = [(0, 0, len(_TITLE) - 1, ("help", None))]
        segments = [(" ", None)]
        count_column = 1
        for label in ("running", "pending", "completed", "failed", "cancelled", "timeout", "lost"):
            if counts.get(label):
                if len(segments) > 1:
                    segments.append((" · ", "bright_black"))
                    count_column += 3
                count_text = f"{label} {counts[label]}"
                filter_name = label if label in ("running", "pending") else "finished"
                self._header_regions.append(
                    (
                        1,
                        count_column,
                        count_column + display_width(count_text) - 1,
                        ("filter", filter_name),
                    )
                )
                segments.append((count_text, STATE_STYLE[label]))
                count_column += display_width(count_text)
        if len(segments) == 1:
            segments.append(("queue empty", "bright_black"))

        tick_age = age_seconds(snapshot.get("last_tick_at"))
        tick_text = "never" if tick_age is None else f"{int(tick_age)}s ago"
        mode = "auto" if state["auto_tick"] else "manual"
        status = "working" if state["busy"] else "idle"
        # Only where a keeper is meant to exist: its absence is the difference
        # between "the queue is idle" and "nothing will start until I look".
        keeper = snapshot.get("keeper") or {}
        keeper_text = ""
        if keeper.get("installed") or keeper.get("running"):
            keeper_text = f"keeper {'up' if keeper.get('running') else 'DOWN'} · "
        scope = self._scope_label()
        job_view = self._scope_description() if scope else f"filter {self.filter}"
        meta = (
            f"tick {tick_text} · {keeper_text}{mode} · {status} · {job_view} "
            f"· view {self.resource_view} "
        )
        return [
            self._title_line(meta, width),
            self._compose(segments, width),
        ]

    def _overview_header_lines(self, state: Dict[str, Any], width: int) -> List[str]:
        snapshot = state["snapshot"]
        counts = snapshot.get("counts") or {}
        running = counts.get("running", 0)
        waiting = counts.get("pending", 0)
        finished = sum(counts.get(status, 0) for status in FILTER_STATES["finished"])
        status = ["Auto" if state["auto_tick"] else "Manual"]
        keeper = snapshot.get("keeper") or {}
        if keeper.get("installed") or keeper.get("running"):
            status.append("keeper online" if keeper.get("running") else "keeper OFFLINE")
        age = age_seconds(snapshot.get("generated_at"))
        if state["busy"]:
            status.append("updating")
        elif age is None:
            status.append("updated --")
        else:
            value, unit = max(0, int(age)), "s"
            for size, name in ((60, "m"), (60, "h"), (24, "d")):
                if value < size:
                    break
                value, unit = value // size, name
            status.append(f"updated {value}{unit} ago")
        meta = " · ".join(status)
        header = self._title_line(
            meta, width,
            meta_style="yellow" if keeper.get("installed") and not keeper.get("running") else "bright_black",
        )
        unscoped = self._scope_label() is None
        controls = [
            (f"{'● ' if unscoped and self.filter == value else ''}{FILTER_TITLES[value]} {count}",
             "filter", value, "cyan" if unscoped and self.filter == value else color)
            for count, value, color in (
                (running + waiting, "active", "bright_black"),
                (running, "running", "green"),
                (waiting, "pending", "yellow"),
                (finished, "finished", "bright_black"),
            )
        ]
        controls.append(("View: overview ▾", "menu", "view", "cyan"))
        control_lines, regions, self._overview_header_overflow = action_bar(
            controls, width, self._style,
        )
        self._header_regions = [(0, 0, min(width - 1, len(_TITLE) - 1), ("help", None))]
        self._header_regions.extend(
            (row + 1, start, end, target) for row, start, end, target in regions
        )
        return [header, *control_lines]

    def _reset_node_regions(self) -> None:
        self._node_line_targets = {}
        self._node_gpu_regions = []
        self._node_header_regions = []

    def _node_is_selected(self, position: int, name: str) -> bool:
        """A scoped node, or the node cursor while no scope is set."""
        return name == self.job_scope_node or (
            self.job_scope_node is None and self.focus == "nodes" and position == self.node_index
        )

    def _overview_node_lines(self, width: int) -> List[str]:
        """One compact, clickable summary per server, without GPU drill-down."""
        self._reset_node_regions()
        lines = [self._rule(
            f"─ SERVERS ({len(self.nodes)}) ", width,
            "bold_cyan" if self.focus == "nodes" else "bright_black",
        )]
        running = {}
        for job in self._snapshot.get("jobs") or []:
            if job.get("state") == "running" and job.get("node"):
                running.setdefault(job["node"], set()).add(job["id"])
        name_width = max(8, min(22, width // 4))
        for position, node in enumerate(self.nodes):
            name = str(node.get("name") or "-")
            state = node.get("state") or "unknown"
            if not node.get("enabled", True):
                state = "drain"
            dot, dot_style = self._node_health_dot(node)
            gpus = node.get("gpus") or []
            free = [gpu["free_mb"] for gpu in gpus if gpu.get("free_mb") is not None]
            memory = f"max free {format_mb(max(free))}" if free and state == "up" else "free --"
            selected = self._node_is_selected(position, name)
            segments = [
                ("❯ " if selected else "  ", "cyan"), (f"{dot} ", dot_style),
                (pad_display(fit_display(name, name_width), name_width), "bold"),
                (f"  {state:<5} ", dot_style),
                (f"{len(gpus)} GPU · {len(running.get(name, set()))} run", "bright_black"),
            ]
            if width >= 60:
                segments.append((f" · {memory}", "bright_black"))
            self._node_line_targets[len(lines)] = position
            lines.append(self._compose(segments, width, highlight=selected))
        if not self.nodes:
            lines.append(self._style(fit_display("  No servers configured", width), "bright_black"))
        return lines

    def _alert_lines(self, snapshot: Dict[str, Any], width: int) -> List[str]:
        """A banner for failures nobody has acknowledged yet.

        Alerts sit above everything else because they are the one thing on this
        screen that needs a decision rather than a glance.
        """
        self._alert_targets = {}
        alerts = snapshot.get("alerts") or []
        if not alerts:
            return []
        total = self._open_alert_total(snapshot)
        shown = alerts[-3:]
        lines = [
            self._compose(
                [
                    (f" ⚠ {total} alert(s) ", "red"),
                    ("— click a row to inspect; A acknowledges all", "bright_black"),
                ],
                width,
            )
        ]
        for alert in shown:
            style = "red" if alert.get("severity") == "error" else "yellow"
            line_index = len(lines)
            lines.append(
                self._compose(
                    [
                        (f"   {alert['id']:>4} ", "bright_black"),
                        (f"{alert['kind']:<18}", style),
                        (" ".join(str(alert["title"]).split()), None),
                    ],
                    width,
                )
            )
            if alert.get("job_id") is not None:
                self._alert_targets[line_index] = ("job_log", alert["job_id"])
            elif alert.get("node"):
                self._alert_targets[line_index] = ("node_name", alert["node"])
        if total > len(shown):
            lines.append(
                self._style(f"   … {total - len(shown)} more", "bright_black")
            )
        return lines

    @staticmethod
    def _open_alert_total(snapshot: Dict[str, Any]) -> int:
        """Every open alert; the snapshot lists only the newest few."""
        return max(len(snapshot.get("alerts") or []), snapshot.get("open_alerts") or 0)

    @staticmethod
    def _node_health_dot(node: Dict[str, Any]) -> Tuple[str, str]:
        """One glanceable dot per node: can this node take a job right now?

        Green = up with free VRAM somewhere, yellow = up but full (or
        drained), red = down, hollow = no GPU data yet.
        """
        if node["state"] == "down":
            return ("●", "red")
        if not node["enabled"]:
            return ("●", "yellow")
        gpus = node.get("gpus") or []
        if not gpus:
            return ("◌", "bright_black")
        if any(gpu.get("free_mb", 0) >= 1024 for gpu in gpus):
            return ("●", "green")
        return ("●", "yellow")

    def _flow_line(self, segments, width: int, row: int) -> str:
        """Render styled flow segments and retain hit boxes for job tokens."""
        rendered = []
        column = 0
        for text, style, target in segments:
            if column >= width:
                break
            shown = fit_display(str(text), width - column)
            shown_width = display_width(shown)
            if shown_width and target is not None:
                self._node_gpu_regions.append(
                    (row, column, column + shown_width - 1, target)
                )
            rendered.append(self._style(shown, style))
            column += shown_width
        return "".join(rendered)

    @staticmethod
    def _flow_job_map(snapshot: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
        """All jobs reachable from a snapshot, including lane-only entries."""
        lanes = snapshot.get("lanes") or []
        return {
            job["id"]: job
            for job in [
                *(snapshot.get("dependencies") or []),
                *(snapshot.get("jobs") or []),
                *(snapshot.get("recent") or []),
                *(job for lane in lanes for job in [*(lane.get("running") or []), *(lane.get("queued") or [])]),
            ]
        }

    @staticmethod
    def _flow_priority(job: Dict[str, Any]) -> str:
        priority = job["priority"]
        return f"P{priority:+d}" if priority else "P0"

    @staticmethod
    def _priority_order(job: Dict[str, Any]) -> Tuple[int, int]:
        """Free-pool dispatch order: highest priority, then oldest."""
        return (-job["priority"], job["id"])

    @staticmethod
    def _lane_position(job: Dict[str, Any], job_map) -> Optional[Tuple[int, int]]:
        """This pending job's 1-based slot in its lane, and the lane's length."""
        queued = sorted(
            (item for item in job_map.values()
             if item.get("lane") == job["lane"] and item.get("state") == "pending"),
            key=lambda item: (item.get("lane_seq") is None, item.get("lane_seq") or 0, item["id"]),
        )
        ids = [item["id"] for item in queued]
        if job["id"] not in ids:
            return None
        return ids.index(job["id"]) + 1, len(ids)

    def _flow_job_token(
        self,
        job: Dict[str, Any],
        *,
        position: Optional[int] = None,
        name_width: int = 12,
    ) -> str:
        name = fit_display(job.get("name") or "-", name_width)
        prefix = f"{position}:" if position is not None else ""
        markers = []
        if job.get("held") or job.get("held_reason"):
            markers.append("HOLD")
        for glyph, ids in (("✓", job.get("depends_on") or []), ("◇", job.get("depends_any") or [])):
            if ids:
                markers.append(f"←{glyph}#{ids[0]}" + (f"+{len(ids) - 1}" if len(ids) > 1 else ""))
        marker_text = f" {' '.join(markers)}" if markers else ""
        node = ""
        if job.get("lane") is None and job.get("node_constraint"):
            node = f" @{fit_display(job['node_constraint'], 8)}"
            if job.get("gpu_constraint"):
                node += ":" + join_ids(job["gpu_constraint"])
        elif job.get("pool"):
            node = f" ∈{fit_display(job['pool'], 8)}"
        return (
            f"[{prefix}#{job['id']} {self._flow_priority(job)} "
            f"{name}{node}{marker_text}]"
        )

    def _flow_running_token(self, jobs: List[Dict[str, Any]], width: int) -> str:
        if not jobs:
            return "[ IDLE ]"
        job = jobs[0]
        more = f" +{len(jobs) - 1}" if len(jobs) > 1 else ""
        if width < 70:
            return (
                f"[ RUN #{job['id']} "
                f"{fit_display(job.get('name') or '-', 6)}{more} ]"
            )
        runtime = (
            format_duration(job.get("elapsed_s"))
            if job.get("elapsed_s") is not None
            else "-"
        )
        name_width = 12 if width >= 120 else 8
        return (
            f"[ RUN #{job['id']} {fit_display(job.get('name') or '-', name_width)} "
            f"{runtime}{more} ]"
        )

    def _flow_gpu_activity(self, node, gpu, running, width):
        if node["state"] != "up":
            return "[ UNKNOWN ]", "yellow"
        if running:
            return self._flow_running_token(running, width), "green"
        if (gpu.get("external_procs") or gpu.get("external_mem_mb") or any(
            not process.get("managed") for process in gpu.get("processes") or []
        )):
            return "[ EXTERNAL ]", "yellow"
        if gpu.get("util_percent") or gpu.get("mem_used_mb"):
            return "[ BUSY ]", "yellow"
        if gpu.get("util_percent") is None or gpu.get("mem_used_mb") is None:
            return "[ UNKNOWN ]", "bright_black"
        return "[ IDLE ]", "bright_black"

    @staticmethod
    def _unique_flow_jobs(jobs) -> List[Dict[str, Any]]:
        seen = set()
        unique = []
        for job in jobs:
            job_id = job.get("id")
            if job_id in seen:
                continue
            seen.add(job_id)
            unique.append(job)
        return unique

    def _append_flow_queue_tokens(
        self,
        segments,
        queued: List[Dict[str, Any]],
        width: int,
        pool: Optional[str] = None,
    ) -> None:
        """Append as many ordered queue tokens as fit, then an overflow count."""
        if not queued:
            return
        name_width = 12 if width >= 130 else 8
        shown = 0
        for position, job in enumerate(queued, start=1):
            token = self._flow_job_token(
                job,
                position=position,
                name_width=name_width,
            )
            addition = [
                (" ──▶ ", "bright_black", None),
                (
                    token,
                    "magenta"
                    if job.get("held") or job.get("held_reason")
                    else "yellow",
                    ("flow_job", job["id"]),
                ),
            ]
            remaining_after = len(queued) - position
            reserve = display_width(f"  +{remaining_after}") if remaining_after else 0
            if self._segments_width(segments + addition) + reserve > width:
                break
            segments.extend(addition)
            shown += 1
        hidden = len(queued) - shown
        if hidden:
            segments.append((f"  +{hidden}", "bright_black", ("pool", pool) if pool else None))

    def _flow_dependency_lines(
        self,
        jobs: Dict[int, Dict[str, Any]],
        width: int,
        start_row: int,
    ) -> List[str]:
        edges = []
        for job in sorted(jobs.values(), key=lambda item: item["id"]):
            if job.get("state") not in ACTIVE_JOB_STATES:
                continue
            for dependency in job.get("depends_on") or []:
                edges.append((dependency, job["id"], "✓"))
            for dependency in job.get("depends_any") or []:
                edges.append((dependency, job["id"], "◇"))
        if not edges:
            return []

        lines: List[str] = []
        edge_index = 0
        while edge_index < len(edges) and len(lines) < 2:
            segments = [
                (
                    "  DEPS " if not lines else "       ",
                    "magenta" if not lines else "bright_black",
                    None,
                )
            ]
            while edge_index < len(edges):
                dependency, dependent, kind = edges[edge_index]
                style = _DEPENDENCY_EDGE_STYLE.get(
                    (jobs.get(dependency) or {}).get("state"), "bright_black"
                )
                separator = " · " if len(segments) > 1 else ""
                edge = f"#{dependency} ─{kind}▶ #{dependent}"
                addition = [
                    (separator, "bright_black", None),
                    (edge, style, ("flow_job", dependent)),
                ]
                remaining = len(edges) - edge_index - 1
                reserve = display_width(f"  +{remaining}") if remaining else 0
                if self._segments_width(segments + addition) + reserve > width:
                    break
                segments.extend(addition)
                edge_index += 1
            if len(segments) == 1:
                break
            lines.append(self._flow_line(segments, width, start_row + len(lines)))
        hidden = len(edges) - edge_index
        if hidden and lines:
            suffix = f"  +{hidden}"
            if display_width(self.term.strip_seqs(lines[-1])) + display_width(suffix) <= width:
                lines[-1] += self._style(suffix, "bright_black")
        return lines

    def _pane_heading(
        self, title: str, width: int, *, scope_prefix: str = "", unscoped_suffix: str = ""
    ) -> str:
        """A resource pane's title rule, with a clickable scope-clear button."""
        scope = self._scope_label()
        if scope:
            scope_text = f"{scope_prefix}{self._scope_description()} "
            clear_text = "[all jobs]"
            clear_start = display_width(title) + display_width(scope_text)
            self._node_header_regions.append(
                (
                    0,
                    clear_start,
                    clear_start + display_width(clear_text) - 1,
                    ("scope_all", None),
                )
            )
            title += scope_text + clear_text + " "
        else:
            title += unscoped_suffix
        return self._compose(
            [
                (title, "bold_cyan" if self.focus == "nodes" else "cyan" if scope else "bright_black"),
                ("─" * max(0, width - display_width(title)), "bright_black"),
            ],
            width,
        )

    def _flow_gpu_segments(self, node, gpu, lane, running, width: int) -> list:
        """One GPU row of the task flow: status, activity, then its lane queue."""
        gpu_index = gpu["index"]
        queued = (lane or {}).get("queued") or []
        activity, activity_style = self._flow_gpu_activity(node, gpu, running, width)
        util = gpu.get("util_percent")
        util_text = f"{int(util):>3}%" if util is not None else "  -%"
        if width < 70:
            gpu_status = (
                f"{util_text} {format_mb(gpu.get('free_mb') or 0):>6}  "
            )
            flow_arrow = " → "
        else:
            gpu_status = (
                f"{util_text} · "
                f"{format_mb(gpu.get('free_mb') or 0):>6} free  "
            )
            flow_arrow = " ──▶ "
        gpu_selected = self._gpu_selected(node["name"], gpu_index)
        segments = [
            (f"{'  ❯ ' if gpu_selected else '    '}G{gpu_index:<2} ", "cyan" if gpu_selected else "bright_black", None),
            (
                gpu_status,
                "bright_black",
                None,
            ),
            (
                activity,
                activity_style,
                ("flow_job", running[0]["id"]) if running else None,
            ),
            (flow_arrow, "bright_black", None),
            (
                f"{{ lane Q{len(queued)} }}",
                "yellow" if queued else "bright_black",
                ("pool", lane["name"]) if lane else None,
            ),
        ]
        self._append_flow_queue_tokens(segments, queued, width, (lane or {}).get("name"))
        if lane:
            blocked = lane.get("blocked")
            lane_state = (
                "PAUSED"
                if lane.get("paused")
                else fit_display(blocked, 22)
                if blocked
                else ""
            )
            if lane_state:
                segments.append((f"  ! {lane_state}", "magenta", None))
        return segments

    def _flow_lines(self, width: int) -> List[str]:
        """Visual task pools: node → GPU → running job → ordered lane queue."""
        self._reset_node_regions()
        snapshot = self._snapshot
        active = snapshot.get("jobs") or []
        job_map = self._flow_job_map(snapshot)
        lanes = snapshot.get("lanes") or []
        gpu_count = sum(len(node.get("gpus") or []) for node in self.nodes)
        running_count = len({job["id"] for job in active if job.get("state") == "running"})
        pending_count = len({job["id"] for job in active if job.get("state") == "pending"})

        title = (
            f"─ TASK FLOW · {len(self.nodes)}N {gpu_count}G · "
            f"R{running_count} Q{pending_count} "
        )
        lines = [self._pane_heading(
            title, width, scope_prefix="· ", unscoped_suffix="· ✓=success ◇=any-result ",
        )]

        lanes_by_gpu: Dict[Tuple[str, int], Dict[str, Any]] = {}
        for lane in lanes:
            for gpu_index in lane.get("gpu_ids") or []:
                lanes_by_gpu.setdefault((lane["node"], gpu_index), lane)
        running_by_gpu: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for job in active:
            if job.get("state") != "running" or not job.get("node"):
                continue
            for gpu_index in job.get("gpu_ids") or []:
                running_by_gpu.setdefault((job["node"], gpu_index), []).append(job)

        index_width = len(str(max(1, len(self.nodes))))
        for position, node in enumerate(self.nodes):
            node_name = node["name"]
            node_lanes = [lane for lane in lanes if lane.get("node") == node_name]
            node_queued = {
                job["id"]
                for lane in node_lanes
                for job in (lane.get("queued") or [])
            }
            node_running = {
                job["id"]
                for job in active
                if job.get("state") == "running" and job.get("node") == node_name
            }
            selected = self._node_is_selected(position, node_name)
            marker = "❯" if selected else " "
            dot, dot_style = self._node_health_dot(node)
            state = "drain" if not node.get("enabled") else node.get("state") or "unknown"
            header = [
                (f"{marker} ▾ [{position + 1:{index_width}d}] ", "cyan" if selected else "bright_black", None),
                (f"{dot} ", dot_style, None),
                (node_name, "bold", None),
                (
                    f"  {len(node.get('gpus') or [])} GPU · R{len(node_running)} · Q{len(node_queued)}",
                    "bright_black",
                    None,
                ),
                (f"  {state}", "red" if state == "down" else "yellow" if state == "drain" else "bright_black", None),
            ]
            if state == "down" and node.get("last_error"):
                header.append(
                    (
                        f" · ! {fit_display(node['last_error'], 28)}",
                        "red",
                        None,
                    )
                )
            header_row = len(lines)
            lines.append(self._flow_line(header, width, header_row))
            self._node_line_targets[header_row] = position

            for gpu in node.get("gpus") or []:
                gpu_index = gpu["index"]
                lane = lanes_by_gpu.get((node_name, gpu_index))
                lane_running = list((lane or {}).get("running") or [])
                observed_running = running_by_gpu.get((node_name, gpu_index), [])
                running = self._unique_flow_jobs(lane_running + observed_running)
                gpu_row = len(lines)
                lines.append(self._flow_line(
                    self._flow_gpu_segments(node, gpu, lane, running, width), width, gpu_row,
                ))
                # Job tokens were registered first and therefore win over this
                # whole-row GPU target when their regions overlap.
                self._node_gpu_regions.append(
                    (gpu_row, 0, width - 1, ("gpu", (position, gpu_index)))
                )
                self._node_line_targets[gpu_row] = position

        shared = sorted(
            [
                job
                for job in active
                if job.get("state") == "pending"
                and not job.get("lane")
                and job["gpus"] > 0
            ],
            key=self._priority_order,
        )
        if shared:
            segments = [
                ("  ANY GPU  ", "cyan", None),
                ("──▶ ", "bright_black", None),
                (f"{{ Q{len(shared)} · priority }}", "yellow", ("pool", "shared")),
            ]
            self._append_flow_queue_tokens(segments, shared, width, "shared")
            lines.append(self._flow_line(segments, width, len(lines)))

        cpu = [
            job
            for job in active
            if job["gpus"] <= 0
            and job.get("state") in ACTIVE_JOB_STATES
        ]
        if cpu:
            cpu_running = [job for job in cpu if job.get("state") == "running"]
            cpu_queued = sorted(
                [job for job in cpu if job.get("state") == "pending"],
                key=self._priority_order,
            )
            segments = [
                ("  CPU      ", "cyan", None),
                (self._flow_running_token(cpu_running, width), "green" if cpu_running else "bright_black", ("flow_job", cpu_running[0]["id"]) if cpu_running else None),
                (" ──▶ ", "bright_black", None),
                (f"{{ Q{len(cpu_queued)} }}", "yellow" if cpu_queued else "bright_black", ("pool", "cpu")),
            ]
            self._append_flow_queue_tokens(segments, cpu_queued, width, "cpu")
            lines.append(self._flow_line(segments, width, len(lines)))

        lines.extend(self._flow_dependency_lines(job_map, width, len(lines)))
        if not self.nodes and not shared and not cpu:
            lines.append(self._style("  (no active resources or jobs)", "bright_black"))
        return lines

    def _node_lines(self, width: int) -> List[str]:
        self._reset_node_regions()
        lines = [self._pane_heading(f"─ SERVERS ({len(self.nodes)}) ", width)]
        index_width = len(str(max(1, len(self.nodes))))
        for position, node in enumerate(self.nodes):
            if position:
                # Node rows are single lines now, so a thin rule is what keeps
                # neighbouring nodes from reading as one list.
                lines.append(self._style("┄" * width, "bright_black"))
            node_start = len(lines)
            block = self._node_block(
                node,
                width,
                self._node_is_selected(position, node["name"]),
                position=position,
                index_width=index_width,
            )
            lines.extend(block)
            for line_index in range(node_start, len(lines)):
                self._node_line_targets[line_index] = position
            self._node_gpu_regions.extend(
                self._gpu_click_regions(node, block, node_start, position, width)
            )
        return lines

    @staticmethod
    def _segments_width(segments) -> int:
        """Columns taken by (text, style) or (text, style, target) segments."""
        return sum(display_width(segment[0]) for segment in segments)

    def _node_one_line(
        self, head, middle_groups, tail, width: int, *, highlight: bool
    ) -> Optional[str]:
        """Everything about one node on a single line, or None if the width
        cannot take it — the caller then falls back to stacked lines."""
        segments = list(head)
        for group in middle_groups:
            segments.append(("  ", None))
            segments.extend(group)
        gap = width - self._segments_width(segments) - self._segments_width(tail)
        if gap < 2:
            return None
        segments.append((" " * gap, None))
        segments.extend(tail)
        return self._compose(segments, width, highlight=highlight)

    def _node_header_line(self, head, tail, width: int, *, highlight: bool) -> str:
        """The stacked layout's first line: name left, hostname and state
        right, truncating rather than refusing when the width is tight."""
        gap = max(
            1, width - self._segments_width(head) - self._segments_width(tail)
        )
        return self._compose(
            [*head, (" " * gap, None), *tail], width, highlight=highlight
        )

    def _node_block(
        self,
        node: Dict[str, Any],
        width: int,
        selected: bool,
        *,
        position: int,
        index_width: int,
    ) -> List[str]:
        state = node["state"]
        # An up node is the normal case and stays quiet; only trouble
        # (down, drain) earns colour.
        if not node["enabled"]:
            state, state_style = "drain", "yellow"
        else:
            state_style = "red" if state == "down" else "bright_black"
        dot, dot_style = self._node_health_dot(node)
        # The GPU model lives on the node line: nodes are almost always
        # homogeneous, so saying it once frees the grid cells to show nothing
        # but occupancy.
        models = list(dict.fromkeys(gpu.get("name") or "-" for gpu in node.get("gpus") or []))
        model_text = (
            f" · {len(node.get('gpus') or [])}× {'/'.join(models)}"
            if models
            else ""
        )
        marker = "❯" if selected else " "
        expand_icon = "▾" if node.get("gpus") else "▸"
        head = [
            (f"{marker} ", "cyan"),
            (f"{expand_icon} [{position + 1:{index_width}d}] ", "bright_black"),
            (f"{dot} ", dot_style),
            (node["name"], "bold"),
            (model_text, "bright_black"),
        ]
        tail = [
            (f"{node['hostname'] or ''}  ", "bright_black"),
            (state, state_style),
        ]

        if state == "down" and node.get("last_error"):
            error = [(f"! {node['last_error']}", "red")]
            line = self._node_one_line(
                head, [error], tail, width, highlight=selected
            )
            if line is not None:
                return [line]
            return [
                self._node_header_line(head, tail, width, highlight=selected),
                self._style(fit_display(f"    ! {node['last_error']}", width), "red"),
            ]

        if self.proc_view == "all":
            # The full drill-down: one line per GPU, one per process.
            block = [self._node_header_line(head, tail, width, highlight=selected)]
            for gpu in node["gpus"]:
                block.append(
                    self._compose(
                        self._gpu_segments(
                            gpu,
                            width,
                            selected=self._gpu_selected(node["name"], gpu["index"]),
                        ),
                        width,
                    )
                )
                block.extend(self._gpu_process_lines(gpu, width))
            return block

        running = self._running_job_ids_by_gpu(node)
        cells = [
            self._gpu_cell_segments(
                gpu,
                running.get(gpu["index"], []),
                fixed_width=False,
                selected=self._gpu_selected(node["name"], gpu["index"]),
            )
            for gpu in node.get("gpus") or []
        ]
        ext = (
            self._external_summary_segments(node)
            if self.proc_view == "summary"
            else []
        )
        # Squeeze the whole node onto one line, shedding parts only as the
        # width forces it: first the foreign-process summary drops to its own
        # line, then the GPU cells fall back to the stacked grid.
        if ext:
            line = self._node_one_line(
                head, cells + [ext], tail, width, highlight=selected
            )
            if line is not None:
                return [line]
        line = self._node_one_line(head, cells, tail, width, highlight=selected)
        block = [line] if line is not None else [
            self._node_header_line(head, tail, width, highlight=selected),
            *self._gpu_grid_lines(node, width),
        ]
        if ext:
            block.append(self._compose([("    ", None), *ext], width))
        return block

    def _gpu_click_regions(
        self,
        node: Dict[str, Any],
        block: List[str],
        row_offset: int,
        node_position: int,
        width: int,
    ) -> List[Tuple[int, int, int, Tuple[str, Any]]]:
        """Locate each rendered GPU cell in terminal display coordinates.

        A node may fit inline, fall back to a fixed grid, or use the full
        per-process row.  Deriving hit boxes from the finished lines keeps the
        mouse map aligned with all three layouts, including wide node names.
        """
        regions: List[Tuple[int, int, int, Tuple[str, Any]]] = []
        running = self._running_job_ids_by_gpu(node)
        plains = [self.term.strip_seqs(line) for line in block]
        for gpu in node.get("gpus") or []:
            gpu_index = gpu["index"]
            label = f"GPU{gpu_index}" if self.proc_view == "all" else f"G{gpu_index}"
            index_width = max(3, len(label))
            for relative_row, plain in enumerate(plains):
                if self.proc_view == "all":
                    prefix = f"    {label} "
                    character_start = 4 if plain.startswith(prefix) else -1
                else:
                    character_start = plain.find(label)
                    while character_start >= 0:
                        after = character_start + len(label)
                        bar_start = character_start + index_width
                        if (
                            (after >= len(plain) or not plain[after].isdigit())
                            and bar_start < len(plain)
                            and plain[bar_start] in "━─"
                        ):
                            break
                        character_start = plain.find(label, after)
                if character_start < 0:
                    continue
                start = display_width(plain[:character_start])
                if self.proc_view == "all":
                    cell_width = max(1, display_width(plain) - start)
                else:
                    cell_width = self._segments_width(
                        self._gpu_cell_segments(
                            gpu,
                            running.get(gpu_index, []),
                            fixed_width=relative_row != 0,
                            selected=False,
                        )
                    )
                end = min(width - 1, start + max(1, cell_width) - 1)
                regions.append(
                    (
                        row_offset + relative_row,
                        start,
                        end,
                        ("gpu", (node_position, gpu_index)),
                    )
                )
                break
        return regions

    # Plain columns one grid cell occupies: "G0 " + 10-column bar + " " +
    # 6-column used + "/" + 6-column total + " " + 5-column job ids.
    _GPU_CELL_WIDTH = 3 + 10 + 1 + 6 + 1 + 6 + 1 + 5
    _GPU_CELL_GAP = 3

    def _running_job_ids_by_gpu(self, node: Dict[str, Any]) -> Dict[int, List[int]]:
        """Which queue jobs are running on each of this node's GPUs."""
        running: Dict[int, List[int]] = {}
        for job in self._snapshot.get("jobs") or []:
            if job.get("state") != "running" or job.get("node") != node["name"]:
                continue
            for gpu_index in job.get("gpu_ids") or []:
                running.setdefault(gpu_index, []).append(job["id"])
        return running

    def _gpu_cell_segments(
        self,
        gpu: Dict[str, Any],
        running_ids: List[int],
        *,
        fixed_width: bool = True,
        selected: bool = False,
    ) -> List[Tuple[str, Optional[str]]]:
        """One GPU as a grid cell: index, bar, used/total, jobs.

        The bar keeps the pane's one legend - foreign memory (yellow),
        queue reservations (cyan), free (dim). The used amount carries the
        scarcity colour, a `~` before it means the split is inferred (a
        blind driver), and the tail names the queue jobs running here.

        Fixed-width cells line up under each other in the stacked grid;
        inline on a single node row there is nothing to line up with, so
        `fixed_width=False` drops the padding instead of carrying it.
        """
        used_style = _free_style(gpu["free_mb"])
        used_text = format_mb(gpu["mem_used_mb"])
        if gpu.get("attribution") == "blind":
            used_text = "~" + used_text
            used_style = used_style or "yellow"
        ids_text = ""
        if running_ids:
            ids_text = "#" + join_ids(running_ids)
            if display_width(ids_text) > 5:
                ids_text = f"#{running_ids[0]}+{len(running_ids) - 1}"
        index_label = f"G{gpu['index']}"
        segments: List[Tuple[str, Optional[str]]] = [
            (f"{index_label:<3}", "cyan" if selected else "bright_black"),
        ]
        segments.extend(self._memory_bar(gpu, 10))
        segments.append((" ", None))
        if fixed_width:
            segments.append((f"{used_text:>6}", used_style))
            segments.append(("/", "bright_black"))
            segments.append((f"{format_mb(gpu['mem_total_mb']):<6}", "bright_black"))
            segments.append((" ", None))
            segments.append((f"{fit_display(ids_text, 5):<5}", "cyan"))
        else:
            segments.append((used_text, used_style))
            segments.append(("/", "bright_black"))
            segments.append((format_mb(gpu["mem_total_mb"]), "bright_black"))
            if ids_text:
                segments.append((" ", None))
                segments.append((ids_text, "cyan"))
        return segments

    @staticmethod
    def _memory_bar(gpu: Dict[str, Any], width: int) -> List[Tuple[str, str]]:
        """Foreign memory (yellow), then queue reservations (cyan), then free."""
        total = max(1, gpu["mem_total_mb"])
        return smooth_bar(
            width,
            (
                (gpu["external_mem_mb"] / total, "yellow"),
                (gpu["reserved_mb"] / total, "cyan"),
            ),
        )

    def _gpu_grid_lines(self, node: Dict[str, Any], width: int) -> List[str]:
        """Lay the node's GPUs out several to a line instead of one each."""
        gpus = node.get("gpus") or []
        if not gpus:
            return []
        running = self._running_job_ids_by_gpu(node)
        indent = 4
        per_row = max(
            1,
            (width - indent + self._GPU_CELL_GAP)
            // (self._GPU_CELL_WIDTH + self._GPU_CELL_GAP),
        )
        lines = []
        for start in range(0, len(gpus), per_row):
            segments: List[Tuple[str, Optional[str]]] = [(" " * indent, None)]
            for offset, gpu in enumerate(gpus[start : start + per_row]):
                if offset:
                    segments.append((" " * self._GPU_CELL_GAP, None))
                segments.extend(
                    self._gpu_cell_segments(
                        gpu,
                        running.get(gpu["index"], []),
                        selected=self._gpu_selected(node["name"], gpu["index"]),
                    )
                )
            lines.append(self._compose(segments, width))
        return lines

    def _external_summary_segments(
        self, node: Dict[str, Any]
    ) -> List[Tuple[str, Optional[str]]]:
        """The card's foreign occupants as one run of segments, biggest first.

        These processes are why a queued job is waiting, so they stay
        visible by default - inline on the node's line when it fits, on a
        single summary line below it otherwise. Empty when there is nothing
        foreign to report.
        """
        entries = []
        multi_gpu = len(node.get("gpus") or []) > 1
        for gpu in node.get("gpus") or []:
            if gpu.get("attribution") == "blind":
                continue
            for process in gpu.get("processes") or []:
                entry = GpuProcess.from_dict(process)
                if entry.managed:
                    continue
                entries.append((entry.mem_mb or 0, gpu["index"], entry))
        if not entries:
            return []
        entries.sort(key=lambda item: (-item[0], item[1]))
        segments: List[Tuple[str, Optional[str]]] = [("ext ", "bright_black")]
        shown = entries[:PROC_SUMMARY_LIMIT + 1]
        for index, (mem_mb, gpu_index, entry) in enumerate(shown):
            if index:
                segments.append((" · ", "bright_black"))
            if multi_gpu:
                segments.append((f"G{gpu_index} ", "bright_black"))
            segments.append((f"{entry.username or '-'} ", None))
            segments.append((format_mb(mem_mb), "yellow"))
            segments.append(
                (f" {fit_display(entry.name or str(entry.pid), 18)}", "bright_black")
            )
        if len(entries) > len(shown):
            segments.append((f" · +{len(entries) - len(shown)} more", "bright_black"))
        return segments

    def _gpu_segments(
        self, gpu: Dict[str, Any], width: int, *, selected: bool = False
    ) -> List[Tuple[str, Optional[str]]]:
        """One GPU as a btop-style line: temp, util, and a memory bar whose
        segments say *whose* memory it is - foreign processes (yellow), this
        queue's reservations (cyan), free (dim)."""
        bar_width = 20 if width >= 110 else 10
        external = max(0, gpu["external_mem_mb"])
        reserved = max(0, gpu["reserved_mb"])

        # Quiet by default: a healthy number is grey, colour appears only once
        # a value is worth a second look.
        util = gpu["util_percent"]
        util_text = f"{util:>3}%" if util is not None else "  -%"
        util_style = (
            "red" if util is not None and util >= 90
            else "yellow" if util is not None and util >= 50
            else "bright_black"
        )
        temp = gpu.get("temperature_c")
        temp_text = f"{temp:>3}°" if temp is not None else "  -°"
        temp_style = (
            "red" if temp is not None and temp >= 85
            else "yellow" if temp is not None and temp >= 70
            else "bright_black"
        )
        free_style = _free_style(gpu["free_mb"])
        source = gpu_source_label(gpu)
        name_width = 20 if width >= 100 else 14
        segments: List[Tuple[str, Optional[str]]] = [
            (f"    GPU{gpu['index']} ", "cyan" if selected else "bright_black"),
            (pad_display(fit_display(gpu["name"] or "-", name_width), name_width + 1), None),
            (temp_text + " ", temp_style),
            (util_text + " ", util_style),
            # One continuous line - heavy where memory is spoken for, dim where
            # it is free - instead of a stack of block glyphs.
            *self._memory_bar(gpu, bar_width),
            (" ", "bright_black"),
            (f"free {format_mb(gpu['free_mb']):>6}", free_style),
        ]
        # Whole-card occupancy: what is actually on the GPU matters even when
        # none of it came from this queue.
        if width >= 120:
            segments.append(
                (
                    f"  use {format_mb(gpu['mem_used_mb'])}/{format_mb(gpu['mem_total_mb'])}",
                    "bright_black",
                )
            )
        segments.append(
            (
                f"  ext {format_mb(external)}·{source}"
                f"  res {format_mb(reserved)}"
                f"  jobs {gpu['queue_jobs']}",
                "bright_black",
            )
        )
        return segments

    def _gpu_process_lines(self, gpu: Dict[str, Any], width: int) -> List[str]:
        """Name every process on the card, managed and unmanaged, so a full
        GPU explains itself."""
        blind = gpu.get("attribution") == "blind"
        lines = []
        if blind:
            lines.append(self._style(
                fit_display(
                    f"        · ~{format_mb(gpu['external_mem_mb'])} of "
                    f"{format_mb(gpu['mem_used_mb'])} in use, this driver "
                    "reports no per-process memory",
                    width,
                ),
                "yellow",
            ))
        for process in gpu.get("processes") or []:
            entry = GpuProcess.from_dict(process)
            if blind:
                columns = [
                    (f"        · pid {entry.pid}  ", "bright_black"),
                    (pad_display(fit_display(entry.name or '-', 26), 26) + "  ", None),
                ]
            else:
                columns = [
                    (f"        · {format_mb(entry.mem_mb):>6}  ", "bright_black"),
                    (pad_display(fit_display(entry.name or str(entry.pid), 26), 26) + "  ", None),
                    (pad_display(fit_display(entry.username or '-', 10), 10) + "  ", "bright_black"),
                ]
            # Another queue's job is named: the card is not simply "taken".
            owner = entry.owner if entry.managed or entry.queue else "unmanaged"
            lines.append(self._compose([*columns, (owner, "cyan" if entry.managed else "yellow")], width))
        return lines

    @staticmethod
    def _cell(text: str, size: int, *, right: bool) -> str:
        """One fixed-width column cell plus its separator space."""
        text = fit_display(text, size)
        pad = " " * (size - display_width(text))
        return (pad + text if right else text + pad) + " "

    def _job_cell_style(self, job: Dict[str, Any], column: str) -> Optional[str]:
        """tokscale-style colouring: each column keeps one colour, and rows
        that are already finished fade out so the live ones carry the eye."""
        if column == "ST":
            return STATE_STYLE.get(display_state(job))
        if job["state"] not in ACTIVE_JOB_STATES:
            if column == "RC" and job.get("exit_code"):
                return "red"
            return "bright_black"
        return {
            "PRI": "yellow" if job.get("priority") else "bright_black",
            "NODE": "bright_black",
            "GPU": "bright_black",
            "VRAM": "green",
            "USED": "magenta",
            "TIME": "bright_black",
            "RC": "bright_black",
        }.get(column)

    @staticmethod
    def _dependency_wait_reason(job: Dict[str, Any], job_map) -> str:
        """Why dependencies hold this job back, or "" when they do not."""
        for field, required in (("depends_on", "succeeds"), ("depends_any", "finishes")):
            waiting = []
            for dep_id in job.get(field) or []:
                state = job_map.get(dep_id, {}).get("state")
                if not state:
                    return f"Dependency #{dep_id} status unavailable"
                finished = state in TERMINAL_JOB_STATES
                if field == "depends_on" and finished and state != "completed":
                    return f"Dependency #{dep_id} {state}"
                if not (state == "completed" if field == "depends_on" else finished):
                    waiting.append(f"#{dep_id}")
            if waiting:
                return f"After {', '.join(waiting)} {required}"
        return ""

    def _overview_job_info(self, job, job_map, lanes):
        """Location and a useful explanation, without guessing scheduler state."""
        lane = lanes.get(job.get("lane"), {})
        pending = job.get("state") == "pending"
        if pending:
            node = lane.get("node") or requested_place(job)
            gpu_ids = lane.get("gpu_ids") or []
            if not lane and job.get("gpu_constraint"):
                node, gpu_ids = job.get("node_constraint"), job["gpu_constraint"]
        else:
            node = job.get("node")
            gpu_ids = job.get("gpu_ids") or []
        place = str(node or ("CPU" if not job.get("gpus") else "Any GPU"))
        if gpu_ids:
            place += " · GPU " + join_ids(gpu_ids)

        if pending:
            position = ""
            if job.get("lane"):
                # A position belongs to this lane only; there is no global
                # execution order across independent GPUs.
                slot = self._lane_position(job, job_map)
                if slot is not None:
                    position = f"Lane position {slot[0]}"
            if job.get("held") or job.get("held_reason"):
                reason = job.get("held_reason") or "Waiting for release"
            elif lane.get("paused"):
                reason = "Queue paused"
            else:
                reason = (
                    self._dependency_wait_reason(job, job_map)
                    or (str(lane["blocked"]) if lane.get("blocked") else "")
                    or position
                    or "Waiting for scheduling"
                )
            if position and position != reason:
                reason = f"{reason} · {position}"
            return place, " ".join(str(reason).split())

        elapsed = job.get("elapsed_s")
        elapsed = format_duration(elapsed) if elapsed is not None else ""
        progress = " ".join(str(job.get("progress") or "").split())
        if job.get("state") == "running":
            return place, " · ".join(part for part in (elapsed, progress) if part) or "Starting"
        if job.get("last_error"):
            return place, " ".join(str(job["last_error"]).split())
        result = "Completed" if job.get("state") == "completed" else job.get("state", "")
        if job.get("exit_code") is not None and job["exit_code"] != 0:
            result = f"Exit code {job['exit_code']}"
        return place, " · ".join(part for part in (result, elapsed) if part)

    def _overview_job_lines(self, width: int, height: int) -> List[str]:
        self._job_line_targets = {}
        self._job_header_regions = []
        scope = self._scope_label()
        title = f"─ JOBS ({len(self.jobs)}) · " + (
            self._scope_description() if scope else FILTER_TITLES[self.filter]
        )
        button = f"[Sort: {SORT_TITLES[self.sort_key]} {'↑' if self.sort_reverse else '↓'}]"
        button_start = max(0, width - display_width(button))
        heading = pad_display(fit_display(title, max(0, button_start - 1)), button_start)
        lines = [self._compose([
            (heading, "bold_cyan" if self.focus == "jobs" else "bright_black"),
            (button, "cyan"),
        ], width)]
        self._job_header_regions.append((0, button_start, width - 1, ("menu", "sort")))

        narrow = width < 72
        name_width = min(28, max(18, width // 4))
        place_width = 24 if width >= 100 else 18
        columns = [("JOB", name_width, "name"), ("STATUS", 10, "state"),
                   ("WHERE", place_width, "node")]
        if narrow:
            columns = [("STATUS", 10, "state"), ("JOB", max(1, width - 14), "name")]
        segments = [("  ", None)]
        column = 2
        for label, size, key in columns:
            segments.append((self._cell(label, size, right=False), TABLE_HEADER_STYLE))
            if column < width:
                self._job_header_regions.append((1, column, min(width - 1, column + size), ("sort", key)))
            column += size + 1
            if not narrow:
                segments.append(("│ ", "bright_black"))
                column += 2
        if not narrow:
            segments.append(("PROGRESS / WAIT", TABLE_HEADER_STYLE))
        lines.append(self._compose(segments, width))
        if not self.jobs:
            message = "No jobs in this view" if scope or self.filter != "active" else "No active jobs"
            lines.append(self._style(fit_display(f"  {message}", width), "bright_black"))
            return lines[:height]

        row_height = 2 if narrow else 1
        row_budget = max(1, height - len(lines))
        capacity = max(1, row_budget // row_height)
        if len(self.jobs) > capacity:
            capacity = max(1, (row_budget - 1) // row_height)
        start = max(0, min(self.job_index - capacity // 2, len(self.jobs) - capacity))
        end = min(len(self.jobs), start + capacity)
        job_map = self._flow_job_map(self._snapshot)
        lanes = {lane["name"]: lane for lane in self._snapshot.get("lanes") or []}
        for position in range(start, end):
            job = self.jobs[position]
            state = display_state(job)
            name = f"#{job['id']} {job.get('name') or 'Untitled'}"
            place, info = self._overview_job_info(job, job_map, lanes)
            current = position == self.job_index
            selected = current and self.focus == "jobs"
            marker = ("▼ " if self.show_detail else "❯ ") if current else "  "
            values = {"JOB": name, "STATUS": STATUS_LABELS.get(state, state), "WHERE": place}
            segments = [(marker, "cyan")]
            for label, size, _key in columns:
                style = STATE_STYLE.get(state) if label == "STATUS" else (
                    "bright_black" if label == "WHERE" else None
                )
                segments.append((self._cell(values[label], size, right=False), style))
                if not narrow:
                    segments.append(("│ ", "bright_black"))
            if not narrow:
                segments.append((info, "cyan" if job.get("progress") and state == "running" else "bright_black"))
            self._job_line_targets[len(lines)] = position
            lines.append(self._compose(segments, width, highlight=selected))
            if narrow and len(lines) < height:
                # Keep the reason before the location so it survives clipping.
                self._job_line_targets[len(lines)] = position
                lines.append(self._compose([("  ", None), (info, "bright_black"),
                                            (f" · {place}", "bright_black")], width, highlight=selected))
        if (start or end < len(self.jobs)) and len(lines) < height:
            lines.append(self._style(fit_display(
                f"  {start + 1}–{end} / {len(self.jobs)} jobs · ↑/↓ or scroll", width,
            ), "bright_black"))
        return lines[:height]

    def _job_lines(self, width: int, height: int) -> List[str]:
        if self.resource_view == "overview":
            return self._overview_job_lines(width, height)
        self._job_line_targets = {}
        self._job_header_regions = []
        order = "▲" if self.sort_reverse else "▼"
        scope = self._scope_label()
        scope_text = f" · {self._scope_description()}" if scope else ""
        title = f"─ JOBS ({len(self.jobs)}){scope_text} ── "
        sort_label = f"sort {self.sort_key}{order}"
        self._job_header_regions.append(
            (
                0,
                display_width(title),
                display_width(title) + display_width(sort_label) - 1,
                ("sort", None),
            )
        )
        rule = title + sort_label + " "
        lines = [
            self._compose(
                [
                    (title, "bold_cyan" if self.focus == "jobs" else "bright_black"),
                    (sort_label, "cyan"),
                    (" " + "─" * max(0, width - display_width(rule) - 1), "bright_black"),
                ],
                width,
            )
        ]
        columns = JOB_COLUMNS
        if width < 100:
            columns = [column for column in columns if column[0] not in ("USED", "NODE")]
        used = sum(size + 1 for _, size, _ in columns)
        command_width = max(10, width - used - 2)
        # A job that reports its own progress is being watched for exactly that,
        # so the last column names whichever of the two it will show.
        any_progress = any(job.get("progress") for job in self.jobs)
        last_column = "PROGRESS / COMMAND" if any_progress else "COMMAND"
        header_segments: List[Tuple[str, Optional[str]]] = [(" ", None)]
        column_start = 1
        for name, size, sort_key in columns:
            label = f"{name}{order}" if sort_key and sort_key == self.sort_key else name
            if sort_key:
                self._job_header_regions.append(
                    (1, column_start, column_start + size, ("sort", sort_key))
                )
            header_segments.append(
                (
                    self._cell(label, size, right=name in RIGHT_ALIGNED_COLUMNS),
                    TABLE_HEADER_STYLE,
                )
            )
            column_start += size + 1
        header_segments.append((last_column, TABLE_HEADER_STYLE))
        lines.append(self._compose(header_segments, width))

        if not self.jobs:
            empty = (
                f"  (no jobs {self._scope_description()})"
                if scope
                else "  (no jobs match this filter)"
            )
            lines.append(self._style(fit_display(empty, width), "bright_black"))
            return lines

        # Reserve a row for the hidden-count indicator when the table cannot
        # show every job. This keeps the pane within its assigned height.
        row_budget = max(1, height - 2)
        rows = max(1, height - 3) if len(self.jobs) > row_budget else row_budget
        start = max(0, min(self.job_index - rows // 2, len(self.jobs) - rows))
        for position in range(start, min(len(self.jobs), start + rows)):
            job = self.jobs[position]
            values = {
                "ID": str(job["id"]),
                "ST": STATE_BADGE.get(display_state(job), display_state(job)),
                "PRI": str(job.get("priority") or 0),
                "NAME": job["name"] or "-",
                **job_cells(job),
            }
            # What the job says about itself beats the command line it was
            # started with; `▸` marks which one is on screen.
            progress = job.get("progress")
            if progress:
                tail, tail_style = f"▸ {' '.join(progress.split())}", "cyan"
            else:
                tail = " ".join(job["command"].split())
                tail_style = (
                    "bright_black"
                    if job["state"] not in ACTIVE_JOB_STATES
                    else None
                )
            current = position == self.job_index
            selected = self.focus == "jobs" and current
            # Full-size triangles in the accent colour: the small ▸/▾ pair is
            # indistinguishable at ordinary font sizes.
            marker = ("▼" if self.show_detail else "▶") if current else " "
            segments: List[Tuple[str, Optional[str]]] = [(marker, "cyan")]
            segments.extend(
                (
                    self._cell(values[name], size, right=name in RIGHT_ALIGNED_COLUMNS),
                    self._job_cell_style(job, name),
                )
                for name, size, _ in columns
            )
            segments.append((fit_display(tail, command_width), tail_style))
            lines.append(self._compose(segments, width, highlight=selected))
            self._job_line_targets[len(lines) - 1] = position
        if start + rows < len(self.jobs):
            lines.append(
                self._style(f"  … {len(self.jobs) - start - rows} more", "bright_black")
            )
        return lines

    def _sync_detail_selection(self) -> None:
        job = self.selected_job()
        job_id = job["id"] if job else None
        if job_id != self._detail_job_id:
            self._detail_job_id = job_id
            self.detail_page = 0
            self.detail_pages = 1
            self.log_offset = 0

    def _collapsed_detail_line(self, width: int) -> Optional[str]:
        job = self.selected_job()
        if job is None:
            return None
        if self.resource_view == "overview":
            # Detail already has a visible button. Give this row to the list.
            return None
        return self._rule(f"─ ▶ JOB {job['id']} DETAIL HIDDEN · Enter to show ", width)

    def _detail_lines(self, state: Dict[str, Any], width: int, height: int) -> List[str]:
        job = self.selected_job()
        if job is None or height < 3:
            return []
        if self.show_log:
            self.detail_page = 0
            self.detail_pages = 1
            fetched = state["log_job"] == job["id"]
            text = state["log_text"] if fetched else ""
            if not text:
                self.log_offset = 0
                self._log_max_offset = 0
                return [
                    self._rule(f"─ LOG job {job['id']} [tail] ", width),
                    self._style("  (no output yet)" if fetched else "  (fetching…)", "bright_black"),
                ]
            log_lines = text.rstrip("\n").splitlines()
            self._log_page_height = max(1, height - 1)
            self._log_max_offset = max(0, len(log_lines) - self._log_page_height)
            self.log_offset = max(0, min(self.log_offset, self._log_max_offset))
            where = f"{self.log_offset} line(s) above tail" if self.log_offset else "tail"
            end = len(log_lines) - self.log_offset
            body = log_lines[max(0, end - self._log_page_height):end]
            return [
                self._rule(f"─ LOG job {job['id']} [{where}] ", width),
                *("  " + fit_display(line, width - 2) for line in body),
            ]

        job_map = self._flow_job_map(self._snapshot)
        content: List[str] = []
        pieces = [
            f"name {job['name'] or '-'}",
            f"state {display_state(job)}",
            f"request gpus={job['gpus']} vram={format_mb(job['vram_mb'])}",
            f"node {job['node'] or requested_place(job) or 'any'}",
            f"pid {job['remote_pid'] or '-'}",
            f"submitter {job['submitter'] or '-'}",
        ]
        content.extend(wrap_display("  " + "   ".join(pieces), width))
        content.extend(self._field_lines("cmd", job["command"], width))
        if job.get("workdir"):
            content.extend(self._field_lines("cwd", job["workdir"], width))
        if self.resource_view == "overview":
            metrics = [f"priority {job.get('priority') or 0}"]
            if job.get("elapsed_s") is not None and job.get("state") != "pending":
                metrics.append(f"runtime {format_duration(job['elapsed_s'])}")
            if job.get("gpu_mem_mb") is not None:
                metrics.append(f"GPU memory used {format_mb(job['gpu_mem_mb'])}")
            if job.get("exit_code") is not None:
                metrics.append(f"exit code {job['exit_code']}")
            content.extend(self._field_lines("stats", " · ".join(metrics), width))
            if job.get("state") == "pending":
                _place, reason = self._overview_job_info(
                    job, job_map,
                    {lane["name"]: lane for lane in self._snapshot.get("lanes") or []},
                )
                content.extend(self._field_lines("wait", reason, width, style="yellow"))
        if job.get("lane"):
            slot = self._lane_position(job, job_map)
            position = f" · queued position {slot[0]}/{slot[1]}" if slot is not None else ""
            content.extend(self._field_lines("lane", job["lane"] + position, width))
        for field, label in (("depends_on", "after"), ("depends_any", "any")):
            for dep_id in job.get(field) or []:
                upstream = job_map.get(dep_id)
                dep_state = display_state(upstream) if upstream else "not in snapshot"
                requirement = "success" if field == "depends_on" else "any terminal result"
                content.extend(self._field_lines(label, f"#{dep_id} · {dep_state} · requires {requirement}", width))
        if job.get("progress"):
            content.extend(
                self._field_lines(
                    "live",
                    " ".join(job["progress"].split()),
                    width,
                    style="cyan",
                )
            )
        if job.get("held_reason"):
            content.extend(
                self._field_lines(
                    "held",
                    f"{job['held_reason']} — nvidb job release {job['id']}",
                    width,
                    style="magenta",
                )
            )
        if job.get("notes"):
            content.extend(self._field_lines("note", job["notes"], width))
        if job.get("last_error"):
            content.extend(
                self._field_lines("err", job["last_error"], width, style="red")
            )
        if job.get("result") is not None:
            content.extend(
                self._field_lines(
                    "out",
                    json.dumps(job["result"], ensure_ascii=False),
                    width,
                )
            )

        page_height = max(1, height - 1)
        self.detail_pages = max(1, (len(content) + page_height - 1) // page_height)
        self.detail_page = max(0, min(self.detail_page, self.detail_pages - 1))
        title = f"─ ▼ JOB {job['id']} DETAIL"
        if self.detail_pages > 1:
            title += f" [{self.detail_page + 1}/{self.detail_pages} · [/] page]"
        start = self.detail_page * page_height
        return [self._rule(title + " ", width), *content[start : start + page_height]]

    def _add_click_regions(self, regions, base_row: int, shown_rows: int, width: int) -> None:
        """Place a pane's (row, start, end, target) hit boxes on the screen,
        dropping rows clipped from the pane and columns past the edge."""
        for row, start, end, target in regions:
            if row < shown_rows and start < width:
                self._click_regions.append((base_row + row, start, min(end, width - 1), target))

    def _claim_rows(self, start: int, count: int, target, line_targets=None, kind=None) -> None:
        """Give `count` rows a pane target, then let `line_targets` (pane row ->
        position) override single rows with `(kind, position)`."""
        for row in range(start, start + count):
            self._row_targets[row] = target
        for relative_row, position in (line_targets or {}).items():
            if relative_row < count:
                self._row_targets[start + relative_row] = (kind, position)

    def _place_job_lines(self, lines: List[str], job_lines: List[str], width: int) -> None:
        job_start = len(lines)
        lines.extend(job_lines)
        self._claim_rows(job_start, len(job_lines), ("pane", "jobs"), self._job_line_targets, "job")
        self._add_click_regions(self._job_header_regions, job_start, len(job_lines), width)

    def _footer_control(self, command: Command, state: Dict[str, Any]):
        """Return the current label and target for one registered command."""
        if self.focus not in command.contexts:
            return None
        job = self.selected_job()
        node = self.selected_node()
        name = command.name
        label = None
        style = "bright_black"
        value = command.value

        if name == "job_detail" and job is not None:
            label = f"Enter {'hide' if self.show_detail else 'show'} detail"
            style = "cyan" if self.show_detail else "bright_black"
        elif name == "cancel" and job is not None and job["state"] in ACTIVE_JOB_STATES:
            confirming = bool(
                self.pending_confirm
                and self.pending_confirm[0] == "cancel"
                and self.pending_confirm[1] == job["id"]
            )
            label = "c confirm cancel" if confirming else "c cancel"
            style = "red" if confirming else "yellow"
        elif name == "requeue" and job is not None and job["state"] in TERMINAL_JOB_STATES:
            label, style = "r requeue", "yellow"
        elif name == "log" and job is not None:
            label = f"L log:{'on' if self.show_log else 'off'}"
            style = "cyan" if self.show_log else "bright_black"
        elif name == "priority_up" and job is not None and job["state"] in ACTIVE_JOB_STATES:
            label, style = f"+ pri:{job.get('priority') or 0}", "cyan"
        elif name == "priority_down" and job is not None and job["state"] in ACTIVE_JOB_STATES:
            label, style = "-", "cyan"
        elif name in ("queue_up", "queue_down") and job is not None and job["state"] == "pending":
            label, style = ("K ▲queue" if value < 0 else "J ▼"), "cyan"
        elif name == "node_toggle" and node is not None:
            node_name = fit_display(node["name"], 12)
            label = f"d {'resume' if not node['enabled'] else 'drain'}:{node_name}"
            style = "green" if not node["enabled"] else "yellow"
        elif name == "scope_all" and self._scope_label() is not None:
            label, style = "x all jobs", "cyan"
        elif name == "switch_pane":
            label, style = (
                f"Tab {'nodes' if self.focus == 'jobs' else 'jobs'}",
                "cyan",
            )
        elif name == "help":
            label = "? help"
        elif name == "quit":
            label = "q quit"
        elif name == "filter":
            label = f"f filter:{self.filter}"
        elif name == "sort":
            label = f"s sort:{self.sort_key}{'▲' if self.sort_reverse else '▼'}"
        elif name == "resource_view":
            label = f"v view:{self.resource_view}"
        elif name == "process_view":
            label = f"p procs:{self.proc_view}"
        elif name == "tick":
            label = "t tick"
        elif name == "auto_tick":
            label = f"a auto:{'on' if state['auto_tick'] else 'off'}"
            value = not state["auto_tick"]
            style = "cyan" if state["auto_tick"] else "yellow"
        elif name == "theme":
            label = f"T theme:{self.theme}"
        elif name == "acknowledge":
            total = self._open_alert_total(state["snapshot"])
            if total:
                label, style = f"A ack:{total}", "red"

        if label is None:
            return None
        menu = {"filter": "filter", "sort": "sort", "resource_view": "view"}.get(name)
        if menu is not None:
            return (label + " ▾", "menu", menu, "cyan")
        return (label, command.action, value, style)

    def _footer_lines(
        self,
        state: Dict[str, Any],
        width: int,
        *,
        max_rows: int = 2,
    ) -> List[str]:
        """Render only actions that apply to the focused pane.

        The bar is capped so controls cannot push the selected data off a
        short screen.  Less common actions remain documented in ``?`` help.
        """
        lines: List[str] = []
        self._footer_regions = []
        if self.pending_confirm:
            action, job_id, _ = self.pending_confirm
            if self.resource_view == "overview":
                message = f" {action.title()} #{job_id}? Confirm or Esc back"
            else:
                message = (
                    f" press {action[0]} again or click confirm to {action} job "
                    f"{job_id} (Esc cancels)"
                )
            lines.append(self._style(fit_display(message, width), "yellow"))
        elif state["error"]:
            lines.append(
                self._style(fit_display(f" ! {state['error']}", width), "red")
            )
        elif state["notice"]:
            message, style = state["notice"]
            lines.append(self._style(fit_display(f" {message}", width), style))

        remaining_rows = max(0, max_rows - len(lines))
        if not remaining_rows:
            return lines[:max_rows]
        # A simpler action bar must still explain how to operate the screen
        # without a mouse. Reserve its second row for navigation; confirmations
        # and worker notices use that row until they are dismissed.
        show_key_hint = self.resource_view == "overview" and not lines and remaining_rows >= 2
        if show_key_hint:
            remaining_rows -= 1
        controls = [
            control
            for command in FOOTER_COMMANDS
            if (control := self._footer_control(command, state)) is not None
        ]
        extra_controls = []
        if self.resource_view == "overview":
            header_targets = {target for _row, _start, _end, target in self._header_regions}
            primary_targets = [
                ("detail", None), ("log", None), ("cancel", None),
                ("requeue", None), ("scope_all", None),
            ]
            if ("menu", "view") not in header_targets:
                # Keep the view switch reachable when the header is too narrow.
                primary_targets.insert(0, ("menu", "view"))
            if self.pending_confirm:
                primary_targets.remove(("cancel", None))
                primary_targets.insert(0, ("cancel", None))
            primary = []
            for target in primary_targets:
                control = next((item for item in controls if item[1:3] == target), None)
                if control is None:
                    continue
                label, kind, value, style = control
                if kind == "detail":
                    label = "Enter hide details" if self.show_detail else "Enter details"
                elif kind == "log":
                    label = "L hide logs" if self.show_log else "L logs"
                elif kind == "cancel" and self.pending_confirm:
                    label = "Confirm"
                elif target == ("menu", "view"):
                    label = "View ▾"
                primary.append((label, kind, value, style))
            extra_controls = [
                item for item in controls
                if item[1:3] not in primary_targets and item[1:3] not in header_targets
            ]
            extra_controls.extend(self._overview_header_overflow)
            controls = [*primary, ("More…", "menu", "actions", "cyan")]
        control_offset = len(lines)
        control_lines, control_regions, overflow = action_bar(
            controls, width, self._style, max_rows=remaining_rows,
        )
        self._overflow_controls = []
        seen = set()
        visible_targets = {target for _row, _start, _end, target in control_regions}
        for control in [*overflow, *extra_controls]:
            target = control[1:3]
            if target == ("menu", "actions") or target in seen or target in visible_targets:
                continue
            self._overflow_controls.append(control)
            seen.add(target)
        lines.extend(control_lines)
        self._footer_regions = [
            (line + control_offset, start, end, target)
            for line, start, end, target in control_regions
        ]
        if show_key_hint:
            if width >= 78:
                hint = "↑/↓ or j/k select · Enter details · Tab servers · m more · ? help · q quit"
            elif width >= 58:
                hint = "↑↓/jk select · Enter details · Tab servers · m more · ? · q"
            elif width >= 40:
                hint = "↑↓/jk · Enter · Tab · m more · ? · q"
            elif width >= 30:
                hint = "↑↓/jk move · Enter · m · ? · q"
            else:
                hint = "↑↓/jk Enter m ? q"
            lines.append(self._style(fit_display(hint, width), "bright_black"))
        return lines

    def _help_lines(self, width: int, height: int) -> List[str]:
        rows = [
            (command.help_key, command.description)
            for command in COMMANDS
            if self.focus in command.contexts
            and command.help_key is not None
            and command.description is not None
        ]
        if self.focus == "jobs":
            rows.append(("Mouse job", "Select a job; click it again for detail"))
        else:
            rows.extend(
                [
                    ("Mouse server", "Show jobs running on that server"),
                    ("Mouse GPU", "Show jobs running on that GPU"),
                    ("Mouse pool/+N", "Open the complete queued task list"),
                    ("GPU bar", "amber: others · teal: queue · dim: free"),
                ]
            )

        title = self._style("─ HELP " + "─" * max(0, width - 7), "bright_black")
        body = [line for key, description in rows
                for line in wrap_display(f"  {key:<16}{description}", width)]
        self._help_page_size = max(1, height - 2)
        self._help_max_offset = max(0, len(body) - self._help_page_size)
        self.help_offset = max(0, min(self.help_offset, self._help_max_offset))
        end = min(len(body), self.help_offset + self._help_page_size)
        close = self._style(fit_display(
            f" {self.help_offset + 1}-{end}/{len(body)} · j/k, PgUp/PgDn scroll · ?/Esc close", width
        ), "bright_black")
        return [title, *body[self.help_offset:end], close][:height]

    def _scroll_help(self, delta: int) -> None:
        self.help_offset = max(0, min(self.help_offset + delta, self._help_max_offset))

    def _resource_viewport(
        self,
        lines: List[str],
        budget: int,
        width: int,
    ) -> List[str]:
        """Scroll every resource row, or follow the selected node/GPU."""
        budget = max(0, budget)
        self._resource_content_size = max(0, len(lines) - 1)
        self._resource_page_size = max(1, budget - 2)
        if len(lines) <= budget:
            self._resource_start = 0
            self._resource_scroll = None
            return lines
        if budget == 0:
            self._reset_node_regions()
            return []
        if budget == 1:
            self._node_line_targets = {}
            self._node_gpu_regions = []
            self._node_header_regions = [
                region for region in self._node_header_regions if region[0] == 0
            ]
            return lines[:1]

        content_size = len(lines) - 1
        selected_rows = [
            row
            for row, position in self._node_line_targets.items()
            if position == self.node_index and row > 0
        ]
        gpu_rows = [
            row for row, _start, _end, target in self._node_gpu_regions
            if target == ("gpu", (self.node_index, self._cursor_gpu))
        ]
        if gpu_rows:
            selected_rows = gpu_rows
        anchor = (min(selected_rows) - 1) if selected_rows else 0
        data_rows = self._resource_page_size
        requested = (
            anchor - data_rows // 2
            if self._resource_scroll is None else self._resource_scroll
        )
        start = max(0, min(requested, content_size - data_rows))
        self._resource_start = start
        end = min(content_size, start + data_rows)

        visible: List[str] = [lines[0]]
        row_map = {0: 0}
        for content_index in range(start, end):
            old_row = content_index + 1
            row_map[old_row] = len(visible)
            visible.append(lines[old_row])
        if budget >= 3:
            hidden = content_size - end
            hint = (
                "press p to collapse; PgUp/PgDn scroll"
                if self.resource_view == "servers" and self.proc_view == "all"
                else "PgUp/PgDn or wheel"
            )
            visible.append(
                self._style(
                    fit_display(
                        f"  ↑ {start} above · ↓ {hidden} more line(s), {hint}", width
                    ),
                    "bright_black",
                )
            )

        self._node_line_targets = {
            row_map[row]: position
            for row, position in self._node_line_targets.items()
            if row in row_map
        }
        def remap(regions):
            return [(row_map[row], *rest) for row, *rest in regions if row in row_map]

        self._node_gpu_regions = remap(self._node_gpu_regions)
        self._node_header_regions = remap(self._node_header_regions)
        return visible

    def render(self, state: Dict[str, Any]) -> str:
        """The whole frame as one string; tests read this, the loop paints
        only what changed between frames."""
        return "\n".join(self._frame_lines(state))

    def _wrap_queue_frame(self, lines: List[str], width: int) -> List[str]:
        """Apply the monitor's rounded panel after laying out its content.

        Translate hit boxes along with the content; the decorative edges are
        never job targets. Menus keep their own frame and coordinate system.
        """
        content_width = width - 4
        framed = [lines[0], self._style(frame_top(width), "bright_black")]
        for line in lines[1:]:
            plain = self.term.strip_seqs(line)
            section = plain.startswith("─ ")
            left, right = ("├─", "─┤") if section else ("│ ", " │")
            padding = ("─" if section else " ") * max(0, content_width - display_width(plain))
            framed.append(
                self._style(left, "bright_black") + line
                + self._style(padding + right, "bright_black")
            )
        framed.append(self._style(frame_bottom(width), "bright_black"))
        self._click_regions = [
            (row + (row > 0), start + (2 if row > 0 else 0),
             end + (2 if row > 0 else 0), target)
            for row, start, end, target in self._click_regions
        ]
        self._row_targets = {
            row + (row > 0): target for row, target in self._row_targets.items()
        }
        # Specific buttons/GPU cells win over these whole-content row targets.
        self._click_regions.extend(
            (row, 2, width - 3, target)
            for row, target in self._row_targets.items()
            if target[0] in HOVER_ROW_KINDS
        )
        return framed

    def _frame_lines(self, state: Dict[str, Any]) -> List[str]:
        width = max(1, self.term.width or 100)
        height = max(2, self.term.height or 30)
        layout = LayoutProfile.for_terminal(width, height)
        self._panel_framed = (
            width >= 72 and height >= 14 and not self.show_help
            and self._menu is None and state["snapshot"] is not None
        )
        if self._panel_framed:
            width -= 4
            height -= 2
        self._click_regions = []
        self._row_targets = {}
        snapshot = state["snapshot"]
        self._snapshot = snapshot
        if snapshot is None:
            message = state["error"] or "connecting to nodes…"
            return self._paint_hover([fit_display(f"  {message}", width)])

        self.nodes = snapshot["nodes"]
        self._reanchor_node_scope()
        if self._cursor_gpu not in {
            gpu["index"] for gpu in (self.selected_node() or {}).get("gpus", [])
        }:
            self._cursor_gpu = None
        self.jobs = self._visible_jobs(snapshot)
        self._reanchor_selection()
        self._sync_detail_selection()

        # Leave the bottom row free so writing the last line cannot scroll the
        # screen and shear the frame.
        usable = height - 1
        header_lines = self._header_lines(state, width)
        lines: List[str] = list(header_lines)
        self._add_click_regions(self._header_regions, 0, len(header_lines), width)

        alert_start = len(lines)
        lines.extend(self._alert_lines(snapshot, width))
        for relative_row, target in self._alert_targets.items():
            self._row_targets[alert_start + relative_row] = target

        if self.show_help:
            help_start = len(lines)
            help_lines = self._help_lines(width, max(1, usable - help_start))
            lines.extend(help_lines)
            lines = lines[:usable]
            self._claim_rows(help_start, len(lines) - help_start, ("close_help", None))
        else:
            footer = self._footer_lines(state, width)
            body_height = max(0, usable - len(footer))
            pane_rows = max(0, body_height - len(lines))

            if self.resource_view == "overview":
                node_lines = self._overview_node_lines(width)
            elif self.resource_view == "flow":
                node_lines = self._flow_lines(width)
            else:
                node_lines = self._node_lines(width)
            # A useful job table needs a title, a header, and at least one row;
            # its collapsed detail summary takes one more.  Opening detail in
            # compact mode temporarily gives those rows back to the job pane.
            job_reserve = 4 if self.jobs else 3
            if self.show_detail and self.jobs:
                job_reserve = 6
            resource_room = max(0, pane_rows - job_reserve)
            desired_resource_rows = min(
                layout.resource_limit,
                max(2, int(pane_rows * layout.resource_fraction)),
            )
            if self.resource_view == "overview":
                desired_resource_rows = min(4, max(0, pane_rows - 6))
            if layout.name == "compact" and self.show_detail:
                desired_resource_rows = 0
            node_budget = min(resource_room, desired_resource_rows)
            node_lines = self._resource_viewport(node_lines, node_budget, width)
            node_start = len(lines)
            lines.extend(node_lines)
            self._claim_rows(node_start, len(node_lines), ("pane", "nodes"), self._node_line_targets, "node")
            self._add_click_regions(self._node_gpu_regions, node_start, len(node_lines), width)
            self._add_click_regions(self._node_header_regions, node_start, len(node_lines), width)
            available = max(0, body_height - len(lines))
            if self.show_detail and self.jobs:
                minimum_detail = min(8, max(3, available - 4))
                job_height = min(
                    max(4, len(self.jobs) + 2),
                    max(4, available - minimum_detail),
                )
                job_lines = self._job_lines(width, job_height)
                # At least three rows are needed for a useful detail pane.
                self._place_job_lines(lines, job_lines[: max(0, available - 3)], width)
                detail_height = max(0, body_height - len(lines))
                detail_start = len(lines)
                detail_lines = self._detail_lines(state, width, detail_height)
                lines.extend(detail_lines)
                self._claim_rows(detail_start, len(detail_lines), ("detail_scroll", None))
                if detail_lines:
                    self._click_regions.append(
                        (detail_start, 0, width - 1, ("detail", None))
                    )
            else:
                collapsed_height = 1 if self.jobs and self.resource_view != "overview" else 0
                job_height = max(4, available - collapsed_height)
                job_lines = self._job_lines(width, job_height)
                self._place_job_lines(lines, job_lines[: max(0, available - collapsed_height)], width)
                collapsed = self._collapsed_detail_line(width)
                if collapsed:
                    collapsed_row = len(lines)
                    lines.append(collapsed)
                    self._row_targets[collapsed_row] = ("detail", None)
            # The footer holds the keybindings, so it is reserved rather than
            # left to whatever space happens to remain.
            lines = lines[:body_height]
            lines.extend([""] * (body_height - len(lines)))
            footer_start = len(lines)
            lines.extend(footer)
            self._add_click_regions(self._footer_regions, footer_start, len(footer), width)

        self._click_regions = [
            region for region in self._click_regions if region[0] < len(lines)
        ]
        self._row_targets = {
            row: target for row, target in self._row_targets.items() if row < len(lines)
        }
        if self._menu is not None:
            self._click_regions = []
            self._row_targets = {}
            lines = self._menu.render(
                width, usable, self._style,
                hover_enabled=False,
            )
        elif self._panel_framed:
            lines = self._wrap_queue_frame(lines, width + 4)
        return self._paint_hover(lines)

    def _paint_hover(self, lines=None):
        """Decorate a frame, or reuse its unmodified rows for pointer-only input."""
        width = max(1, self.term.width or 100)
        size = (width, max(2, self.term.height or 30))
        if lines is not None:
            self._base_frame = list(lines)
            self._base_frame_size = size
            self._base_frame_menu = self._menu
        elif (
            self._base_frame is None or self._base_frame_size != size
            or self._base_frame_menu is not self._menu
        ):
            return None
        enabled = self.mouse_enabled and bool(self.term.does_styling)
        if self._menu is not None:
            return self._menu.hover.paint(
                self._base_frame, self._menu.regions, {}, width, enabled=enabled,
            )
        return self._hover.paint(
            self._base_frame, self._click_regions,
            {} if self._panel_framed else self._row_targets, width,
            enabled=enabled,
            row_kinds=HOVER_ROW_KINDS,
        )

    def _request_log(self, request: Optional[Tuple[int, str]]) -> None:
        """Forward a log request to the worker, skipping unchanged ones.

        The render loop re-asserts the current selection every frame; without
        this memo each frame would take the worker's state lock to say
        nothing. The worker keeps its own `!=` guard for other callers.
        """
        if request == self._last_log_request:
            return
        self._last_log_request = request
        self.worker.set_log_request(request)

    # --- input ------------------------------------------------------------

    def _scroll_resources(self, delta: int) -> None:
        self._resource_scroll = max(
            0, min(
                self._resource_start + delta,
                self._resource_content_size - self._resource_page_size,
            ),
        )

    def _move_gpu_cursor(self, delta: int) -> None:
        node = self.selected_node()
        ids = [gpu["index"] for gpu in (node or {}).get("gpus", [])]
        if not ids:
            self._cursor_gpu = None
            return
        current = ids.index(self._cursor_gpu) if self._cursor_gpu in ids else (
            -1 if delta > 0 else len(ids)
        )
        self._cursor_gpu = ids[max(0, min(current + delta, len(ids) - 1))]
        self._resource_scroll = None

    def _move(self, delta: int) -> None:
        if self.focus == "nodes":
            self._resource_scroll = None
            self._cursor_gpu = None
            if self.nodes:
                previous = self.node_index
                self.node_index = max(
                    0,
                    min(self.node_index + delta, len(self.nodes) - 1),
                )
                # Once a resource scope is active, keyboard/wheel navigation
                # carries it to the newly selected server.  Before that, the
                # node cursor remains harmless until Enter or a click applies
                # a scope.
                if (
                    self.node_index != previous
                    and self.job_scope_node is not None
                ):
                    self._set_job_scope(self.nodes[self.node_index]["name"])
        elif self.jobs:
            previous = self.job_index
            self._set_job_index(self.job_index + delta)
            if self.job_index != previous:
                self._job_selection_changed()

    def _toggle_detail(self) -> None:
        if self.selected_job() is None:
            return
        self.show_detail = not self.show_detail
        if self.show_detail:
            self.detail_page = 0
            self.log_offset = 0
        elif self.show_log:
            self._request_log(None)

    def _toggle_log(self) -> None:
        job = self.selected_job()
        if job is None:
            return
        self.show_log = not self.show_log
        self.show_detail = True
        self.detail_page = 0
        self.log_offset = 0
        self._request_log(
            (job["id"], "stdout") if self.show_log else None
        )

    def _scroll_detail(self, delta: int, *, page: bool = False) -> None:
        if not self.show_detail or not delta:
            return
        if self.show_log:
            amount = self._log_page_height if page else 3
            if delta < 0:
                self.log_offset = min(self._log_max_offset, self.log_offset + amount)
            else:
                self.log_offset = max(0, self.log_offset - amount)
            return
        self.detail_page = max(
            0,
            min(self.detail_pages - 1, self.detail_page + delta),
        )

    def _select_job_position(self, position: int, *, toggle_current: bool) -> None:
        if not (0 <= position < len(self.jobs)):
            return
        current = self.focus == "jobs" and position == self.job_index
        changed = position != self.job_index
        self.focus = "jobs"
        self._set_job_index(position)
        if changed:
            self._job_selection_changed()
        elif current and toggle_current:
            self._toggle_detail()

    def _select_node_position(self, position: int, gpu_index=None) -> None:
        """Focus a node, or one of its GPUs, and scope the job table to it."""
        if not (0 <= position < len(self.nodes)):
            return
        node = self.nodes[position]
        if gpu_index is not None and not any(
            gpu["index"] == gpu_index for gpu in (node.get("gpus") or [])
        ):
            return
        self.focus = "nodes"
        self.node_index = position
        self._cursor_gpu = gpu_index
        self._resource_scroll = None
        self._set_job_scope(node["name"], gpu_index)

    def _select_job_id(self, job_id: int, *, show_log: bool = False) -> bool:
        snapshot = self._snapshot or {}
        pool = list(snapshot.get("jobs") or []) + list(snapshot.get("recent") or [])
        if not any(job.get("id") == job_id for job in pool):
            self.worker.set_notice(f"job {job_id} is no longer in the snapshot", "yellow")
            return False
        self._set_scope()
        self.filter = "all"
        self.jobs = self._visible_jobs(snapshot)
        for position, job in enumerate(self.jobs):
            if job.get("id") == job_id:
                self._select_job_position(position, toggle_current=False)
                if show_log:
                    self.show_log = True
                    self.show_detail = True
                    self.log_offset = 0
                    self._request_log((job_id, "stdout"))
                return True
        return False

    def _select_node_name(self, name: str) -> bool:
        for position, node in enumerate(self.nodes):
            if node.get("name") == name:
                self._select_node_position(position)
                return True
        self.worker.set_notice(f"node {name} is no longer in the snapshot", "yellow")
        return False

    def _confirm(self, action: str, job_id: int) -> bool:
        """Two-step confirmation: the same key twice within a few seconds."""
        now = time.time()
        pending = self.pending_confirm
        if (
            pending
            and pending[0] == action
            and pending[1] == job_id
            and now - pending[2] < CONFIRM_SECONDS
        ):
            self.pending_confirm = None
            return True
        self.pending_confirm = (action, job_id, now)
        return False

    def _open_menu(self, value) -> None:
        self._hover.clear()
        if value == "filter":
            entries = [(name.title(), ("filter", name)) for name in FILTERS]
            selected = FILTERS.index(self.filter)
            title = "Filter jobs"
        elif value == "view":
            entries = [(VIEW_LABELS[name], ("resource_view", name)) for name in RESOURCE_VIEWS]
            selected = RESOURCE_VIEWS.index(self.resource_view)
            title = "Choose view"
        elif value == "sort":
            entries = [(SORT_MENU_LABELS[name], ("sort", name)) for name in SORT_KEYS]
            selected = SORT_KEYS.index(self.sort_key)
            title = "Sort jobs · choose current field to reverse"
        else:
            entries = [(label, (kind, item)) for label, kind, item, _ in self._overflow_controls]
            selected, title = 0, "More actions"
        self._menu = ActionMenu(title, entries, selected=selected)

    def _activate(self, action: str, value=None) -> bool:
        """Run one named UI action. False means the caller should quit."""
        if action == "quit":
            return False
        if action == "menu":
            self._open_menu(value)
            return True
        if action in _JOB_ACTIONS and self.focus != "jobs":
            return True
        if action == "node_toggle" and self.focus != "nodes":
            return True
        if action == "help":
            self.show_help = True
            self.help_offset = 0
        elif action == "close_help":
            self.show_help = False
        elif action == "switch_pane":
            self.focus = "nodes" if self.focus == "jobs" else "jobs"
            if self.focus == "nodes" and self.resource_view == "overview":
                self.resource_view = "servers"
                self._resource_scroll = None
        elif action == "detail":
            self._toggle_detail()
        elif action == "log":
            self._toggle_log()
        elif action == "filter":
            self._set_scope()
            self.filter = value if value in FILTERS else cycle_option(FILTERS, self.filter)
            self._reset_job_selection_for_view()
        elif action == "sort":
            if value in SORT_KEYS:
                if value == self.sort_key:
                    self.sort_reverse = not self.sort_reverse
                else:
                    self.sort_key = value
                    self.sort_reverse = False
            else:
                self.sort_key = cycle_option(SORT_KEYS, self.sort_key)
                self.sort_reverse = False
            if self._snapshot is not None:
                self.jobs = self._visible_jobs(self._snapshot)
                self._reanchor_selection()
        elif action == "priority":
            job = self.selected_job()
            if job is not None:
                if job["state"] in ACTIVE_JOB_STATES:
                    self.worker.post("priority", job["id"], value)
                else:
                    self.worker.set_notice(
                        "finished jobs have no priority to change", "yellow"
                    )
        elif action == "move":
            job = self.selected_job()
            if job is not None:
                if job["state"] == "pending":
                    # Reordering only reads sensibly in dispatch order, so
                    # moving a job snaps the table back to it.
                    self.sort_key = "queue"
                    self.sort_reverse = False
                    self.worker.post("move", job["id"], value)
                else:
                    self.worker.set_notice(
                        "only pending jobs can be reordered", "yellow"
                    )
        elif action == "procs":
            self._resource_scroll = None
            self.proc_view = cycle_option(PROC_VIEWS, self.proc_view)
            # Process rows belong to the capacity view.  Switching here makes
            # `p` useful from the default flow view instead of changing hidden
            # state with no visible result.
            self.resource_view = "servers"
        elif action == "resource_view":
            self._resource_scroll = None
            self.resource_view = (
                value if value in RESOURCE_VIEWS else cycle_option(RESOURCE_VIEWS, self.resource_view)
            )
            if self.resource_view == "overview":
                self.focus = "jobs"
        elif action == "theme":
            self.theme = cycle_option(THEME_ORDER, self.theme)
            # Persist over what is stored so the monitor TUI's own view
            # settings survive the write.
            try:
                settings = nvidb_config.load_view_settings()
                settings["theme"] = self.theme
                nvidb_config.save_view_settings(settings)
            except Exception:
                pass
        elif action == "tick":
            self.worker.post("tick")
        elif action == "auto":
            enabled = not self.worker.auto_tick if value is None else bool(value)
            self.worker.post("auto", enabled)
        elif action == "cancel":
            job = self.selected_job()
            if job and self._confirm("cancel", job["id"]):
                self.worker.post("cancel", job["id"])
        elif action == "requeue":
            job = self.selected_job()
            if job:
                self.worker.post("requeue", job["id"])
        elif action == "node_toggle":
            node = self.selected_node()
            if node:
                self.worker.post(
                    "resume" if not node["enabled"] else "drain",
                    node["name"],
                )
        elif action == "ack":
            self.worker.post("ack")
        elif action == "job_log":
            self._select_job_id(value, show_log=True)
        elif action == "node_name":
            if self._select_node_name(value) and self.resource_view == "overview":
                # A node alert opens the server's diagnostics, so node keyboard
                # focus belongs to a visible capacity pane even on short screens.
                self.resource_view = "servers"
                self.show_detail = False
                if self.show_log:
                    self._request_log(None)
        elif action == "flow_job":
            current = self.selected_job()
            if (
                self.focus == "jobs"
                and current is not None
                and current["id"] == value
            ):
                self._toggle_detail()
            else:
                self._select_job_id(value)
                self.show_detail = True
        elif action == "scope_all":
            self._clear_job_scope()
        elif action == "pool":
            self._set_pool_scope(value)
        elif action == "pane" and value in ("jobs", "nodes"):
            self.focus = "jobs" if self.resource_view == "overview" else value
        return True

    def handle_mouse(self, event) -> bool:
        """Handle one decoded SGR mouse event. False requests TUI exit."""
        if not self.mouse_enabled:
            return True
        if self._menu is not None:
            return self._finish_menu_input(self._menu.handle_mouse(event))
        if event.is_motion:
            self._hover.move(
                event, self._click_regions,
                {} if self._panel_framed else self._row_targets,
                max(1, self.term.width or 100), row_kinds=HOVER_ROW_KINDS,
            )
            return True
        row = event.row - 1
        column = event.column - 1
        target = next(
            (region_target for region_row, start, end, region_target in self._click_regions
             if region_row == row and start <= column <= end),
            None,
        )
        inside_content = (
            not self._panel_framed
            or 2 <= column < (self.term.width or 100) - 2
        )
        if target is None and inside_content:
            target = self._row_targets.get(row)

        if self.show_help:
            if event.is_wheel_up or event.is_wheel_down:
                self._scroll_help(-1 if event.is_wheel_up else 1)
            if event.is_left_press and target == ("close_help", None):
                self.show_help = False
            return True

        if event.is_wheel_up or event.is_wheel_down:
            delta = -1 if event.is_wheel_up else 1
            kind, value = target if target is not None else (None, None)
            if kind in ("node", "gpu", "flow_job", "pool") or (
                kind == "pane" and value == "nodes"
            ):
                # Overview servers are a summary, while keyboard commands
                # continue to operate on the primary job list.
                self.focus = "jobs" if self.resource_view == "overview" else "nodes"
                self._scroll_resources(delta)
            elif kind in ("job", "sort") or (kind == "pane" and value == "jobs"):
                self.focus = "jobs"
                self._move(delta)
            elif kind in ("detail", "detail_scroll"):
                self._scroll_detail(delta)
            return True

        if not event.is_left_press or target is None:
            return True
        kind, value = target
        if kind == "job":
            self._select_job_position(value, toggle_current=True)
            return True
        if kind == "node":
            self._select_node_position(value)
            if self.resource_view == "overview":
                # In the overview the server row is a filter for the job list.
                # Keep Enter and the action bar attached to the filtered jobs.
                self.focus = "jobs"
            return True
        if kind == "gpu":
            self._select_node_position(*value)
            return True
        if kind in _JOB_ACTIONS:
            self.focus = "jobs"
        return self._activate(kind, value)

    def _finish_menu_input(self, result):
        closed, target = result
        if closed:
            self._menu = None
        return self._activate(*target) if target else True

    def _dispatch_command(self, command: Command) -> bool:
        if command.action == "move_cursor":
            if self.focus == "nodes" and command.name in ("page_down", "page_up"):
                self._scroll_resources(
                    self._resource_page_size * (1 if command.value > 0 else -1)
                )
            else:
                self._move(command.value)
            return True
        if command.action == "gpu_cursor":
            if self.resource_view == "overview":
                self.resource_view = "servers"
                self._resource_scroll = None
            self._move_gpu_cursor(command.value)
            return True
        if command.action == "move_edge":
            distance = max(len(self.nodes), len(self.jobs))
            self._move(distance if command.value > 0 else -distance)
            if self.focus == "jobs":
                self.detail_page = 0
            return True
        if command.action == "scope_node":
            self._select_node_position(self.node_index, self._cursor_gpu)
            return True
        if command.action == "scroll_detail":
            self._scroll_detail(command.value, page=True)
            return True
        if command.action == "reverse_sort":
            return self._activate("sort", self.sort_key)
        if command.action == "escape":
            if not self._clear_job_scope():
                self.pending_confirm = None
            return True
        return self._activate(command.action, command.value)

    def handle_key(self, key) -> bool:
        """Dispatch one key through the command registry."""
        name = key.name or ""
        text = str(key)
        if text or name:
            self._hover.clear()

        if self._menu is not None:
            return self._finish_menu_input(self._menu.handle_key(text, name))

        if self.show_help:
            if text in ("?", "q") or name == "KEY_ESCAPE":
                self.show_help = False
            elif text == "j" or name == "KEY_DOWN":
                self._scroll_help(1)
            elif text == "k" or name == "KEY_UP":
                self._scroll_help(-1)
            elif name in PAGE_DOWN_KEYS:
                self._scroll_help(self._help_page_size)
            elif name in PAGE_UP_KEYS:
                self._scroll_help(-self._help_page_size)
            elif text in ("g", "G"):
                self.help_offset = 0 if text == "g" else self._help_max_offset
            return True

        command = next(
            (
                candidate
                for candidate in COMMANDS
                if candidate.matches(text, name, self.focus)
            ),
            None,
        )
        return self._dispatch_command(command) if command is not None else True

    # --- main loop --------------------------------------------------------

    def _start_mouse_reporting(self) -> None:
        self._mouse_reporting = start_mouse_reporting(self.term, self.mouse_enabled)

    def _stop_mouse_reporting(self) -> None:
        if self._mouse_reporting:
            self._mouse_reporting = False
            stop_mouse_reporting(self.term)

    def run(self) -> int:
        term = self.term
        parser = MouseSequenceParser()
        screen = DiffScreen(term)
        self.worker.start()
        try:
            with term.fullscreen(), term.cbreak(), term.hidden_cursor():
                self._start_mouse_reporting()
                try:
                    running = True
                    redraw = True
                    hover_redraw = False
                    next_refresh = 0.0
                    while running:
                        if redraw or time.monotonic() >= next_refresh:
                            state = self.worker.read_state()
                            if self.show_log and self.show_detail:
                                job = self.selected_job()
                                if job:
                                    self._request_log((job["id"], "stdout"))
                            screen.paint(self._frame_lines(state))
                            redraw = False
                            hover_redraw = False
                            next_refresh = time.monotonic() + 0.4
                        elif hover_redraw:
                            lines = self._paint_hover()
                            if lines is None:
                                # Resize or a replaced menu requires fresh layout.
                                redraw = True
                                continue
                            screen.paint(lines)
                            hover_redraw = False
                        key = term.inkey(
                            timeout=max(0.0, next_refresh - time.monotonic())
                        )
                        events, keys = parser.feed(key) if key else ([], parser.flush())
                        # Blessed may split one motion report into many keys.
                        # Repaint for completed input, not each protocol byte;
                        # the deadline still refreshes worker data under motion.
                        redraw = redraw or not key
                        for event in events:
                            hover = (
                                self._menu.hover if self._menu is not None else self._hover
                            )
                            previous_region = hover.region
                            if not self.handle_mouse(event):
                                running = False
                                break
                            if event.is_motion:
                                hover_redraw = hover_redraw or hover.region != previous_region
                            else:
                                redraw = True
                        if running:
                            for pending in keys:
                                redraw = True
                                if not self.handle_key(pending):
                                    running = False
                                    break
                        if (
                            self.pending_confirm
                            and time.time() - self.pending_confirm[2] > CONFIRM_SECONDS
                        ):
                            self.pending_confirm = None
                            redraw = True
                finally:
                    self._stop_mouse_reporting()
        except KeyboardInterrupt:
            pass
        finally:
            self.worker.stop()
            self.worker.join(timeout=3)
        return 0


def run_tui(db_path=None, refresh: float = 3.0, *, here_root: Optional[str] = None,
            here_spool: Optional[str] = None) -> int:
    from .cli import quiet_transport_logging

    # Log records written straight to the terminal would scribble over the UI.
    quiet_transport_logging()
    view_settings = nvidb_config.load_view_settings()
    return QueueTUI(
        db_path=db_path,
        refresh=refresh,
        mouse_enabled=view_settings["mouse"],
        theme=view_settings["theme"],
        here_root=here_root,
        here_spool=here_spool,
    ).run()
