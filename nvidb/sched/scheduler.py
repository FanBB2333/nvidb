"""The nvidb queue scheduler.

`Scheduler.tick()` is the whole engine and it is deliberately reentrant: it
takes a lease on the database, brings the world up to date, and returns. Any
process may call it - a CLI command, the TUI's refresh thread, a cron entry -
and concurrent callers simply find the lease taken and move on. There is no
privileged daemon, so no single process can become a point of failure.

One tick performs three passes:

1. **refresh** - probe every node for GPU state and for the fate of the jobs it
   is running, attributing GPU memory to either this queue or to outside work.
2. **reconcile** - settle finished, lost and timed-out jobs.
3. **dispatch** - place pending jobs onto GPUs that have budget for them.
"""
from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace as _replace_fields
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .. import config as nvidb_config
from . import db as dbm
from . import keeper as keeper_mod
from . import ledger as ledger_mod
from . import node_agent
from . import records
from . import runner_agent
from .executor import (
    JobExecutor, JobProbe, LaunchBusy, LaunchRejected, NodeProbe, build_run_script,
)
from .model import (
    GpuProcess,
    GpuState,
    Job,
    Lane,
    Node,
    age_seconds,
    format_mb,
    join_ids,
    make_lane_name,
    parse_lane_name,
    parse_size_mb,
    parse_ts,
    utcnow,
)
from .transport import LocalTransport, SSHTransport, Transport, TransportError

TICK_LOCK = "scheduler"
# Only this exact tick owner promises to recheck pending jobs before staging.
# An older daemon or an administrative operation must keep exclusive access.
UNSTAGED_CANCEL_OWNER = "scheduler_unstaged_cancel_owner"
# Kept separate from cancellation: older ticks do not recheck edited requests
# when reserving a runner job, so they must retain exclusive access.
UNSTAGED_EDIT_OWNER = "scheduler_unstaged_edit_owner"


class SchedulerLeaseLost(RuntimeError):
    """The scheduler must stop because another owner acquired its lease."""

# How much of a failed job's stderr to keep locally. Enough to see a traceback's
# last frames without turning the queue database into a log store.
FAILURE_LOG_LINES = 25
FAILURE_DETAIL_CHARS = 4000

# GPU processes kept per card, largest first. Enough to explain who is using a
# busy GPU without storing every graphics context a desktop session opens.
MAX_RECORDED_GPU_PROCESSES = 16

# What a job row loses when it goes back to the queue for another attempt:
# everything that described where and how the previous attempt ran.
_FRESH_ATTEMPT = {
    "state": "pending",
    "node": None,
    "allocation_mode": None,
    "gpu_ids": "",
    "remote_pid": None,
    "remote_pgid": None,
    "run_dir": None,
    "started_at": None,
    "heartbeat_at": None,
    "gpu_mem_mb": None,
    "overdue_at": None,
    "progress": None,
    "progress_at": None,
    "synced_node": None,
    "script_sha256": None,
}

DEFAULT_SETTINGS = {
    # VRAM left untouched on every GPU so a scheduled job never starves the
    # driver or a co-tenant that grows slightly.
    "headroom_mb": 512,
    "gpu_mode": "exclusive",
    "max_jobs_per_gpu": 4,
    # CPU-only jobs (`--gpus 0`) reserve no VRAM, so nothing else bounds how
    # many of them a node runs at once. This does.
    "max_cpu_jobs_per_node": 4,
    "probe_timeout": 25,
    # A node whose job directories have no room left silently stops reporting:
    # exit codes, logs and results all live there. Below this much free space
    # the queue says so once, rather than letting jobs look as if they vanish.
    # Zero switches the check off.
    "min_disk_free_mb": 512,
    "launch_timeout": 60,
    "tick_min_interval": 3,
    "lock_ttl": 180,
    "job_root": ".nvidb/jobs",
    "default_vram": "0",
    # spread: prefer the emptiest GPU (best for a small heterogeneous cluster)
    # pack:   prefer the fullest GPU that still fits (keeps big cards free)
    "placement": "spread",
    "include_local": False,
    # What to call this machine when `include_local` puts it in the queue. Worth
    # setting once the scheduler runs on a node rather than on a laptop, where
    # "local" reads as "wherever I happen to be". Changing it later strands jobs
    # recorded against the old name, so it is a set-it-once value.
    "local_node_name": "local",
    # --- lane runners ---
    # Where a node keeps this queue's agent spool, relative to the remote $HOME.
    "node_spool_root": ".nvidb/spool",
    # Where lane runners kept their spools before node agents; read once per
    # node, to take over what an older runner was running.
    "lane_spool_root": ".nvidb/lanes",
    # No longer used: every pending job whose node is decided is handed to
    # that node's agent. Kept so existing configuration stays valid.
    "lane_lookahead": 1,
    # How often a node agent looks at its spool and at the jobs it started.
    "lane_poll_interval": 3,
    # How long a node agent stays resident with nothing it could start.
    "lane_idle_exit": 900,
    # Whether a node agent has the user's cron start it again after a logout
    # or a reboot took it away, while it has work: `auto` where crontab
    # works, `cron` to report a node where it does not, `none` never.
    "node_watchdog": "auto",
}

_SETTING_CONVERTERS = {
    key: int
    for key, default in DEFAULT_SETTINGS.items()
    if isinstance(default, int) and not isinstance(default, bool)
}


def load_settings(cfg: Optional[dict] = None) -> Dict[str, Any]:
    """Merge the `queue:` section of the queue's configuration over the defaults."""
    if cfg is None:
        cfg = nvidb_config.load_queue_config()
    raw = (cfg or {}).get("queue") or {}
    settings = nvidb_config.merge_settings(
        DEFAULT_SETTINGS, raw, converters=_SETTING_CONVERTERS
    )
    validate_gpu_mode(settings)
    return settings


def validate_gpu_mode(settings: Dict[str, Any]) -> str:
    mode = str(settings.get("gpu_mode", "exclusive")).lower()
    if mode not in {"exclusive", "shared"}:
        raise ValueError("queue.gpu_mode must be 'exclusive' or 'shared'")
    return mode


def node_name_for_server(server: dict) -> str:
    """The stable display name of a configured server."""
    nickname = server.get("nickname") or server.get("description")
    if nickname:
        return str(nickname)
    host = server.get("hostname") or server.get("host") or "unknown"
    return f"{server.get('username', '')}@{host}:{server.get('port', 22)}"


def gpu_allowlists(cfg: Optional[dict]) -> Dict[str, Set[int]]:
    """Per-node GPU allowlists from the server config's optional `gpu_ids:` key.

    A server entry may hand the queue only some of its cards:

        servers:
          - nickname: "shared-box"
            gpu_ids: [0, 1]   # never dispatch queue jobs onto the other cards

    Nodes without the key are unrestricted. Jobs already running on an
    excluded GPU are untouched; the mask only affects new placements.
    """
    out: Dict[str, Set[int]] = {}
    for server in (cfg or {}).get("servers") or []:
        node_name = node_name_for_server(server)
        normalized = nvidb_config.server_gpu_ids(
            server, context=f"server {node_name!r}"
        )
        if normalized is None:
            continue
        out[node_name] = set(normalized)
    return out


_POOL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def gpu_pools(cfg: Optional[dict]) -> Dict[str, Dict[str, Optional[List[int]]]]:
    """Named GPU pools from the `queue.pools:` key: pool -> node -> GPU indices.

    A pool is a logical set of cards that may span machines. A job submitted
    to it runs on whichever member card fits it when it starts:

        queue:
          pools:
            experiments:
              members:
                - node: lab1
                  gpus: [0]
                - node: lab2            # no `gpus`: every queue GPU on it
            big: [lab3]                 # a bare list of members also works

    Indices are the node's own, and a member never widens the node's
    `gpu_ids:` allowlist. Pools may overlap; a card in two of them is still
    one card with one budget. A node listed as None stands for all its GPUs.
    """
    raw = ((cfg or {}).get("queue") or {}).get("pools")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("queue.pools must map pool names to their members")
    out: Dict[str, Dict[str, Optional[List[int]]]] = {}
    for name, spec in raw.items():
        name = str(name)
        context = f"queue.pools.{name}"
        if not _POOL_NAME.match(name):
            raise ValueError(
                f"{context}: pool names use letters, digits, '.', '_' and '-'"
            )
        members = spec.get("members") if isinstance(spec, dict) else spec
        if not isinstance(members, list) or not members:
            raise ValueError(f"{context} needs a non-empty `members` list")
        nodes: Dict[str, Optional[List[int]]] = {}
        for member in members:
            if isinstance(member, str):
                node_name, indices = member, None
            elif isinstance(member, dict):
                node_name = member.get("node")
                indices = nvidb_config.normalize_gpu_indices(
                    member.get("gpus"), label=f"{context} gpus"
                )
                if indices == []:
                    raise ValueError(
                        f"{context}: `gpus: []` names no card; leave the key "
                        "out to take every GPU on the node"
                    )
            else:
                raise ValueError(
                    f"{context}: a member is a node name or {{node, gpus}}"
                )
            if not isinstance(node_name, str) or not node_name.strip():
                raise ValueError(f"{context}: every member needs a `node`")
            node_name = node_name.strip()
            # Listing a node twice adds its cards up; once it is whole, it stays whole.
            if node_name in nodes and (nodes[node_name] is None or indices is None):
                nodes[node_name] = None
            elif node_name in nodes:
                nodes[node_name] = sorted(set(nodes[node_name]) | set(indices))
            else:
                nodes[node_name] = indices
        out[name] = nodes
    return out


class NodeBackend:
    """Everything the scheduler needs to talk to one node."""

    def __init__(self, name: str, transport: Transport, *, job_root: str, probe_timeout: float = 25.0):
        self.name = name
        self.transport = transport
        self.executor = JobExecutor(transport, job_root=job_root)
        self.probe_timeout = probe_timeout

    def node_sync(
        self,
        *,
        node_name: str,
        spool_root: str,
        queue_id: str,
        specs: Sequence[dict],
        deps: Dict[str, dict],
        scripts: Dict[str, str],
        config: dict,
        want_agent: bool,
        legacy: Sequence[dict],
        check: Dict[str, str],
        timeout: float,
        require: Optional[Dict[str, str]] = None,
    ) -> Tuple[dict, Optional[dict], Optional[int]]:
        """Bring the node's agent spool up to date, keep its agent up, and
        read what it did: (sync report, agent state, live agent pid).

        One round trip for all of it: a node that cost several would spend
        more on coordination than the scheduling it takes over.
        """
        command = node_agent.build_sync_command(
            node_name=node_name, spool_root=spool_root, queue_id=queue_id, specs=list(specs),
            deps=deps, scripts=scripts, config=config, want_agent=want_agent,
            legacy=legacy, check=check, require=require,
        )
        result = self.transport.run(command, timeout=timeout)
        if result.exit_status != 0:
            raise TransportError(result.stderr.strip() or "node sync failed")
        report = node_agent.parse_sync(result.stdout)
        if report is None:
            raise TransportError("node did not acknowledge its spool")
        return report, node_agent.parse_state(result.stdout), node_agent.parse_agent(result.stdout)

    def node_stop(self, *, node_name: str, spool_root: str, hard: bool, timeout: float,
                  restart: bool = False, queue_id: str = "") -> None:
        """Ask the node's agent to exit, without touching the jobs it started."""
        result = self.transport.run(
            node_agent.build_stop_command(
                node_name=node_name, spool_root=spool_root, hard=hard, restart=restart,
                timeout=timeout, queue_id=queue_id,
            ),
            timeout=timeout + 15,
        )
        if result.exit_status != 0:
            raise TransportError(result.stderr.strip() or "node agent did not stop safely")

    def probe_gpus(self) -> dict:
        """Run the bundled NVML agent once and return its JSON payload.

        The agent is shipped inline over the transport, so a node needs nothing
        beyond python3 and the NVIDIA driver.
        """
        from ..nvml import make_nvml_agent_command

        result = self.transport.run(
            make_nvml_agent_command(once=True), timeout=self.probe_timeout
        )
        for line in (result.stdout or "").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                return payload
        message = (result.stderr or result.stdout or "").strip()
        return {"ok": False, "error": message[:500] or "NVML agent produced no output"}

    def close(self) -> None:
        self.transport.close()


@dataclass
class GpuBudget:
    """A GPU's schedulable capacity while dispatch is planning placements."""

    node: str
    index: int
    free_mb: int
    jobs: int
    util_percent: int = 0

    def fits(self, vram_mb: int, max_jobs: int) -> bool:
        return self.free_mb >= vram_mb and self.jobs < max_jobs


class Scheduler:
    def __init__(
        self,
        conn,
        *,
        settings: Optional[Dict[str, Any]] = None,
        cfg: Optional[dict] = None,
        backend_factory=None,
        owner: Optional[str] = None,
    ):
        self.conn = conn
        self._load_config_on_tick = cfg is None
        self._settings_from_config = settings is None
        self.cfg = cfg if cfg is not None else nvidb_config.load_queue_config()
        self.settings = settings or load_settings(self.cfg)
        validate_gpu_mode(self.settings)
        self._gpu_allowlists = gpu_allowlists(self.cfg)
        self._pools = gpu_pools(self.cfg)
        self._configured_nodes = self._configured_node_names()
        self.owner = owner or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
        self._last_lease_renewal = 0.0
        self._last_sync_signature = None
        self._backend_factory = backend_factory or self._default_backend_factory
        self._backends: Dict[str, NodeBackend] = {}
        self._lock = threading.RLock()
        self._queue_id: Optional[str] = None
        self._node_layout: Optional[str] = None
        # Per node: other queues' reservations the last probe found. A launch
        # planned around them is refused if the node has a newer one.
        self._ledger_seen: Dict[str, List[str]] = {}

    # --- identity -------------------------------------------------------

    @property
    def queue_id(self) -> str:
        """This queue's identity, which every job it launches records on its node."""
        if self._queue_id is None:
            self._queue_id = dbm.queue_id(self.conn)
        return self._queue_id

    @property
    def node_layout(self) -> str:
        """`flat` or `queue`: where this queue keeps its files on its nodes."""
        if self._node_layout is None:
            self._node_layout = dbm.node_layout(self.conn)
        return self._node_layout

    def _node_root(self, root: str) -> str:
        """This queue's part of a root that other queues may share on a node."""
        return records.queue_root(root, self.queue_id, self.node_layout)

    def _owner(self, job: Job) -> str:
        """The owner this queue's manifest names in the job's run directory."""
        # A lane job staged with its runner counts its attempt once it starts.
        attempt = job.attempt if job.state == "running" else job.attempt + 1
        return records.manifest_owner(self.queue_id, job.id, attempt, job.created_at)

    def _foreign(self, job: Job, observed: JobProbe) -> bool:
        """Whether the job's run directory holds another queue's job.

        A directory without a manifest says nothing: older launches and an
        attempt that has not started yet both look like that.
        """
        return observed.owner is not None and observed.owner != self._owner(job)

    def _reservation(self, job: Job, *, gpu_ids: Sequence[int], attempt: int,
                     mode: Optional[str], kind: str, run_dir: str = "") -> Optional[Dict[str, Any]]:
        """What a node's ledger records for an attempt that takes GPUs."""
        if not gpu_ids:
            return None
        return ledger_mod.build_entry(
            queue_id=self.queue_id, queue_host=records.host_label(),
            owner=records.manifest_owner(self.queue_id, job.id, attempt, job.created_at),
            job_id=job.id, attempt=attempt, run_dir=run_dir, gpu_ids=gpu_ids,
            vram_mb=job.vram_mb, mode=mode or self._gpu_mode(), kind=kind,
        )

    def _manifest(self, job: Job, *, node: str, gpu_ids: Sequence[int], attempt: int,
                  allocation_mode: Optional[str]) -> Dict[str, Any]:
        return records.build_manifest(
            job, queue_id=self.queue_id, node=node, gpu_ids=gpu_ids,
            attempt=attempt, allocation_mode=allocation_mode,
        )

    # --- backends ---------------------------------------------------------

    def _default_backend_factory(self, node: Node) -> NodeBackend:
        server = next(
            (s for s in self.cfg.get("servers") or [] if node_name_for_server(s) == node.name),
            None,
        )
        if node.hostname in (None, "localhost", "127.0.0.1") and server is None:
            transport: Transport = LocalTransport(name=node.name)
        else:
            server = server or {}
            transport = SSHTransport(
                hostname=node.hostname or server.get("hostname"),
                port=node.port or server.get("port", 22),
                username=node.username or server.get("username"),
                name=node.name,
                auth=server.get("auth", "auto"),
                identityfile=server.get("identityfile"),
                password=server.get("password"),
                proxyjump=server.get("proxyjump"),
            )
        return NodeBackend(
            node.name,
            transport,
            job_root=self._node_root(str(self.settings["job_root"])),
            probe_timeout=float(self.settings["probe_timeout"]),
        )

    def backend(self, node: Node) -> NodeBackend:
        with self._lock:
            backend = self._backends.get(node.name)
            if backend is None:
                backend = self._backend_factory(node)
                self._backends[node.name] = backend
            return backend

    def close(self) -> None:
        with self._lock:
            backends = list(self._backends.values())
            self._backends.clear()
        for backend in backends:
            backend.close()

    # --- configuration sync ----------------------------------------------

    def _local_node_name(self) -> Optional[str]:
        """This machine's node name when `include_local` queues it, else None."""
        if not self.settings.get("include_local"):
            return None
        return str(self.settings.get("local_node_name") or "local")

    def _configured_node_names(self) -> Set[str]:
        names = {
            node_name_for_server(server)
            for server in self.cfg.get("servers") or []
        }
        local_name = self._local_node_name()
        if local_name:
            names.add(local_name)
        return names

    def _reload_config(self) -> None:
        """Refresh file-backed settings before a daemon scheduler pass."""
        if not self._load_config_on_tick:
            return
        fresh = nvidb_config.load_queue_config()
        if fresh == self.cfg:
            return
        self.cfg = fresh
        if self._settings_from_config:
            self.settings = load_settings(fresh)
        # Connection details may have changed alongside the allowlist. Closing
        # an SSH client does not touch detached jobs; the next probe reconnects.
        self.close()

    def sync_nodes_from_config(self) -> List[str]:
        """Mirror the queue configuration's server list into the `nodes` table.

        Runs once per CLI invocation and again at the head of every tick; when
        the configuration has not changed since the last mirror, the writes
        are skipped rather than repeated verbatim.
        """
        self._gpu_allowlists = gpu_allowlists(self.cfg)
        self._pools = gpu_pools(self.cfg)
        servers = self.cfg.get("servers") or []
        local_name = self._local_node_name()
        signature = (json.dumps(servers, sort_keys=True), local_name)
        if signature == self._last_sync_signature:
            return list(self._configured_nodes)
        names = []
        for position, server in enumerate(servers):
            name = node_name_for_server(server)
            dbm.upsert_node(
                self.conn,
                name,
                hostname=server.get("hostname") or server.get("host"),
                port=int(server.get("port") or 22),
                username=server.get("username"),
                sort_order=position,
            )
            names.append(name)
        if local_name:
            dbm.upsert_node(
                self.conn,
                local_name,
                hostname="localhost",
                port=0,
                username=None,
                sort_order=len(servers),
            )
            names.append(local_name)
        self._configured_nodes = set(names)
        self._last_sync_signature = signature
        return names

    # --- administration ---------------------------------------------------

    def _lease_ttl(self) -> int:
        """Lease long enough for one bounded remote operation."""
        return max(
            60,
            int(self.settings["lock_ttl"]),
            int(float(self.settings["probe_timeout"]) * 2 + 30),
            int(float(self.settings["launch_timeout"]) * 2 + 60),
        )

    def _renew_tick_lease(self) -> None:
        # Renewals sit at many points in one tick, most inside per-item loops.
        # One write per third of the TTL keeps the lease held with the same
        # margin while cutting the write traffic by an order of magnitude.
        now = time.monotonic()
        ttl = self._lease_ttl()
        if now - self._last_lease_renewal < ttl / 3:
            return
        if not dbm.acquire_lock(self.conn, TICK_LOCK, self.owner, ttl):
            raise SchedulerLeaseLost("scheduler lease was lost during the tick")
        self._last_lease_renewal = now

    @contextmanager
    def _operation_lease(self, operation: str):
        owner = f"{self.owner}:{operation}:{uuid.uuid4().hex}"
        if not dbm.acquire_lock(self.conn, TICK_LOCK, owner, self._lease_ttl()):
            raise RuntimeError(
                "scheduler is busy; retry after the current tick finishes"
            )
        try:
            yield
        finally:
            dbm.release_lock(self.conn, TICK_LOCK, owner)

    @contextmanager
    def _job_edit_guard(self, job_id: int):
        """Serialize local runner edits with staging, without waiting for SSH.

        A run directory is the handoff boundary. The tick rechecks the request
        in the same transaction that reserves that directory. Either an edit
        commits first and invalidates its snapshot, or staging commits first
        and the edit must take the ordinary exclusive lease. Old controllers
        and administrative operations never advertise this protocol.
        """
        with dbm.transaction(self.conn):
            job = dbm.get_job(self.conn, job_id)
            if job is not None and self._unstaged_runner_job(job, UNSTAGED_EDIT_OWNER):
                yield
                return
        with self._operation_lease("job-edit"):
            yield

    def _unstaged_runner_job(self, job: Job, owner_key: str) -> bool:
        """True when `job` is pending runner work no node has been handed yet,
        and the tick lease is free or held by the owner recorded under
        `owner_key` - the one that rechecks such jobs before staging them.
        Call it inside the transaction that acts on the answer.
        """
        if (job.state != "pending" or not job.lane or job.run_dir
                or job.node or job.remote_pid or job.remote_pgid or job.started_at):
            return False
        lane = dbm.get_lane(self.conn, job.lane)
        if lane is None or not lane.runner:
            return False
        holder = dbm.lock_holder(self.conn, TICK_LOCK)
        owner = holder["owner"] if holder else None
        return not owner or owner == dbm.get_meta(self.conn, owner_key)

    def set_node_ignored(self, name: str, ignored: bool) -> None:
        """Ignore or restore a node without racing an active scheduler tick."""
        with self._operation_lease("node-ignore"):
            with dbm.transaction(self.conn):
                if ignored:
                    running = dbm.live_jobs(self.conn, name)
                    if running:
                        ids = ", ".join(str(job.id) for job in running)
                        raise ValueError(
                            f"node {name} has running job(s) {ids}; drain it and "
                            "wait for them to finish before ignoring it"
                        )
                dbm.set_node_ignored(self.conn, name, ignored)

    def set_node_enabled(self, name: str, enabled: bool) -> None:
        """Drain or resume a node without racing a placement decision."""
        with self._operation_lease("node-enabled"):
            dbm.set_node_enabled(self.conn, name, enabled)

    # --- submission -------------------------------------------------------

    def submit(
        self,
        command: str,
        *,
        name: str = "",
        workdir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        gpus: int = 1,
        vram: Any = None,
        priority: int = 0,
        node: Optional[str] = None,
        depends_on: Optional[Sequence[int]] = None,
        depends_any: Optional[Sequence[int]] = None,
        max_runtime_s: Optional[int] = None,
        submitter: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        max_retries: int = 0,
        notes: Optional[str] = None,
        lane: Optional[str] = None,
        at: Any = "tail",
        pool: Optional[str] = None,
        gpu_ids: Optional[Sequence[int]] = None,
    ) -> int:
        """Add a job to the queue and return its id."""
        if not command or not command.strip():
            raise ValueError("A job needs a command")
        if pool and (node or lane):
            # A pool already says where the job may run; a pin on top of it
            # would leave two answers to that question.
            raise ValueError("--pool cannot be combined with --node or --lane")
        pinned_gpus = [int(index) for index in (gpu_ids or [])]
        if pinned_gpus:
            if pool or lane:
                # A pool chooses the card and a lane already names its cards.
                raise ValueError("--gpu-ids cannot be combined with --pool or --lane")
            if not node:
                raise ValueError("--gpu-ids needs --node: GPU indices only mean something on one machine")
            negative = [index for index in pinned_gpus if index < 0]
            if negative:
                raise ValueError(f"--gpu-ids cannot be negative: {join_ids(negative)}")
            repeated = sorted({index for index in pinned_gpus if pinned_gpus.count(index) > 1})
            if repeated:
                raise ValueError(f"--gpu-ids repeats GPU {join_ids(repeated)}")
            if int(gpus) != len(pinned_gpus):
                raise ValueError(
                    f"--gpus {int(gpus)} disagrees with --gpu-ids "
                    f"{join_ids(pinned_gpus)}, which names {len(pinned_gpus)}"
                )
        resolved_pool = self.resolve_pool(pool) if pool else None
        vram_mb = parse_size_mb(
            vram if vram is not None else self.settings.get("default_vram", 0)
        )
        if int(gpus) > 0 and self._gpu_mode() == "shared" and (vram is None or vram_mb <= 0):
            raise ValueError(
                "shared GPU mode requires an explicit positive --vram estimate "
                "of peak memory per GPU (e.g. --vram 20G)"
            )
        resolved_node = None
        if node:
            resolved_node = dbm.resolve_node_name(self.conn, node)
            if resolved_node is None:
                known = ", ".join(n.name for n in dbm.get_nodes(self.conn, with_gpus=False))
                raise ValueError(f"Unknown node {node!r}. Known nodes: {known or '(none)'}")
            target = dbm.get_node(self.conn, resolved_node)
            if resolved_node not in self._configured_nodes:
                raise ValueError(f"Node {resolved_node!r} is no longer configured")
            if target is not None and target.ignored:
                raise ValueError(
                    f"Node {resolved_node!r} is ignored; run "
                    f"`nvidb queue unignore {resolved_node}` before submitting to it"
                )
            if pinned_gpus:
                self._check_pinned_gpus(resolved_node, target, pinned_gpus)

        lane_row = None
        if lane:
            lane_row = self.resolve_lane(lane)
            if resolved_node and resolved_node != lane_row.node:
                raise ValueError(
                    f"Lane {lane_row.name!r} is on {lane_row.node!r}, but "
                    f"--node asked for {resolved_node!r}"
                )
            # A lane already names its machine, so pinning follows from it and
            # the placement code needs no special case.
            resolved_node = lane_row.node

        depends_on = [int(x) for x in (depends_on or [])]
        depends_any = [int(x) for x in (depends_any or [])]
        with dbm.transaction(self.conn):
            for dep in depends_on + depends_any:
                if dbm.get_job(self.conn, dep) is None:
                    raise ValueError(f"Dependency job {dep} does not exist")

            job_id = dbm.insert_job(
                self.conn,
                name=name,
                command=command,
                workdir=workdir,
                env=env or {},
                gpus=int(gpus),
                vram_mb=vram_mb,
                priority=int(priority),
                node_constraint=resolved_node,
                gpu_constraint=pinned_gpus,
                depends_on=depends_on,
                depends_any=depends_any,
                max_runtime_s=max_runtime_s,
                submitter=submitter,
                tags=list(tags or []),
                max_retries=int(max_retries),
                notes=notes,
                lane=lane_row.name if lane_row else None,
                lane_seq=(
                    dbm.next_lane_seq(self.conn, lane_row.name) if lane_row else None
                ),
                pool=resolved_pool,
            )
            dbm.add_event(
                self.conn,
                "job_submitted",
                job_id=job_id,
                message=name or command[:80],
                data={
                    "gpus": int(gpus),
                    "vram_mb": vram_mb,
                    "node": resolved_node,
                    "gpu_ids": pinned_gpus or None,
                    "lane": lane_row.name if lane_row else None,
                    "pool": resolved_pool,
                    "submitter": submitter,
                },
            )
            # Submitted at the back, then moved: one path decides order, so a
            # job placed by `--at head` sits exactly where a later `lane move`
            # would put it.
            if lane_row and _explicit_position(at):
                self._reorder_lane(lane_row.name, job_id, to=at)
        return job_id

    def _check_pinned_gpus(
        self, node_name: str, node: Optional[Node], pinned: Sequence[int]
    ) -> None:
        """Reject `--gpu-ids` the node cannot honour, when its cards are known.

        A node the queue has not probed yet has no GPU rows; its pin is then
        judged once the cards are in view, as an over-wide request is.
        """
        present = sorted(gpu.index for gpu in (node.gpus if node is not None else []))
        if present:
            missing = [index for index in pinned if index not in present]
            if missing:
                raise ValueError(
                    f"{node_name} has no GPU {join_ids(missing)}; "
                    f"its GPUs are {join_ids(present)}"
                )
        allowed = self._gpu_allowlists.get(node_name)
        if allowed is not None:
            outside = [index for index in pinned if index not in allowed]
            if outside:
                raise ValueError(
                    f"GPU {join_ids(outside)} on {node_name} is outside the "
                    f"node's gpu_ids allowlist; the queue may use "
                    f"{join_ids(sorted(allowed)) or 'none'}"
                )

    # --- pools ------------------------------------------------------------

    def resolve_pool(self, query: str) -> str:
        """Find a configured pool by name, case-insensitively, or by prefix."""
        names = list(self._pools)
        text = str(query or "").strip()
        if text in self._pools:
            return text
        lowered = text.lower()
        for candidates in (
            [name for name in names if name.lower() == lowered],
            [name for name in names if name.lower().startswith(lowered)],
        ):
            if len(candidates) == 1:
                return candidates[0]
        raise ValueError(
            f"Unknown pool {query!r}. Configured pools: "
            f"{', '.join(names) or '(none; define them under queue.pools)'}"
        )

    def _pool_members(self, pool: Optional[str]) -> Optional[Dict[str, Optional[Set[int]]]]:
        """Where a pool's jobs may go: node -> GPU indices, None meaning all.

        None outside any pool, so such a job's placement is left alone. Read
        from the configuration on every pass, which is what lets a pool's
        membership change under the jobs still waiting in it while those
        already started keep the card they were given.
        """
        if not pool:
            return None
        return {
            node: None if indices is None else set(indices)
            for node, indices in (self._pools.get(pool) or {}).items()
        }

    def _placeable_gpus(self, node: Node, pool: Optional[str]) -> List[GpuState]:
        """The node's queue GPUs open to a job in this pool (or in none)."""
        gpus = self._schedulable_gpus(node)
        if not pool:
            return gpus
        members = self._pools.get(pool) or {}
        if node.name not in members:
            return []
        allowed = members[node.name]
        return gpus if allowed is None else [gpu for gpu in gpus if gpu.index in allowed]

    def pool_view(self, name: str, active: Optional[List[Job]] = None) -> Dict[str, Any]:
        """One pool as reported to the UIs: its cards, their state, its jobs."""
        if active is None:
            active = dbm.list_jobs(self.conn, states=["pending", "running"])
        headroom = int(self.settings["headroom_mb"])
        members = []
        for node_name, indices in self._pools[name].items():
            node = dbm.get_node(self.conn, node_name)
            if node_name not in self._configured_nodes or node is None:
                state = "unconfigured"
            elif node.ignored:
                state = "ignored"
            elif not node.enabled:
                state = "drained"
            else:
                state = node.state
            gpus = []
            if node is not None and state != "unconfigured":
                gpus = [
                    {
                        "index": gpu.index,
                        "name": gpu.name,
                        "mem_total_mb": gpu.mem_total_mb,
                        "free_mb": gpu.free_mb(headroom),
                        "queue_jobs": gpu.queue_jobs,
                    }
                    for gpu in self._placeable_gpus(node, name)
                ]
            members.append({
                "node": node_name,
                # As configured: None means every queue GPU on the node.
                "gpu_ids": indices,
                "state": state,
                "gpus": gpus,
            })
        jobs = [job for job in active if job.pool == name]
        return {
            "name": name,
            "members": members,
            "gpus_up": sum(len(m["gpus"]) for m in members if m["state"] == "up"),
            "running": [job.id for job in jobs if job.state == "running"],
            "pending": [job.id for job in jobs if job.state == "pending"],
        }

    def pools(self) -> List[Dict[str, Any]]:
        active = dbm.list_jobs(self.conn, states=["pending", "running"]) if self._pools else []
        return [self.pool_view(name, active) for name in self._pools]

    # --- lanes ------------------------------------------------------------

    def resolve_lane(self, query: str) -> Lane:
        """Find a lane by name or unambiguous abbreviation, or explain why not.

        A lane that names a real GPU but has no row yet is created here, so
        `--lane lab1:1` works on a machine the queue has not probed since
        the card was added.
        """
        name = dbm.resolve_lane_name(self.conn, query)
        if name is not None:
            lane = dbm.get_lane(self.conn, name)
            if lane is not None:
                return lane

        try:
            node_query, gpu_ids = parse_lane_name(query)
        except ValueError as error:
            known = ", ".join(lane.name for lane in dbm.get_lanes(self.conn))
            raise ValueError(
                f"{error} Known lanes: {known or '(none yet; run a tick first)'}"
            ) from None

        node_name = dbm.resolve_node_name(self.conn, node_query)
        if node_name is None:
            raise ValueError(f"Unknown node {node_query!r} in lane {query!r}")
        name = make_lane_name(node_name, gpu_ids)
        dbm.ensure_lane(self.conn, name, node=node_name, gpu_ids=gpu_ids)
        return dbm.get_lane(self.conn, name)

    def _reorder_lane(
        self,
        lane_name: str,
        job_id: int,
        *,
        to: Any = None,
        before: Optional[int] = None,
        after: Optional[int] = None,
    ) -> int:
        """Move one pending job within its lane and return its new position.

        Positions are 1-based and count only the pending jobs: a running job
        cannot be reordered, so counting it would make `--to 1` mean different
        things depending on whether the lane happened to be busy.
        """
        ids = [job.id for job in dbm.lane_jobs(self.conn, lane_name, states=["pending"])]
        if job_id not in ids:
            raise ValueError(
                f"Job {job_id} is not queued in lane {lane_name!r} "
                "(only pending jobs can be reordered)"
            )
        index = ids.index(job_id)

        if before is not None or after is not None:
            anchor = int(before if before is not None else after)
            if anchor == job_id:
                raise ValueError("A job cannot be moved relative to itself")
            if anchor not in ids:
                raise ValueError(
                    f"Job {anchor} is not queued in lane {lane_name!r}"
                )
            ids.pop(index)
            position = ids.index(anchor)
            target = position if before is not None else position + 1
        else:
            text = str(to).lower()
            if text == "head":
                target = 0
            elif text == "tail":
                target = len(ids) - 1
            else:
                try:
                    target = int(text) - 1
                except ValueError:
                    raise ValueError(
                        f"Invalid position {to!r}; use head, tail or a 1-based slot"
                    ) from None
                target = max(0, min(len(ids) - 1, target))
            ids.pop(index)

        ids.insert(target, job_id)
        self._renumber_lane(lane_name, ids, moved=[job_id])
        return target + 1

    def _renumber_lane(self, lane_name: str, ids: List[int], *, moved: Sequence[int]) -> None:
        """Write a lane's new order - on its node first, while the node's
        agent holds the lane's jobs, so it never starts one out of turn.

        Refused when the node cannot be reached, or when a job being moved
        has already started there. Called with the scheduler lease held.
        """
        pending = {job.id: job for job in dbm.lane_jobs(self.conn, lane_name, states=["pending"])}
        overrides = {job_id: _replace_fields(pending[job_id], lane_seq=position)
                     for position, job_id in enumerate(ids, start=1) if job_id in pending}
        for node_name in sorted({self._synced(job) for job in pending.values()} - {None}):
            try:
                started, _digests = self._amend_node(
                    node_name, targets=moved, overrides=overrides
                )
            except TransportError as error:
                raise ValueError(
                    f"lane {lane_name} is queued on {node_name}, which cannot be reached "
                    f"({error}); its order cannot change until the node answers"
                ) from None
            if started:
                raise ValueError(
                    f"job {join_ids(sorted(started))} has already started on {node_name}; "
                    "the lane's order was left as it was"
                )
        dbm.renumber_lane(self.conn, lane_name, ids)

    def lane_move(
        self,
        job_id: int,
        *,
        to: Any = None,
        before: Optional[int] = None,
        after: Optional[int] = None,
        delta: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Move a queued job within its lane."""
        given = [value for value in (to, before, after, delta) if value is not None]
        if len(given) != 1:
            raise ValueError("Pass exactly one of --to, --before, --after or delta")
        with self._operation_lease("lane-move"):
            job = dbm.get_job(self.conn, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found")
            if not job.lane:
                raise ValueError(
                    f"Job {job_id} is not in a lane; assign it with "
                    f"`nvidb queue lane assign {job_id} <lane>`"
                )
            if job.state != "pending":
                raise ValueError(
                    f"Job {job_id} is {job.state}; only queued jobs can be reordered"
                )
            if delta is not None:
                ids = [item.id for item in dbm.lane_jobs(self.conn, job.lane, states=["pending"])]
                current = ids.index(job_id)
                target = max(0, min(current + int(delta), len(ids) - 1))
                if target == current:
                    return {"lane": job.lane, "position": current + 1, "moved": False}
                to = target + 1
            position = self._reorder_lane(
                job.lane, job_id, to=to, before=before, after=after
            )
            dbm.add_event(
                self.conn,
                "lane_reordered",
                job_id=job_id,
                message=f"{job.lane}: moved to slot {position}",
            )
            result = {"lane": job.lane, "position": position}
            if delta is not None:
                result["moved"] = True
            return result

    def lane_swap(self, first_id: int, second_id: int) -> Dict[str, Any]:
        """Exchange two queued jobs' places in their lane."""
        with self._operation_lease("lane-swap"):
            first = dbm.get_job(self.conn, first_id)
            second = dbm.get_job(self.conn, second_id)
            for job in (first, second):
                if job is None:
                    raise ValueError("Both jobs must exist")
                if job.state != "pending":
                    raise ValueError(
                        f"Job {job.id} is {job.state}; only queued jobs can be swapped"
                    )
            if not first.lane or first.lane != second.lane:
                raise ValueError("Both jobs must be queued in the same lane")

            ids = [job.id for job in dbm.lane_jobs(self.conn, first.lane, states=["pending"])]
            left, right = ids.index(first_id), ids.index(second_id)
            ids[left], ids[right] = ids[right], ids[left]
            self._renumber_lane(first.lane, ids, moved=[first_id, second_id])
            dbm.add_event(
                self.conn,
                "lane_reordered",
                job_id=first_id,
                message=f"{first.lane}: swapped with job {second_id}",
            )
            return {"lane": first.lane, "order": ids}

    def lane_assign(
        self, job_id: int, lane: Optional[str], *, at: Any = "tail"
    ) -> Dict[str, Any]:
        """Put a queued job into a lane, move it between lanes, or take it out.

        Passing `lane=None` returns the job to the free pool, where the
        scheduler places it by budget as it did before lanes existed.
        """
        with self._operation_lease("lane-assign"):
            job = dbm.get_job(self.conn, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found")
            if job.state != "pending":
                raise ValueError(
                    f"Job {job_id} is {job.state}; only queued jobs can be assigned"
                )
            synced = self._synced(job)
            if synced:
                # Taken back from the node first; it is then a local record
                # that the next pass hands to wherever it now belongs.
                try:
                    started, _digests = self._amend_node(
                        synced, targets=[job_id], exclude=[job_id]
                    )
                except TransportError as error:
                    raise ValueError(
                        f"Job {job_id} is queued on {synced}, which cannot be reached "
                        f"({error}); it may start there at any moment, so it cannot "
                        "move until the node answers"
                    ) from None
                if started:
                    raise ValueError(
                        f"Job {job_id} has already started on {synced}; "
                        "only queued jobs can be assigned"
                    )
                job = dbm.get_job(self.conn, job_id)
            if job.run_dir:
                raise ValueError(f"Job {job_id} has already been staged; cancel and resubmit to change its lane")
            previous = job.lane
            origin = previous or (f"pool {job.pool}" if job.pool else "-")
            if lane is None:
                dbm.update_job(self.conn, job_id, lane=None, lane_seq=None)
                dbm.add_event(
                    self.conn,
                    "lane_assigned",
                    job_id=job_id,
                    message=f"removed from lane {previous or '-'}",
                )
                return {"lane": None, "previous": previous}

            target = self.resolve_lane(lane)
            if job.gpus > len(target.gpu_ids):
                raise ValueError(
                    f"Job {job_id} needs {job.gpus} GPUs; lane {target.name!r} "
                    f"has {len(target.gpu_ids)}"
                )
            dbm.update_job(
                self.conn,
                job_id,
                lane=target.name,
                lane_seq=dbm.next_lane_seq(self.conn, target.name),
                node_constraint=target.node,
                # A lane names the card itself, so the job leaves its pool and
                # drops any cards it was pinned to.
                pool=None,
                gpu_constraint=None,
            )
            position = None
            if _explicit_position(at):
                position = self._reorder_lane(target.name, job_id, to=at)
            dbm.add_event(
                self.conn,
                "lane_assigned",
                job_id=job_id,
                message=f"{origin} -> {target.name}",
            )
            return {"lane": target.name, "previous": previous, "position": position}

    def set_lane_paused(self, lane: str, paused: bool) -> Lane:
        """Stop or resume starting new jobs in a lane.

        Pausing never touches what is already running: the lane finishes its
        current job and then stops, which is what makes it safe to pause a
        lane in order to rearrange what comes after.
        """
        target = self.resolve_lane(lane)
        dbm.update_lane(self.conn, target.name, paused=paused)
        dbm.add_event(
            self.conn,
            "lane_paused" if paused else "lane_resumed",
            node=target.node,
            message=target.name,
        )
        return dbm.get_lane(self.conn, target.name)

    def set_lane_concurrency(self, lane: str, concurrency: int) -> Lane:
        if int(concurrency) < 1:
            raise ValueError("A lane must be allowed to run at least one job")
        target = self.resolve_lane(lane)
        dbm.update_lane(self.conn, target.name, concurrency=int(concurrency))
        return dbm.get_lane(self.conn, target.name)

    def lane_skip(self, lane: str) -> Dict[str, Any]:
        """Send a lane's next job to the back, so the one behind it runs first.

        The way past a head job that is waiting on something, without
        cancelling it or rewriting the rest of the order by hand.
        """
        with self._operation_lease("lane-skip"):
            target = self.resolve_lane(lane)
            ids = [
                job.id
                for job in dbm.lane_jobs(self.conn, target.name, states=["pending"])
            ]
            if len(ids) < 2:
                return {"lane": target.name, "skipped": None}
            head = ids.pop(0)
            ids.append(head)
            self._renumber_lane(target.name, ids, moved=[head])
            dbm.add_event(
                self.conn,
                "lane_reordered",
                job_id=head,
                message=f"{target.name}: skipped to the back",
            )
            return {"lane": target.name, "skipped": head, "order": ids}

    def lane_view(self, lane: Lane) -> Dict[str, Any]:
        """One lane as reported to the UIs: its order and why it is or is not moving."""
        jobs = dbm.lane_jobs(self.conn, lane.name)
        running = [job for job in jobs if job.state == "running"]
        queued = [job for job in jobs if job.state == "pending"]
        node = dbm.get_node(self.conn, lane.node)

        blocked = None
        if lane.paused:
            blocked = "paused"
        elif node is None:
            blocked = f"node {lane.node} is not configured"
        elif node.ignored:
            blocked = f"node {lane.node} is ignored"
        elif not node.enabled:
            blocked = f"node {lane.node} is drained"
        elif node.state != "up":
            blocked = f"node {lane.node} is {node.state}"
        elif queued and queued[0].is_held:
            blocked = f"job {queued[0].id} is held: {queued[0].held_reason}"
        elif lane.runner and queued and not lane.runner_up():
            blocked = "waiting for a runner on the node"

        return {
            **lane.to_dict(),
            "node_state": node.state if node else "unknown",
            "running": [job.to_dict() for job in running],
            "queued": [job.to_dict() for job in queued],
            "blocked": blocked,
        }

    def lanes(self, *, node: Optional[str] = None) -> List[Dict[str, Any]]:
        return [self.lane_view(lane) for lane in dbm.get_lanes(self.conn, node)]

    # --- dependencies -----------------------------------------------------

    def _dead_dependencies(self, job: Job) -> List[Job]:
        """Prerequisites of `job` that ended in a way it can never wait out.

        Only `depends_on` can produce these: `depends_any` is satisfied by any
        outcome, so a failure there is simply the answer it was waiting for.
        """
        dead = []
        for dep_id in job.depends_on:
            dep = dbm.get_job(self.conn, dep_id)
            if dep is None or (dep.is_terminal and dep.state != "completed"):
                dead.append(dep or Job(id=dep_id, name="", command="", state="missing"))
        return dead

    def edit_job(
        self,
        job_id: int,
        *,
        vram: Any = None,
        command: Optional[str] = None,
        add: Optional[Sequence[int]] = None,
        drop: Optional[Sequence[int]] = None,
        add_any: Optional[Sequence[int]] = None,
        drop_any: Optional[Sequence[int]] = None,
    ) -> Job:
        """Edit a queued job without losing its place or submission metadata.

        Commands and VRAM reservations may only change while the job is pending.
        A job already handed to its node's agent is changed there first, under
        the node's spool lock, and only then here: if the agent has already
        started it, the start is recorded and the edit refused, and while the
        node cannot be reached the edit is refused rather than recorded against
        a job that may be starting there. The staging transaction protects
        unstaged runner jobs; other edits take the scheduler lease. Dependency
        edits may also reattach a held job to a replacement upstream.
        """
        vram_mb = parse_size_mb(vram) if vram is not None else None
        if command is not None and not command.strip():
            raise ValueError("A job needs a non-empty command")
        with self._job_edit_guard(job_id):
            with dbm.transaction(self.conn):
                job = dbm.get_job(self.conn, job_id)
                if job is None:
                    raise ValueError(f"Job {job_id} not found")
                if job.is_terminal:
                    raise ValueError(
                        f"Job {job_id} already finished as {job.state}; "
                        "requeue it before editing its request"
                    )
                synced = self._synced(job)
                if vram_mb is not None:
                    if job.gpus > 0 and self._gpu_mode() == "shared" and vram_mb <= 0:
                        raise ValueError("shared GPU mode requires a positive --vram estimate per GPU")
                    if job.state != "pending":
                        raise ValueError(
                            f"Job {job_id} is {job.state}; only pending jobs can change "
                            "their VRAM reservation"
                        )
                    if vram_mb != job.vram_mb and job.run_dir and not synced:
                        raise ValueError(
                            f"Job {job_id} has already been staged; "
                            "its VRAM reservation cannot be changed safely"
                        )
                if command is not None:
                    if job.state != "pending":
                        raise ValueError(
                            f"Job {job_id} is {job.state}; only pending jobs can "
                            "change their command"
                        )
                    if command != job.command and job.run_dir and not synced:
                        raise ValueError(
                            f"Job {job_id} has already been staged on its node; "
                            "its command cannot be changed safely because the "
                            "runner may already have started it"
                        )

                resolved = {
                    "depends_on": self._edited_dependencies(
                        job_id, job.depends_on, add or [], drop or []
                    ),
                    "depends_any": self._edited_dependencies(
                        job_id, job.depends_any, add_any or [], drop_any or []
                    ),
                }
                updates: Dict[str, Any] = {
                    column: values
                    for column, values in resolved.items()
                    if values != getattr(job, column)
                }
                if vram_mb is not None and vram_mb != job.vram_mb:
                    updates["vram_mb"] = vram_mb
                if command is not None and command != job.command:
                    updates["command"] = command
                if not updates:
                    return job
                # Whatever the hold was about, the dependency answer changed.
                # A reservation-only edit must not release a held job.
                if ("depends_on" in updates or "depends_any" in updates) and job.held_reason:
                    updates["held_reason"] = None
                if not synced:
                    return self._record_edit(job, updates)

            # The node holds the job: change it there before recording it here.
            try:
                started, digests = self._amend_node(
                    synced, targets=[job_id],
                    overrides={job_id: _replace_fields(job, **updates)},
                )
            except TransportError as error:
                raise ValueError(
                    f"Job {job_id} is queued on {synced}, which cannot be reached "
                    f"({error}); it may start there at any moment, so it cannot be "
                    "changed until the node answers"
                ) from None
            if started:
                raise ValueError(
                    f"Job {job_id} has already started on {synced}; "
                    "a running job cannot be edited"
                )
            with dbm.transaction(self.conn):
                current = dbm.get_job(self.conn, job_id)
                # Still queued on the node, or started there from the edited
                # spec the moment the node took it: either way the edit holds.
                kept = current is not None and current.run_dir == job.run_dir and (
                    (self._synced(current) == synced and current.attempt == job.attempt)
                    or (current.state == "running" and current.attempt == job.attempt + 1)
                )
                if not kept:
                    raise RuntimeError(
                        f"job {job_id} changed while its node was being updated; "
                        "check it and try again"
                    )
                if job_id in digests:
                    updates["script_sha256"] = digests[job_id]
                return self._record_edit(current, updates)

    def _record_edit(self, job: Job, updates: Dict[str, Any]) -> Job:
        """Write one edit and the events that describe it."""
        dbm.update_job(self.conn, job.id, **updates)
        if "depends_on" in updates or "depends_any" in updates:
            dbm.add_event(
                self.conn,
                "job_dependencies",
                job_id=job.id,
                message=(
                    f"after={join_ids(updates.get('depends_on', job.depends_on)) or '-'} "
                    f"after-any={join_ids(updates.get('depends_any', job.depends_any)) or '-'}"
                ),
            )
        if "vram_mb" in updates:
            dbm.add_event(
                self.conn,
                "job_vram",
                job_id=job.id,
                message=(
                    f"vram {format_mb(job.vram_mb)} -> {format_mb(updates['vram_mb'])}"
                ),
                data={"before_mb": job.vram_mb, "after_mb": updates["vram_mb"]},
            )
        if "command" in updates:
            dbm.add_event(
                self.conn,
                "job_command",
                job_id=job.id,
                message="updated queued command",
                data={"before": job.command, "after": updates["command"]},
            )
        return dbm.get_job(self.conn, job.id)

    def _edited_dependencies(
        self,
        job_id: int,
        current: Sequence[int],
        additions: Sequence[int],
        removals: Sequence[int],
    ) -> List[int]:
        """One dependency list after an edit: removals first, then checked additions."""
        values = list(current)
        for dep in (int(x) for x in removals):
            while dep in values:
                values.remove(dep)
        for dep in (int(x) for x in additions):
            if dep == job_id:
                raise ValueError("A job cannot depend on itself")
            if dbm.get_job(self.conn, dep) is None:
                raise ValueError(f"Dependency job {dep} does not exist")
            if self._would_cycle(job_id, dep):
                raise ValueError(
                    f"Job {dep} already waits on job {job_id}; "
                    "that dependency would deadlock both"
                )
            if dep not in values:
                values.append(dep)
        return values

    def _would_cycle(self, job_id: int, new_dependency: int) -> bool:
        """True when `new_dependency` already waits, directly or not, on `job_id`."""
        seen: Set[int] = set()
        stack = [int(new_dependency)]
        while stack:
            current = stack.pop()
            if current == job_id:
                return True
            if current in seen:
                continue
            seen.add(current)
            dep = dbm.get_job(self.conn, current)
            if dep is None:
                continue
            stack.extend(dep.depends_on)
            stack.extend(dep.depends_any)
        return False

    def release(self, job_id: int) -> Dict[str, Any]:
        """Let a held job run by forgetting the prerequisites that died.

        The dead entries are dropped rather than merely ignored, so the release
        survives the next dispatch instead of being re-decided every tick.
        """
        with dbm.transaction(self.conn):
            job = dbm.get_job(self.conn, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found")
            if job.is_terminal:
                return {
                    "released": False,
                    "reason": f"job {job_id} already finished as {job.state}",
                    "dropped": [],
                }
            dead = self._dead_dependencies(job)
            dropped = [dep.id for dep in dead]
            if not dropped and not job.held_reason:
                return {
                    "released": False,
                    "reason": f"job {job_id} is not held",
                    "dropped": [],
                }
            updates: Dict[str, Any] = {"held_reason": None}
            if dropped:
                updates["depends_on"] = [
                    dep for dep in job.depends_on if dep not in dropped
                ]
            dbm.update_job(self.conn, job_id, **updates)
            message = (
                "released; dropped dependency "
                + ", ".join(str(dep) for dep in dropped)
                if dropped
                else "released"
            )
            dbm.add_event(self.conn, "job_released", job_id=job_id, message=message)
            return {"released": True, "reason": message, "dropped": dropped}

    def set_notes(
        self, job_id: int, text: Optional[str], *, append: bool = False
    ) -> Optional[str]:
        """Write, extend or clear a job's annotation; returns the new value.

        Notes stay editable for the whole life of a job, including after it
        finishes, so a client can record what it concluded from the result.
        """
        job = dbm.get_job(self.conn, job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        if text is None:
            value = None
        elif append and job.notes:
            value = f"{job.notes} | {text}"
        else:
            value = text
        dbm.update_job(self.conn, job_id, notes=value)
        return value

    def _change_priority(
        self, job_id: int, value: int, *, relative: bool
    ) -> Optional[int]:
        """Apply one priority change and its event in a single write transaction."""
        with dbm.transaction(self.conn):
            job = dbm.get_job(self.conn, job_id)
            if job is None:
                raise ValueError(f"Job {job_id} not found")
            if job.is_terminal:
                return None
            priority = job.priority + int(value) if relative else int(value)
            if priority != job.priority:
                dbm.update_job(self.conn, job_id, priority=priority)
                dbm.add_event(
                    self.conn,
                    "job_priority",
                    job_id=job_id,
                    message=f"priority {job.priority} -> {priority}",
                )
            return priority

    def set_priority(self, job_id: int, priority: int) -> Optional[int]:
        """Set a job's priority; returns the new value, or None when the job
        is finished (its place in the queue no longer exists to change)."""
        return self._change_priority(job_id, priority, relative=False)

    def adjust_priority(self, job_id: int, delta: int) -> Optional[int]:
        """Nudge a job's priority up or down; returns the new value."""
        return self._change_priority(job_id, delta, relative=True)

    def move_pending(self, job_id: int, delta: int) -> bool:
        """Move a pending job by `delta` slots in the dispatch order.

        Dispatch order is `priority DESC, id ASC`, so an arbitrary manual
        order can only be persisted through priorities. The new order is
        written back by walking the list once and lowering the priority of
        whichever job would otherwise sit out of place, so only the jobs
        from the insertion point onwards can change.
        """
        delta = int(delta)
        if not delta:
            return False
        with dbm.transaction(self.conn):
            # Lane jobs are ordered by their lane, not by priority. Letting
            # this rewrite their priorities would change nothing they obey
            # while quietly reshuffling the free pool around them.
            pending = [job for job in dbm.pending_jobs(self.conn) if not job.lane]
            ids = [job.id for job in pending]
            if job_id not in ids:
                return False
            index = ids.index(job_id)
            target = max(0, min(len(pending) - 1, index + delta))
            if target == index:
                return False
            moved = pending.pop(index)
            pending.insert(target, moved)
            previous = None
            for job in pending:
                if previous is not None:
                    ordered = job.priority < previous.priority or (
                        job.priority == previous.priority and job.id > previous.id
                    )
                    if not ordered:
                        job.priority = (
                            previous.priority
                            if job.id > previous.id
                            else previous.priority - 1
                        )
                        dbm.update_job(self.conn, job.id, priority=job.priority)
                previous = job
            dbm.add_event(
                self.conn,
                "job_priority",
                job_id=job_id,
                message=f"moved {'up' if delta < 0 else 'down'} to slot {target + 1}",
            )
        return True

    def cancel(self, job_id: int, *, reason: str = "cancelled by user") -> bool:
        """Cancel a job, killing its process group when it is already running."""
        immediate = self._cancel_unstaged_lane_job(job_id, reason)
        if immediate is not None:
            return immediate
        with self._operation_lease("cancel"):
            job = dbm.get_job(self.conn, job_id)
            if job is None or job.is_terminal:
                return False
            orphan_reason = None
            synced = self._synced(job)
            if synced:
                pending = self._withdraw_for_cancel(job, synced)
                if pending is not None:
                    # Closed here now; the node is told on the first pass
                    # that reaches it, and anything it started is stopped.
                    with dbm.transaction(self.conn):
                        dbm.add_orphan(self.conn, node=synced, job_id=job.id,
                                       run_dir=job.run_dir, pid=None, pgid=None,
                                       reason=pending)
                        self._mark_cancelled(job_id, reason)
                    return True
                # Adopted as running if the agent had started it.
                job = dbm.get_job(self.conn, job_id)
            if job.state == "running" and job.node:
                node = dbm.get_node(self.conn, job.node)
                if node is not None:
                    try:
                        # Stops the process only if its pid still belongs to this job.
                        self.backend(node).executor.terminate(
                            run_dir=job.run_dir, pid=job.remote_pid, pgid=job.remote_pgid
                        )
                    except TransportError:
                        orphan_reason = "cancelled while unreachable"
            with dbm.transaction(self.conn):
                if orphan_reason:
                    self._remember_orphan(job, reason=orphan_reason)
                self._mark_cancelled(job_id, reason)
                dbm.resolve_job_alerts(self.conn, job_id, "job_overdue")
            return True

    def _withdraw_for_cancel(self, job: Job, synced: str) -> Optional[str]:
        """Take a cancelled job back from its node's agent.

        Returns None when the node no longer holds it (withdrawn, or started
        and adopted as running, which the caller then stops), or the reason
        to remember the attempt for the next pass that reaches the node.
        """
        try:
            started, _digests = self._amend_node(synced, targets=[job.id], exclude=[job.id])
        except TransportError:
            return "cancelled while unreachable"
        if not started:
            return None
        current = dbm.get_job(self.conn, job.id)
        if current is not None and current.state == "running":
            return None
        # Claimed, but not reported yet. Sealing the attempt under its launch
        # lock keeps its command from ever running, and stops it if it did.
        node = dbm.get_node(self.conn, synced)
        try:
            if node is None:
                raise TransportError(f"node {synced} is not configured")
            self.backend(node).executor.reap(
                run_dir=job.run_dir, pid=None, pgid=None, mark_cancelled=True
            )
        except TransportError:
            return "cancelled while unreachable"
        return None

    def _mark_cancelled(self, job_id: int, reason: str) -> None:
        dbm.update_job(
            self.conn,
            job_id,
            state="cancelled",
            finished_at=utcnow(),
            last_error=reason,
        )
        dbm.add_event(self.conn, "job_cancelled", job_id=job_id, message=reason)

    def _cancel_unstaged_lane_job(self, job_id: int, reason: str) -> Optional[bool]:
        """Cancel local-only runner work without waiting for unrelated SSH.

        None means the existing exclusive cancellation path is required.
        The transaction races only with _node_spec's reservation: either this
        cancellation wins, or the run directory exists and we take the lease.
        Free-pool and legacy-lane launches still require the scheduler lease.
        """
        with dbm.transaction(self.conn):
            job = dbm.get_job(self.conn, job_id)
            if job is None or job.is_terminal:
                return False
            if not self._unstaged_runner_job(job, UNSTAGED_CANCEL_OWNER):
                return None
            self._mark_cancelled(job_id, reason)
            return True

    def requeue(self, job_id: int) -> bool:
        """Put a terminal job back in the queue as a fresh attempt."""
        with self._operation_lease("requeue"):
            with dbm.transaction(self.conn):
                job = dbm.get_job(self.conn, job_id)
                if job is None or not job.is_terminal:
                    return False
                # The annotation survives a re-run; the previous attempt's
                # status line does not.
                dbm.update_job(
                    self.conn,
                    job_id,
                    **_FRESH_ATTEMPT,
                    exit_code=None,
                    finished_at=None,
                    held_reason=None,
                    last_error=None,
                )
                dbm.add_event(
                    self.conn, "job_requeued", job_id=job_id, message="requeued"
                )
                dbm.resolve_job_alerts(self.conn, job_id, "job_overdue")
                self._refresh_holds({}, dbm.dependents_of(self.conn, job_id))
            return True

    # --- the tick ---------------------------------------------------------

    def tick(self, *, force: bool = False) -> Dict[str, Any]:
        """Bring the queue up to date once. Safe to call from anywhere."""
        summary: Dict[str, Any] = {
            "ran": False,
            "skipped": None,
            "nodes_up": 0,
            "nodes_down": 0,
            "nodes_ignored": 0,
            "finished": [],
            "dispatched": [],
            "errors": [],
            "alerts": [],
        }

        if not force:
            last = dbm.get_meta(self.conn, "last_tick_at")
            age = age_seconds(last)
            if age is not None and age < float(self.settings["tick_min_interval"]):
                summary["skipped"] = "rate_limited"
                return summary

        with dbm.transaction(self.conn):
            if not dbm.acquire_lock(
                self.conn, TICK_LOCK, self.owner, self._lease_ttl()
            ):
                holder = dbm.lock_holder(self.conn, TICK_LOCK)
                summary["skipped"] = "locked"
                summary["lock_owner"] = holder["owner"] if holder else None
                return summary
            dbm.set_meta(self.conn, UNSTAGED_CANCEL_OWNER, self.owner)
            dbm.set_meta(self.conn, UNSTAGED_EDIT_OWNER, self.owner)
        self._last_lease_renewal = time.monotonic()

        try:
            summary["ran"] = True
            observations = {}
            # What each reachable node reported this pass, kept for syncing
            # its agent once every node's work has been accounted for.
            reports: Dict[str, Tuple[dict, NodeProbe]] = {}
            self._reload_config()
            self._renew_tick_lease()
            self.sync_nodes_from_config()
            # Drained nodes are refreshed too. Draining stops *dispatch* onto a
            # node, and a node is usually drained precisely so its running jobs
            # can finish - which they can only be seen to do if it is probed.
            for node in dbm.get_nodes(self.conn, with_gpus=False):
                self._renew_tick_lease()
                # Ignoring is stronger than draining: it is an explicit request
                # to make no connection attempts until the node is unignored.
                if node.ignored:
                    summary["nodes_ignored"] += 1
                    continue
                # A removed server must not receive new work. Keep observing it
                # only while a running job or deferred cleanup still needs it.
                if (
                    node.name not in self._configured_nodes
                    and not dbm.live_jobs(self.conn, node.name)
                    and not dbm.list_orphans(self.conn, node.name)
                ):
                    continue
                try:
                    up = self._refresh_node(node, summary, observations, reports)
                except SchedulerLeaseLost:
                    raise
                except TransportError as error:
                    up = False
                    self._mark_node_down(node, str(error), summary)
                except Exception as error:  # a broken node must not stall the queue
                    up = False
                    self._mark_node_down(
                        node, f"{type(error).__name__}: {error}", summary
                    )
                    summary["errors"].append({"node": node.name, "error": str(error)})
                summary["nodes_up" if up else "nodes_down"] += 1

            self._renew_tick_lease()
            self._enforce_timeouts(summary, observations)
            self._refresh_holds(summary)
            self._renew_tick_lease()
            # After every node is reconciled, so each agent learns in this
            # same pass how work elsewhere ended, and what was held because of it.
            self._sync_node_agents(summary, reports)
            self._renew_tick_lease()
            self._dispatch(summary)
            dbm.set_meta(self.conn, "last_tick_at", utcnow())
        finally:
            dbm.release_lock(self.conn, TICK_LOCK, self.owner)
        return summary

    # --- pass 1: refresh --------------------------------------------------

    def _staged_jobs(self, node: Node) -> List[Job]:
        """Jobs handed to this node's agent (or, before agents, a lane
        runner) that have not been seen starting yet.

        They are still pending, but they already own a run directory, so the
        node can be asked about them the same way it is asked about running
        work - which is the only way to notice one that came and went between
        two passes, possibly long after the queue host last looked.
        """
        lanes = {lane.name for lane in dbm.get_lanes(self.conn, node.name)}
        return [
            job
            for job in dbm.list_jobs(self.conn, states=["pending"])
            if job.run_dir and (job.synced_node == node.name
                                or (job.synced_node is None and job.lane in lanes))
        ]

    def _refresh_node(
        self,
        node: Node,
        summary: Dict[str, Any],
        observations: dict,
        reports: Optional[Dict[str, Tuple[dict, NodeProbe]]] = None,
    ) -> bool:
        backend = self.backend(node)
        running = dbm.live_jobs(self.conn, node.name)
        staged = self._staged_jobs(node)

        # An unreachable node raises out of here and is marked down by tick().
        # Getting past both calls proves the node answers commands, even when
        # NVML itself is unhappy (driver reload, WSL quirk, no GPU at all).
        payload = backend.probe_gpus()
        self._renew_tick_lease()
        probe = backend.executor.probe(
            [
                (job.id, job.run_dir)
                for job in running + staged
                if job.run_dir
            ],
            timeout=float(self.settings["probe_timeout"]),
            ledger=True,
        )
        # Every reservation the placements below are planned around, this
        # queue's own included: a card its node agent took since then has to
        # be planned again, like one another queue took.
        self._ledger_seen[node.name] = [entry["name"] for entry in probe.ledger]
        for job in running:
            observed = probe.jobs.get(job.id)
            if observed is not None:
                observations[(job.id, job.attempt, job.run_dir, node.name)] = observed
        self._renew_tick_lease()

        self._reconcile_jobs(node, backend, running, probe, summary)
        self._reconcile_staged(node, backend, staged, probe, summary)
        self._reap_orphans(node, backend, summary)
        self._check_disk_space(node, probe, summary)

        gpus = self._build_gpu_states(
            node, payload, probe, dbm.live_jobs(self.conn, node.name)
        )
        dbm.replace_node_gpus(self.conn, node.name, gpus)
        self._ensure_lanes(node, gpus)
        if reports is not None:
            reports[node.name] = (payload, probe)

        error = None if payload.get("ok") else str(payload.get("error") or "")[:300]
        previous = dbm.set_node_state(
            self.conn, node.name, "up", error=error, gpu_count=len(gpus)
        )
        if previous != "up":
            dbm.add_event(
                self.conn,
                "node_up",
                node=node.name,
                message=f"{node.name} is online ({len(gpus)} GPU)",
            )
        return True

    def _sync_node_agents(
        self, summary: Dict[str, Any], reports: Dict[str, Tuple[dict, NodeProbe]]
    ) -> None:
        """Sync the agent of every node that answered this pass.

        After each node's capacity is on record, because syncing a job asks
        whether its lane could ever hold it. A node whose agent could not be
        told is down for the rest of the pass: whether it took the new spool
        is unknown, and capacity it may have promised must not be reused.
        """
        for name, (payload, probe) in reports.items():
            node = dbm.get_node(self.conn, name)
            if node is None:
                continue
            self._renew_tick_lease()
            try:
                self._sync_node_agent(node, summary, payload=payload, probe=probe)
            except SchedulerLeaseLost:
                raise
            except Exception as error:  # a broken node must not stall the queue
                message = (str(error) if isinstance(error, TransportError)
                           else f"{type(error).__name__}: {error}")
                if not isinstance(error, TransportError):
                    summary["errors"].append({"node": name, "error": str(error)})
                self._mark_node_down(node, message, summary)
                summary["nodes_up"] -= 1
                summary["nodes_down"] += 1

    def _check_disk_space(
        self, node: Node, probe: NodeProbe, summary: Dict[str, Any]
    ) -> None:
        """Alert when the filesystem holding a node's job directories fills up.

        A job's exit code, logs and result are all files under the job root. A
        node with nothing left keeps accepting work and then reports none of
        it, which from here is indistinguishable from jobs dying for no reason
        - so the queue says which it is, once per crossing rather than once per
        tick.
        """
        floor_mb = int(self.settings.get("min_disk_free_mb") or 0)
        free_mb = probe.disk_free_mb
        if not floor_mb or free_mb is None:
            return
        key = f"disk_low:{node.name}"
        low = free_mb < floor_mb
        if low == (dbm.get_meta(self.conn, key) == "1"):
            return  # nothing changed since the last pass
        dbm.set_meta(self.conn, key, "1" if low else "0")
        if not low:
            return
        message = f"{free_mb} MB free where jobs are written (below {floor_mb} MB)"
        dbm.add_event(self.conn, "node_disk_low", node=node.name, message=message)
        self._raise_alert(
            "node_disk_low",
            f"{node.name} is nearly out of disk space: {message}",
            severity="warning",
            node=node.name,
            detail=(
                "Jobs on this node can no longer write their exit code, logs "
                "or result, so finished work is reported as having vanished."
            ),
            summary=summary,
        )

    def _ensure_lanes(self, node: Node, gpus: List[dict]) -> None:
        """Give every card this queue may schedule onto a lane of its own.

        Created empty and unused: a lane only decides anything for jobs that
        were submitted to it, so existing work is unaffected. Lanes are never
        removed automatically, because a card that disappears for one probe
        must not take a queue of pending jobs with it.
        """
        mask = self._gpu_allowlists.get(node.name)
        for gpu in gpus:
            index = int(gpu.get("index", 0))
            if mask is not None and index not in mask:
                continue
            dbm.ensure_lane(
                self.conn,
                make_lane_name(node.name, [index]),
                node=node.name,
                gpu_ids=[index],
            )

    def _mark_node_down(self, node: Node, error: str, summary: Dict[str, Any]) -> None:
        previous = dbm.set_node_state(self.conn, node.name, "down", error=error[:300])
        # Stale capacity would let dispatch place jobs on a machine that is gone.
        dbm.replace_node_gpus(self.conn, node.name, [])
        if previous == "down":
            return  # already reported; do not alert once per tick
        dbm.add_event(self.conn, "node_down", node=node.name, message=error[:200])
        stranded = dbm.live_jobs(self.conn, node.name)
        title = f"{node.name} is unreachable"
        if stranded:
            title += f"; {len(stranded)} running job(s) cannot be checked"
        self._raise_alert(
            "node_down",
            title,
            node=node.name,
            detail=error[:FAILURE_DETAIL_CHARS],
            summary=summary,
        )

    # --- pass 2: reconcile ------------------------------------------------

    def _reconcile_jobs(
        self,
        node: Node,
        backend: NodeBackend,
        running: List[Job],
        probe: NodeProbe,
        summary: Dict[str, Any],
    ) -> None:
        for job in running:
            self._renew_tick_lease()
            observed = probe.jobs.get(job.id)
            if observed is None:
                if job.remote_pid is None:
                    self._resume_launch(node, backend, job, summary)
                continue  # nothing learned this round; leave the job alone
            if self._foreign(job, observed):
                self._fail_foreign(node, job, observed, summary)
                continue

            if observed.timed_out and observed.exit_code != 0:
                if not observed.alive and not _leftover_group_pids(job, probe):
                    self._finish_timeout(job, observed, summary)
                continue

            # The job's own status line is picked up whatever else happened, so
            # the last thing a job said survives into its finished record.
            progress_updates: Dict[str, Any] = {}
            if observed.progress and observed.progress != job.progress:
                progress_updates = {
                    "progress": observed.progress,
                    "progress_at": utcnow(),
                }

            if observed.finished:
                self._record_finished_job(
                    node, backend, job, observed, progress_updates, summary
                )
                continue

            if observed.alive:
                updates: Dict[str, Any] = {"heartbeat_at": utcnow(), **progress_updates}
                if job.remote_pid is None:
                    updates.update(started_at=_epoch_to_iso(observed.started_epoch) or utcnow(),
                                   last_error=None)
                if observed.pid and observed.pid != job.remote_pid:
                    updates["remote_pid"] = observed.pid
                if observed.pgid and observed.pgid != job.remote_pgid:
                    updates["remote_pgid"] = observed.pgid
                with dbm.transaction(self.conn):
                    dbm.update_job(self.conn, job.id, **updates)
                    if job.remote_pid is None:
                        dbm.add_event(self.conn, "job_started", job_id=job.id,
                                      node=node.name,
                                      message=f"pid {observed.pid} (recovered launch)",
                                      data={"pid": observed.pid, "gpu_ids": job.gpu_ids,
                                            "vram_mb": job.vram_mb, "recovered": True})
                continue

            if job.remote_pid is None:
                self._resume_launch(node, backend, job, summary)
                continue
            self._reconcile_missing_job(
                node, backend, job, probe, progress_updates, summary
            )

    def _record_finished_job(
        self,
        node: Node,
        backend: NodeBackend,
        job: Job,
        observed: JobProbe,
        progress_updates: Dict[str, Any],
        summary: Dict[str, Any],
    ) -> None:
        """Store the exit result and publish the matching event and alert."""
        dbm.resolve_job_alerts(self.conn, job.id, "job_overdue")
        exit_code = observed.exit_code
        state, result, detail, last_error = self._exit_outcome(backend, job, exit_code)
        dbm.update_job(
            self.conn,
            job.id,
            state=state,
            started_at=job.started_at or _epoch_to_iso(observed.started_epoch) or utcnow(),
            remote_pid=job.remote_pid or observed.pid,
            remote_pgid=job.remote_pgid or observed.pgid,
            exit_code=exit_code,
            finished_at=_epoch_to_iso(observed.finished_epoch) or utcnow(),
            result=result,
            last_error=last_error,
            **progress_updates,
        )
        if state == "failed":
            self._alert_job_failed(job, node.name, exit_code, detail, summary)
        dbm.add_event(
            self.conn,
            "job_finished",
            job_id=job.id,
            node=node.name,
            message=f"{state} (exit {exit_code})",
            data={"exit_code": exit_code, "state": state},
        )
        summary["finished"].append(
            {"id": job.id, "state": state, "exit_code": exit_code}
        )

    def _exit_outcome(
        self, backend: NodeBackend, job: Job, exit_code: int
    ) -> Tuple[str, Any, Optional[str], Optional[str]]:
        """(state, result, detail, last_error) for an attempt that exited.

        result.json is optional and the exit code is the authority, so a
        result that cannot be read is simply left out.
        """
        try:
            result = backend.executor.read_result(job.run_dir)
        except TransportError:
            result = None
        self._renew_tick_lease()
        if exit_code == 0:
            return "completed", result, None, None
        detail = self._failure_detail(backend, job)
        return "failed", result, detail, _with_reason(f"exit code {exit_code}", detail)

    def _alert_job_failed(
        self,
        job: Job,
        node_name: str,
        exit_code: int,
        detail: Optional[str],
        summary: Dict[str, Any],
    ) -> None:
        self._raise_alert(
            "job_failed",
            f"{job.name or 'job'} failed with exit code {exit_code}",
            job_id=job.id,
            node=node_name,
            detail=detail,
            summary=summary,
        )

    def _reconcile_missing_job(
        self,
        node: Node,
        backend: NodeBackend,
        job: Job,
        probe: NodeProbe,
        progress_updates: Dict[str, Any],
        summary: Dict[str, Any],
    ) -> None:
        """Retry a vanished attempt only when none of its processes remain."""
        # Either way the node has answered what an overdue warning was waiting for.
        dbm.resolve_job_alerts(self.conn, job.id, "job_overdue")
        # Neither alive nor holding an exit code: the process vanished.
        # Why is usually sitting in the job's own stderr - a full disk, an
        # OOM kill - so it is read once here and carried onto the record
        # rather than left in an alert nobody correlates with the job.
        detail = self._failure_detail(backend, job)
        leftovers = _leftover_group_pids(job, probe)

        if leftovers:
            # The wrapper is gone but its work is not: processes it started
            # are still in the group it created, reparented to init. No
            # exit code is ever coming, so the record has to close - but
            # starting another attempt now would run a second copy beside
            # the first, and closing quietly would leave the node holding
            # work this queue no longer mentions.
            pids = ", ".join(str(pid) for pid in leftovers[:8])
            if len(leftovers) > 8:
                pids += ", ..."
            left_behind = (
                f"{len(leftovers)} process(es) from its group are still "
                f"running (pgid {job.remote_pgid}: {pids})"
            )
        else:
            left_behind = None

        if job.attempt <= job.max_retries and job.max_retries > 0 and not leftovers:
            # The next attempt starts fresh, so the old status line must not
            # linger as if it were current.
            dbm.update_job(
                self.conn,
                job.id,
                **_FRESH_ATTEMPT,
                last_error=_with_reason("process vanished; retrying", detail),
            )
            dbm.add_event(
                self.conn,
                "job_requeued",
                job_id=job.id,
                node=node.name,
                message="process vanished; retrying",
            )
            self._raise_alert(
                "job_retried",
                f"{job.name or 'job'} vanished on {node.name}; retrying "
                f"(attempt {job.attempt + 1} of {job.max_retries + 1})",
                severity="warning",
                job_id=job.id,
                node=node.name,
                detail=detail,
                summary=summary,
            )
        else:
            last_error = _with_reason(
                "process vanished without an exit code"
                + (f"; {left_behind}" if left_behind else ""),
                detail,
            )
            dbm.update_job(
                self.conn,
                job.id,
                state="lost",
                finished_at=utcnow(),
                last_error=last_error,
                # Whatever the job last reported is the best clue about how
                # far it got, so it is kept on the record.
                **progress_updates,
            )
            dbm.add_event(
                self.conn,
                "job_lost",
                job_id=job.id,
                node=node.name,
                message=last_error[:200],
                data={"leftover_pids": leftovers} if leftovers else None,
            )
            title = f"{job.name or 'job'} vanished on {node.name} without an exit code"
            if left_behind:
                title += f"; {len(leftovers)} of its processes are still running"
                # The pids lead the detail because acting on them - looking,
                # then killing - is the only thing left to decide.
                detail = f"{left_behind}\n\n{detail or ''}".strip()
            self._raise_alert(
                "job_lost",
                title,
                job_id=job.id,
                node=node.name,
                detail=detail,
                summary=summary,
            )
            summary["finished"].append({"id": job.id, "state": "lost"})

    def _reconcile_staged(
        self,
        node: Node,
        backend: NodeBackend,
        staged: List[Job],
        probe: NodeProbe,
        summary: Dict[str, Any],
    ) -> None:
        """Settle lane jobs whose runner started them without anyone watching.

        A job handed to a runner can start and finish inside one tick, so it
        is never seen running. Its run directory is durable though, so the exit
        code is still there to be read - and reading it is what stops the job
        being staged, run, and staged again for ever.

        A staged job that simply has not started yet looks like a job with no
        process and no exit code. That is the normal case here and means
        nothing is wrong, which is why this cannot share the running-job path:
        there, the same observation means the process vanished.
        """
        for job in staged:
            self._renew_tick_lease()
            observed = probe.jobs.get(job.id)
            if observed is None:
                continue
            if self._foreign(job, observed):
                self._fail_foreign(node, job, observed, summary)
                continue

            if observed.timed_out and observed.exit_code != 0 and not observed.alive:
                job.remote_pid = observed.pid
                job.remote_pgid = observed.pgid
                if not _leftover_group_pids(job, probe):
                    dbm.update_job(self.conn, job.id, node=node.name,
                                   attempt=job.attempt + 1,
                                   remote_pid=observed.pid, remote_pgid=observed.pgid,
                                   gpu_ids=observed.gpu_ids or self._lane_gpu_ids(job),
                                   synced_node=None, script_sha256=None,
                                   started_at=_epoch_to_iso(observed.started_epoch) or utcnow())
                    self._finish_timeout(dbm.get_job(self.conn, job.id), observed, summary)
                continue

            if observed.finished:
                exit_code = observed.exit_code
                state, result, detail, last_error = self._exit_outcome(
                    backend, job, exit_code
                )
                finished_at = _epoch_to_iso(observed.finished_epoch) or utcnow()
                # The job stamped its own start, so a run that happened while
                # nobody was watching still reports the time it really took.
                started_at = (
                    job.started_at
                    or _epoch_to_iso(observed.started_epoch)
                    or finished_at
                )
                with dbm.transaction(self.conn):
                    dbm.update_job(
                        self.conn,
                        job.id,
                        state=state,
                        node=node.name,
                        gpu_ids=observed.gpu_ids or self._lane_gpu_ids(job),
                        exit_code=exit_code,
                        started_at=started_at,
                        finished_at=finished_at,
                        result=result,
                        last_error=last_error,
                        attempt=job.attempt + 1,
                        progress=observed.progress or job.progress,
                        synced_node=None,
                        script_sha256=None,
                    )
                    dbm.add_event(
                        self.conn,
                        "job_finished",
                        job_id=job.id,
                        node=node.name,
                        message=f"{state} (exit {exit_code})",
                        data={"exit_code": exit_code, "state": state, "runner": True},
                    )
                if state == "failed":
                    self._alert_job_failed(job, node.name, exit_code, detail, summary)
                summary["finished"].append(
                    {"id": job.id, "state": state, "exit_code": exit_code}
                )
                continue

            if observed.alive:
                # It started between the last pass and this one.
                with dbm.transaction(self.conn):
                    dbm.update_job(
                        self.conn,
                        job.id,
                        state="running",
                        node=node.name,
                        gpu_ids=observed.gpu_ids or self._lane_gpu_ids(job),
                        remote_pid=observed.pid,
                        remote_pgid=observed.pgid,
                        started_at=_epoch_to_iso(observed.started_epoch) or utcnow(),
                        heartbeat_at=utcnow(),
                        attempt=job.attempt + 1,
                        progress=observed.progress,
                        synced_node=None,
                        script_sha256=None,
                    )
                    dbm.add_event(
                        self.conn,
                        "job_started",
                        job_id=job.id,
                        node=node.name,
                        message=f"pid {observed.pid}"
                        + (f" (lane {job.lane})" if job.lane else " (node agent)"),
                        data={"pid": observed.pid, "lane": job.lane, "runner": True},
                    )
                summary["dispatched"].append(
                    {"id": job.id, "node": node.name, "lane": job.lane, "runner": True}
                )

    def _fail_foreign(self, node: Node, job: Job, observed: JobProbe,
                      summary: Dict[str, Any]) -> None:
        """Close a job whose run directory turned out to hold another queue's.

        Two queues that both use the flat layout name their directories by
        job ids that only mean something inside each queue. Nothing found in
        such a directory is this job's - not the pid, not the exit code, not
        the result - so none of it is taken. The attempt counts as used, so a
        requeue runs the job in a directory of its own.
        """
        reason = (f"{job.run_dir} on {node.name} holds another queue's job "
                  f"({observed.owner}); requeue this job to run it again")
        attempt = job.attempt if job.state == "running" else job.attempt + 1
        with dbm.transaction(self.conn):
            dbm.update_job(self.conn, job.id, state="failed", node=node.name,
                           attempt=attempt, remote_pid=None, remote_pgid=None,
                           finished_at=utcnow(), last_error=reason)
            dbm.add_event(self.conn, "job_finished", job_id=job.id, node=node.name,
                          message=f"failed: {reason}",
                          data={"state": "failed", "foreign_owner": observed.owner})
        self._raise_alert("job_failed", f"{job.name or 'job'} collided with another queue's job",
                          job_id=job.id, node=node.name, detail=reason, summary=summary)
        summary["finished"].append({"id": job.id, "state": "failed", "exit_code": None})

    def _bound_node(self, job: Job) -> Optional[str]:
        """The one node a job outside any lane can run on, when that is known
        before it starts: named with --node, a pool on a single node, or the
        only node the queue has. Such a job is handed to that node's agent,
        which starts it there whether or not the queue host is around."""
        if job.lane:
            return None
        if job.node_constraint:
            name = job.node_constraint
        else:
            members = self._pool_members(job.pool)
            names = set(members) if members is not None else set(self._configured_nodes)
            if len(names) != 1:
                return None
            name = next(iter(names))
        return name if name in self._configured_nodes else None

    def _lane_gpu_ids(self, job: Job) -> List[int]:
        lane = dbm.get_lane(self.conn, job.lane) if job.lane and job.gpus > 0 else None
        return _lane_job_gpus(lane, job)

    def _remember_orphan(self, job: Job, *, reason: str) -> None:
        """Record a process this queue closed the books on but could not kill."""
        if not job.node:
            return
        dbm.add_orphan(
            self.conn,
            node=job.node,
            job_id=job.id,
            run_dir=job.run_dir,
            pid=job.remote_pid,
            pgid=job.remote_pgid,
            reason=reason,
        )

    # Orphans the user called off. Their node's own record should say so too,
    # instead of showing the TERM that finally stopped them as a failure.
    _CANCELLED_ORPHANS = (
        "cancelled while unreachable",
        "started by the lane runner after being cancelled",
    )

    def _reap_orphans(
        self, node: Node, backend: NodeBackend, summary: Dict[str, Any]
    ) -> None:
        """Kill processes belonging to jobs whose records were already closed.

        A job cancelled or timed out while its node was unreachable keeps its
        GPU until someone notices. This is the "someone": the first probe that
        gets through finishes the job the cancel could not.
        """
        for orphan in dbm.list_orphans(self.conn, node.name):
            self._renew_tick_lease()
            try:
                if self._correct_timeout_orphan(orphan, backend, summary):
                    dbm.drop_orphan(self.conn, orphan["id"])
                    continue
                killed = backend.executor.reap(
                    run_dir=orphan["run_dir"],
                    pid=orphan["pid"],
                    pgid=orphan["pgid"],
                    mark_cancelled=orphan["reason"] in self._CANCELLED_ORPHANS,
                )
            except TransportError:
                continue  # still unreachable; the row keeps it on the list
            self._renew_tick_lease()
            dbm.drop_orphan(self.conn, orphan["id"])
            if not killed:
                continue  # already gone on its own, which is the usual case
            dbm.add_event(
                self.conn,
                "job_reaped",
                job_id=orphan["job_id"],
                node=node.name,
                message=f"killed a leftover process ({orphan['reason']})",
            )
            summary.setdefault("reaped", []).append(
                {"job": orphan["job_id"], "node": node.name, "pid": orphan["pid"]}
            )

    def _correct_timeout_orphan(self, orphan: dict, backend: NodeBackend,
                                summary: Dict[str, Any]) -> bool:
        """Repair only an unreachable timeout belonging to the current attempt."""
        if orphan["reason"] not in (
            "timed out while unreachable", "timed out with its node gone"
        ):
            return False
        job = dbm.get_job(self.conn, orphan["job_id"])
        if (job is None or job.state != "timeout" or not job.run_dir
                or job.run_dir != orphan["run_dir"] or job.node != orphan["node"]
                or job.remote_pid != orphan["pid"]):
            return False
        probe = backend.executor.probe([(job.id, job.run_dir)],
                                       timeout=float(self.settings["probe_timeout"]))
        observed = probe.jobs.get(job.id)
        if (observed is None or not observed.finished or observed.timed_out
                or self._foreign(job, observed)):
            return False
        # Old runners did not leave a timeout marker. A nonzero exit at the
        # runtime limit may be a real runner timeout, so correct it only when
        # the node's own start/finish timestamps prove it ended before the limit.
        if observed.exit_code != 0 and (
            not job.max_runtime_s or observed.started_epoch is None
            or observed.finished_epoch is None
            or not 0 <= observed.finished_epoch - observed.started_epoch < job.max_runtime_s
        ):
            return False
        finished = _epoch_to_iso(observed.finished_epoch)
        recorded_at = parse_ts(job.finished_at)
        if not finished or recorded_at is None or parse_ts(finished) > recorded_at:
            return False
        result = backend.executor.read_result(job.run_dir)
        self._renew_tick_lease()
        state = "completed" if observed.exit_code == 0 else "failed"
        with dbm.transaction(self.conn):
            current = dbm.get_job(self.conn, job.id)
            if (current is None or current.state != "timeout"
                    or current.attempt != job.attempt or current.run_dir != job.run_dir):
                return False
            dbm.update_job(self.conn, job.id, state=state, exit_code=observed.exit_code,
                           finished_at=finished, result=result,
                           last_error=None if state == "completed" else f"exit code {observed.exit_code}")
            dbm.resolve_job_alerts(self.conn, job.id, "job_timeout")
            dbm.add_event(self.conn, "job_corrected", job_id=job.id, node=job.node,
                          message=f"unreachable timeout corrected to {state}",
                          data={"attempt": job.attempt, "run_dir": job.run_dir,
                                "previous_state": "timeout", "state": state})
        summary.setdefault("corrected", []).append({"id": job.id, "state": state})
        return True

    def _record_overdue(self, job: Job, summary: Dict[str, Any]) -> None:
        if job.overdue_at:
            return
        message = "Runtime limit exceeded; outcome is unconfirmed. Waiting for node evidence."
        with dbm.transaction(self.conn):
            dbm.update_job(self.conn, job.id, overdue_at=utcnow())
            dbm.add_event(self.conn, "job_overdue", job_id=job.id, node=job.node,
                          message=message, data={"attempt": job.attempt, "run_dir": job.run_dir})
            self._raise_alert("job_overdue", message, severity="warning", job_id=job.id,
                              node=job.node, summary=summary)

    def _finish_timeout(self, job: Job, observed, summary: Dict[str, Any]) -> None:
        with dbm.transaction(self.conn):
            dbm.update_job(self.conn, job.id, state="timeout", exit_code=observed.exit_code,
                           finished_at=_epoch_to_iso(observed.finished_epoch) or utcnow(),
                           last_error=f"exceeded max runtime of {job.max_runtime_s}s")
            dbm.resolve_job_alerts(self.conn, job.id, "job_overdue")
            dbm.add_event(self.conn, "job_timeout", job_id=job.id, node=job.node,
                          message="node confirmed timeout termination",
                          data={"attempt": job.attempt, "run_dir": job.run_dir})
            self._raise_alert("job_timeout", f"{job.name or 'job'} exceeded its runtime limit (limit {job.max_runtime_s}s)",
                              job_id=job.id, node=job.node, summary=summary)
        summary["finished"].append({"id": job.id, "state": "timeout"})

    def _enforce_timeouts(self, summary: Dict[str, Any], observations: dict) -> None:
        for job in dbm.live_jobs(self.conn):
            self._renew_tick_lease()
            if not job.max_runtime_s:
                continue
            elapsed = job.elapsed_seconds()
            if elapsed is None or elapsed <= job.max_runtime_s:
                continue
            observed = observations.get((job.id, job.attempt, job.run_dir, job.node))
            node = dbm.get_node(self.conn, job.node) if job.node else None
            if node is None or observed is None or not observed.alive:
                self._record_overdue(job, summary)
                continue
            backend = self.backend(node)
            try:
                backend.executor.request_timeout(run_dir=job.run_dir,
                                                 pid=job.remote_pid, pgid=job.remote_pgid)
                probe = backend.executor.probe([(job.id, job.run_dir)],
                                               timeout=float(self.settings["probe_timeout"]))
                self._renew_tick_lease()
                self._reconcile_jobs(node, backend, [job], probe, summary)
            except TransportError:
                self._record_overdue(job, summary)

    def _failure_detail(self, backend: NodeBackend, job: Job) -> Optional[str]:
        """Fetch why a job died, so the reason is readable without a second trip.

        stderr is where a crash normally lands; a job that logs everything to
        stdout still gets an explanation rather than an empty alert.
        """
        if not job.run_dir:
            return None
        for stream in ("stderr", "stdout"):
            self._renew_tick_lease()
            try:
                text = backend.executor.read_log(
                    job.run_dir, stream=stream, lines=FAILURE_LOG_LINES
                )
            except TransportError:
                return None
            text = (text or "").strip()
            if text:
                return text[-FAILURE_DETAIL_CHARS:]
        return None

    def _raise_alert(
        self,
        kind: str,
        title: str,
        *,
        severity: str = "error",
        job_id: Optional[int] = None,
        node: Optional[str] = None,
        detail: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        alert_id = dbm.add_alert(
            self.conn,
            kind,
            title,
            severity=severity,
            job_id=job_id,
            node=node,
            detail=detail,
        )
        if summary is not None:
            summary.setdefault("alerts", []).append(
                {"id": alert_id, "kind": kind, "title": title, "job_id": job_id}
            )

    # --- capacity accounting ----------------------------------------------

    def _build_gpu_states(
        self,
        node: Node,
        payload: dict,
        probe: NodeProbe,
        running: List[Job],
    ) -> List[dict]:
        """Turn an NVML snapshot into per-GPU budgets.

        Memory on a card is split into three buckets: what this queue's jobs
        actually use, what everything else uses, and what the queue has promised
        to jobs that have not grown into their reservation yet.
        """
        pgid_to_job = {job.remote_pgid: job.id for job in running if job.remote_pgid}
        pid_to_job = {job.remote_pid: job.id for job in running if job.remote_pid}
        job_names = {job.id: job.name for job in running}
        # Other queues' reservations on this node, from its ledger.
        others = ledger_mod.others(probe.ledger, self.queue_id)
        other_by_pid = {entry["pid"]: entry for entry in others if entry.get("pid")}
        other_by_group = {entry["pgid"]: entry for entry in others if entry.get("pgid")}
        # (reservation name, gpu_index) -> MiB its processes use
        other_measured: Dict[Tuple[str, int], int] = {}

        measured: Dict[Tuple[int, int], int] = {}  # (job_id, gpu_index) -> MiB
        states: List[dict] = []

        for entry in payload.get("gpus") or []:
            index = int(entry.get("gpu_index") or 0)
            total_mb = _bytes_to_mb(entry.get("memory_total_bytes"))
            used_mb = _bytes_to_mb(entry.get("memory_used_bytes"))

            processes = entry.get("processes") or []
            ours_mb = 0
            external_procs = 0
            # How much of the card's usage NVML managed to attribute to anyone.
            # WSL lists the processes but reports no memory for them, which is a
            # different failure from listing nothing at all.
            reported_mb = 0
            # Foreign work is what the queue schedules around, so it is recorded
            # rather than merely counted: a card that looks full should be able
            # to say who filled it, queue job or not.
            process_rows: List[dict] = []
            for process in processes:
                pid = process.get("pid")
                process_mb = _bytes_to_mb(process.get("used_gpu_memory_bytes"))
                reported_mb += process_mb
                # A job's GPU process is usually a child of its run.sh, so match
                # on the process group first and fall back to the pid itself.
                job_id = pid_to_job.get(pid)
                if job_id is None:
                    job_id = pgid_to_job.get(probe.process_groups.get(pid))
                other = None
                if job_id is None:
                    other = other_by_pid.get(pid) or other_by_group.get(
                        probe.process_groups.get(pid)
                    )
                process_rows.append(
                    GpuProcess(
                        pid=int(pid or 0),
                        mem_mb=process_mb,
                        name=process.get("process_name"),
                        username=process.get("username"),
                        kind=process.get("type"),
                        job_id=job_id,
                        job_name=job_names.get(job_id),
                        queue=ledger_mod.label(other) if other else None,
                    ).to_dict()
                )
                if job_id is None:
                    external_procs += 1
                    if other is not None:
                        key = (other["name"], index)
                        other_measured[key] = other_measured.get(key, 0) + process_mb
                    continue
                ours_mb += process_mb
                key = (job_id, index)
                measured[key] = measured.get(key, 0) + process_mb

            # Biggest consumer first, and bounded: a busy display server can list
            # dozens of tiny graphics contexts nobody needs stored.
            process_rows.sort(key=lambda row: row["mem_mb"], reverse=True)
            del process_rows[MAX_RECORDED_GPU_PROCESSES:]

            on_gpu = [job for job in running if index in job.gpu_ids]
            reserved_mb = sum(
                max(job.vram_mb, measured.get((job.id, index), 0)) for job in on_gpu
            )
            # Another queue's reservation is charged in full until its job
            # grows into it, exactly as this queue's own are. Counting only
            # what NVML sees would let two queues promise the same memory.
            held = [entry for entry in others if index in (entry.get("gpu_ids") or [])]
            held_mb = sum(int(entry.get("vram_mb") or 0) for entry in held)
            promised_mb = sum(
                max(0, int(entry.get("vram_mb") or 0) - other_measured.get((entry["name"], index), 0))
                for entry in held
            )
            # Exclusive placement must see a reserved card as taken even
            # before the job holding it shows up in NVML.
            external_procs += sum(1 for entry in held if (entry["name"], index) not in other_measured)

            if reported_mb > 0 or not (on_gpu or held):
                attribution = "processes"
                external_mb = max(0, used_mb - ours_mb) + promised_mb
            elif not on_gpu:
                # NVML attributes nothing, so other queues' jobs cannot be
                # measured: their reservations are charged whole.
                attribution = "blind"
                external_mb = max(held_mb, used_mb)
            else:
                # Memory is in use, this queue has jobs here, and NVML attributed
                # none of it - the WSL case, where the card is driven from
                # Windows. It shows up two ways: no process list at all, or a
                # process list whose memory figures are all zero. Either way,
                # credit our jobs up to their reservation rather than charging
                # them once as "external" and again as "reserved".
                attribution = "blind"
                external_mb = max(held_mb, used_mb - reserved_mb)

            states.append(
                {
                    "index": index,
                    "name": entry.get("name"),
                    "mem_total_mb": total_mb,
                    "mem_used_mb": used_mb,
                    "util_percent": entry.get("gpu_util_percent"),
                    "mem_util_percent": entry.get("memory_util_percent"),
                    "temperature_c": entry.get("temperature_c"),
                    "external_mem_mb": external_mb,
                    "external_procs": external_procs,
                    "queue_mem_mb": ours_mb,
                    "attribution": attribution,
                    "reserved_mb": reserved_mb,
                    "queue_jobs": len(on_gpu),
                    "processes": process_rows,
                }
            )

        # Record each job's real footprint so the TUI can show promised vs used.
        totals: Dict[int, int] = {}
        for (job_id, _index), value in measured.items():
            totals[job_id] = totals.get(job_id, 0) + value
        for job in running:
            new_value = totals.get(job.id)
            if new_value is not None and new_value != job.gpu_mem_mb:
                dbm.update_job(self.conn, job.id, gpu_mem_mb=new_value)

        return states

    # --- pass 3: dispatch -------------------------------------------------

    def _gpu_mode(self) -> str:
        return validate_gpu_mode(self.settings)

    def _max_gpu_jobs(self) -> int:
        return 1 if self._gpu_mode() == "exclusive" else int(self.settings["max_jobs_per_gpu"])

    def _needs_vram_estimate(self, job: Job) -> bool:
        """Existing exclusive grants remain valid when shared mode is enabled."""
        return (
            self._gpu_mode() == "shared"
            and job.gpus > 0
            and job.vram_mb <= 0
            and not (job.run_dir and job.allocation_mode == "exclusive")
        )

    def _gpu_budgets(self, node: Node, *, staging_lane: Optional[str] = None) -> List[GpuBudget]:
        """Include starts not yet seen by NVML and promises made to runners.

        A staged run directory is a durable resource reservation: the runner
        can start it at any time, including while the controller is offline.
        Keep charging it until reconciliation proves that attempt finished.
        """
        live = dbm.live_jobs(self.conn, node.name)
        staged = self._runnable_promises(self._staged_jobs(node))
        staged_gpu_ids = {j.id: self._lane_gpu_ids(j) for j in staged}
        headroom = int(self.settings["headroom_mb"])
        exclusive = self._gpu_mode() == "exclusive"
        concurrency = {lane.name: lane.concurrency for lane in dbm.get_lanes(self.conn, node.name)}
        out = []
        for gpu in self._schedulable_gpus(node):
            active = [j for j in live if gpu.index in j.gpu_ids]
            promised = [j for j in staged if gpu.index in staged_gpu_ids[j.id]]
            if exclusive:
                reserved = max(gpu.reserved_mb, sum(j.vram_mb for j in active))
                reserved += sum(j.vram_mb for j in promised)
                # An exclusive runner lane owns the card across its staged
                # sequence. It may prefetch its successor without promising
                # that card to another lane or to the ordinary queue.
                occupied = any(not j.lane or j.lane != staging_lane for j in active + promised)
                jobs = int(occupied or bool(gpu.external_procs))
                if staging_lane is not None:
                    reserved = 0  # same-lane jobs run serially, never together
            else:
                reserved, jobs = _shared_charge(gpu, active, promised, concurrency, staging_lane)
                if any(j.allocation_mode == "exclusive" for j in active + promised):
                    jobs = max(jobs, self._max_gpu_jobs())
            out.append(GpuBudget(
                node=node.name, index=gpu.index,
                free_mb=max(0, gpu.mem_total_mb - gpu.external_mem_mb - reserved - headroom),
                jobs=jobs, util_percent=int(gpu.util_percent or 0),
            ))
        # Jobs whose node chooses their cards are charged where this queue
        # would have placed them, which is where the agent, ranking the cards
        # the same way, puts them: the free pool must not take what a job
        # already handed to the node is about to start on.
        dynamic = [j for j in staged if j.gpus > 0 and not staged_gpu_ids[j.id]]
        for job in sorted(dynamic, key=lambda j: (-int(j.priority or 0), j.id)):
            placement = self._find_placement(
                job, [node], {node.name: out}, self._max_gpu_jobs(), None, set()
            )
            if placement is not None:
                _charge_budgets(out, placement[1], job.vram_mb)
        return out

    def _promised_cpu_starts(self, node: Node) -> int:
        """CPU slots the node's agent is about to use: one for each CPU job it
        holds outside any lane, and in a lane only for those among the jobs it
        may run beside what already runs there."""
        staged = self._runnable_promises(self._staged_jobs(node))
        count = len([job for job in staged if not job.lane and job.gpus <= 0])
        running: Dict[str, int] = {}
        for job in dbm.live_jobs(self.conn, node.name):
            if job.lane:
                running[job.lane] = running.get(job.lane, 0) + 1
        by_lane: Dict[str, List[Job]] = {}
        for job in staged:
            if job.lane:
                by_lane.setdefault(job.lane, []).append(job)
        for name, jobs in by_lane.items():
            lane = dbm.get_lane(self.conn, name)
            room = max(0, self._agent_lane_limit(lane) - running.get(name, 0))
            count += len([job for job in sorted(jobs, key=_lane_order)[:room] if job.gpus <= 0])
        return count

    def _agent_lane_limit(self, lane: Optional[Lane]) -> int:
        """How many of a lane's jobs its node's agent runs at once."""
        if self._gpu_mode() == "exclusive":
            return 1
        limit = max(1, int(lane.concurrency if lane else 1))
        return max(1, min(limit, self._max_gpu_jobs() or limit))

    def _runnable_promises(self, staged: List[Job]) -> List[Job]:
        """Jobs handed to a node that can run before someone decides something.

        A held job runs only once a person releases it, and in a lane nothing
        behind it runs either, so neither holds capacity in the meantime. A
        lane holds its next jobs whatever they wait for, since they start the
        moment their turn comes; a job outside any lane holds nothing until
        its dependencies are met, as it would waiting on the queue host.
        """
        blocked: Set[str] = set()
        out = []
        for job in sorted(staged, key=lambda j: (j.lane or "", _lane_order(j))):
            if job.lane and job.lane in blocked:
                continue
            if job.held_reason:
                if job.lane:
                    blocked.add(job.lane)
                continue
            if not job.lane and not self._dependencies_ready(job)[0]:
                continue
            out.append(job)
        return out

    def _schedulable_gpus(self, node: Node):
        """GPUs available to new queue placements on a node."""
        mask = self._gpu_allowlists.get(node.name)
        if mask is None:
            return list(node.gpus)
        return [gpu for gpu in node.gpus if gpu.index in mask]

    def _dispatch(self, summary: Dict[str, Any]) -> None:
        pending = dbm.pending_jobs(self.conn)
        if not pending:
            return

        all_nodes = [
            node
            for node in dbm.get_nodes(self.conn)
            if node.name in self._configured_nodes
        ]
        # Everything the queue knows a GPU about, drained or not. Used only to
        # tell "waiting for room" apart from "will never fit anywhere"; a node
        # that is down has no GPU rows, so it cannot make a job look doomed.
        inventory = [node for node in all_nodes if node.gpus]
        nodes = [node for node in all_nodes if node.is_schedulable]

        headroom = int(self.settings["headroom_mb"])
        max_jobs = self._max_gpu_jobs()
        # CPU-only jobs are held to a count per node, since they reserve no
        # memory for anything else to schedule around.
        max_cpu_jobs = int(self.settings.get("max_cpu_jobs_per_node") or 0)
        cpu_slots: Dict[str, int] = {}
        if max_cpu_jobs > 0:
            running_cpu: Dict[str, int] = {}
            for job in dbm.live_jobs(self.conn):
                if job.gpus <= 0 and job.node:
                    running_cpu[job.node] = running_cpu.get(job.node, 0) + 1
            for node in nodes:
                cpu_slots[node.name] = max(
                    0, max_cpu_jobs - running_cpu.get(node.name, 0)
                    - self._promised_cpu_starts(node)
                )

        budgets = {node.name: self._gpu_budgets(node) for node in nodes}

        # Lanes are an explicit order a person wrote down, so they are placed
        # before the opportunistic pool competes for the same budget.
        lane_pending = [job for job in pending if job.lane]
        # A job bound to one node is that node's agent's to start, and one an
        # agent was handed stays its own until a sync of that node takes it
        # back: placing it elsewhere meanwhile could run it twice.
        free_pending = [job for job in pending
                        if not job.lane and self._bound_node(job) is None and not job.synced_node]
        if lane_pending:
            self._dispatch_lanes(
                lane_pending, nodes, budgets, inventory, headroom, max_jobs, summary
            )

        nodes_by_name = {node.name: node for node in nodes}
        for job in free_pending:
            self._renew_tick_lease()
            if self._gate(job, inventory, headroom, summary) is not None:
                continue

            excluded: Set[str] = set()
            launch_errors: List[Tuple[str, str]] = []
            launched = False
            while True:
                placement = self._find_placement(
                    job,
                    nodes,
                    budgets,
                    max_jobs,
                    cpu_slots if max_cpu_jobs > 0 else None,
                    excluded_nodes=excluded,
                )
                if placement is None:
                    break
                node_name, gpu_ids = placement
                try:
                    self._launch(nodes_by_name[node_name], job, gpu_ids)
                except LaunchBusy as error:
                    # Another queue took the card a moment ago. Try elsewhere
                    # now, or here again on the next pass; nothing failed.
                    summary.setdefault("busy", []).append({"job": job.id, "error": str(error)})
                    excluded.add(node_name)
                    self._renew_tick_lease()
                    continue
                except LaunchRejected as error:
                    launch_errors.append((node_name, str(error)))
                    summary["errors"].append({"job": job.id, "error": str(error)})
                    excluded.add(node_name)
                    self._renew_tick_lease()
                    continue
                except TransportError as error:
                    # A channel failure may happen after the remote process was
                    # started. Do not try a second node in that uncertain case.
                    launch_errors.append((node_name, str(error)))
                    summary["errors"].append({"job": job.id, "error": str(error)})
                else:
                    launched = True
                self._renew_tick_lease()
                # The durable intent owns this placement even when its launch
                # acknowledgement was lost, so it is charged either way.
                if job.gpus <= 0 and node_name in cpu_slots:
                    cpu_slots[node_name] = max(0, cpu_slots[node_name] - 1)
                _charge_budgets(budgets[node_name], gpu_ids, job.vram_mb)
                if launched:
                    summary["dispatched"].append(
                        {"id": job.id, "node": node_name, "gpu_ids": gpu_ids}
                    )
                break

            if not launched and launch_errors:
                self._report_launch_failure(job, launch_errors, summary)

    def _request_hold_reason(self, job: Job) -> Optional[str]:
        """Why the job's own request cannot be placed until someone edits it.

        These holds are lifted by changing the job or the configuration, not
        by a dependency finishing, so the dependency pass leaves them alone.
        """
        if self._needs_vram_estimate(job):
            return "shared GPU mode requires a positive --vram estimate per GPU; use job edit --vram"
        if job.pool and job.pool not in self._pools:
            # Removed or renamed in the configuration. Failing the job would
            # destroy it over an edit that may be undone; it waits instead.
            return f"pool {job.pool} is no longer configured; restore it under queue.pools or cancel the job"
        if job.gpu_constraint and not job.lane and job.node_constraint:
            allowed = self._gpu_allowlists.get(job.node_constraint)
            outside = [] if allowed is None else [
                index for index in job.gpu_constraint if index not in allowed
            ]
            if outside:
                # Same reasoning as a removed pool: the edit may be undone.
                return (
                    f"GPU {join_ids(outside)} on {job.node_constraint} is outside "
                    "the node's gpu_ids allowlist; restore it or cancel the job"
                )
        return None

    def _gate(
        self,
        job: Job,
        inventory: List[Node],
        headroom: int,
        summary: Dict[str, Any],
    ) -> Optional[str]:
        """Decide whether a pending job may be placed at all.

        Returns None when it may, or why not: `impossible` (the job was just
        failed, nothing could ever host it), `held` (a dependency ended badly)
        or `waiting` (a dependency has not finished yet). `gone` means the
        pending snapshot is stale. Lanes and the free pool share this gate.
        """
        with dbm.transaction(self.conn):
            current = dbm.get_job(self.conn, job.id)
            if (current is None or current.state != "pending"
                    or current.attempt != job.attempt or current.lane != job.lane):
                return "gone"
            job = current
            reason = self._request_hold_reason(job)
            if reason:
                if job.held_reason != reason:
                    dbm.update_job(self.conn, job.id, held_reason=reason)
                    dbm.add_event(self.conn, "job_held", job_id=job.id, message=reason)
                return "held"
            impossible = self._impossible_reason(job, inventory, headroom)
            if impossible:
                dbm.update_job(
                    self.conn,
                    job.id,
                    state="failed",
                    finished_at=utcnow(),
                    last_error=impossible,
                )
                dbm.add_event(
                    self.conn, "job_failed", job_id=job.id, message=impossible
                )
                self._raise_alert(
                    "job_unschedulable",
                    f"{job.name or 'job'} will never run: {impossible}",
                    job_id=job.id,
                    summary=summary,
                )
                return "impossible"

            ready, hold_reason = self._dependencies_ready(job)
            if hold_reason:
                self._hold(job, hold_reason, summary)
                return "held"
            self._unhold(job)
            return None if ready else "waiting"

    def _report_launch_failure(
        self,
        job: Job,
        launch_errors: List[Tuple[str, str]],
        summary: Dict[str, Any],
    ) -> None:
        detail = "; ".join(
            f"{node_name}: {error}" for node_name, error in launch_errors
        )[:FAILURE_DETAIL_CHARS]
        message = f"launch failed: {detail}"[:500]
        # A persistent node fault should produce one warning, not one on
        # every daemon pass.
        if job.last_error == message:
            return
        last_node = launch_errors[-1][0]
        with dbm.transaction(self.conn):
            dbm.update_job(self.conn, job.id, last_error=message)
            dbm.add_event(
                self.conn,
                "job_failed",
                job_id=job.id,
                node=last_node,
                message=message[:200],
            )
            self._raise_alert(
                "launch_failed",
                f"could not start {job.name or 'job'}",
                severity="warning",
                job_id=job.id,
                node=last_node,
                detail=detail,
                summary=summary,
            )

    # --- node agents --------------------------------------------------------

    def _spool_root(self) -> str:
        """Where this queue's node agents keep their spools, on every node.

        Always the queue's own directory, even for a queue that keeps the
        flat layout for its job directories: no older process knows this
        root, and a spool shared by two such queues would let only the
        first ever sync there.
        """
        return records.queue_root(
            str(self.settings.get("node_spool_root") or node_agent.DEFAULT_SPOOL_ROOT),
            self.queue_id, records.LAYOUT_QUEUE,
        )

    def _lane_spool_root(self) -> str:
        """Where lane runners kept their spools before node agents."""
        return self._node_root(
            str(self.settings.get("lane_spool_root") or runner_agent.DEFAULT_SPOOL_ROOT)
        )

    def _agent_lanes(self, node: Node) -> List[Lane]:
        """The node's lanes whose jobs its agent starts."""
        return [lane for lane in dbm.get_lanes(self.conn, node.name) if lane.runner]

    def _node_run_dir(self, node: Node, job: Job, attempt: int) -> Optional[str]:
        try:
            return self.backend(node).executor.run_dir(job.id, attempt)
        except TransportError:
            return None

    def _node_specs(
        self,
        node: Node,
        summary: Optional[Dict[str, Any]] = None,
        *,
        exclude: Sequence[int] = (),
        overrides: Optional[Dict[int, Job]] = None,
    ) -> Tuple[List[dict], Dict[str, str], Dict[str, str]]:
        """What this node's agent is handed: every pending job whose place
        on this node is already decided, in order, with what it waits for.

        Within a tick (`summary` given), each job passes the same gate as any
        placement - except room on its cards, which the agent judges itself
        when the job's turn comes, so a card that is full right now does not
        keep the job from the node. Outside a tick only work the node already
        holds is sent again: a cancel takes work back, it never hands over
        more, and nothing behind a job the node does not have yet goes with it.

        `overrides` replaces jobs by id with how they will be once a change
        commits - an edit or a new order is shown to the node before the
        database takes it, and only if the node still holds those jobs.

        Returns the specs, the scripts to send (only those the node may lack)
        and every script by attempt, for a node that asks for one again.
        """
        specs: List[dict] = []
        send: Dict[str, str] = {}
        everything: Dict[str, str] = {}
        inventory = [node] if node.gpus else []
        headroom = int(self.settings["headroom_mb"])
        skip = {int(job_id) for job_id in exclude}
        replaced = overrides or {}
        # A drained, ignored or removed node is handed nothing new. What it
        # already holds stays there, and its agent starts none of it.
        accepting = node.is_schedulable and node.name in self._configured_nodes

        def known(job: Job) -> bool:
            return bool(job.run_dir) and job.synced_node == node.name
        for lane in self._agent_lanes(node):
            jobs = [replaced.get(job.id, job)
                    for job in dbm.lane_jobs(self.conn, lane.name, states=["pending"])]
            for job in sorted(jobs, key=_lane_order):
                if job.id in skip:
                    continue
                if summary is not None and not (accepting or known(job)):
                    break
                if summary is not None:
                    blocked = self._gate(job, inventory, headroom, summary)
                    if blocked in ("impossible", "gone"):
                        continue  # just left the queue; the lane carries on
                    job = dbm.get_job(self.conn, job.id)
                    if job is None or job.state != "pending":
                        continue
                elif not known(job):
                    break
                built = self._node_spec(node, lane, job, in_tick=summary is not None)
                if built == "gone":
                    continue
                if built is None:
                    # An edit won while the run directory was being resolved,
                    # or the node cannot name one. Never hand over what is
                    # behind it in the lane without it.
                    break
                spec, script, fresh = built
                key = _spec_key(spec)
                specs.append(spec)
                everything[key] = script
                if fresh:
                    send[key] = script
        # Jobs bound to this node outside any lane. With no order to keep,
        # one that cannot be handed over holds up nothing behind it.
        loose = [replaced.get(job.id, job) for job in dbm.pending_jobs(self.conn)
                 if not job.lane and job.id not in skip and self._bound_node(job) == node.name]
        for job in sorted(loose, key=lambda j: (-int(j.priority or 0), j.id)):
            if summary is not None and not (accepting or known(job)):
                continue
            if summary is not None:
                if self._gate(job, inventory, headroom, summary) in ("impossible", "gone"):
                    continue
                job = dbm.get_job(self.conn, job.id)
                if job is None or job.state != "pending":
                    continue
            elif not known(job):
                continue
            built = self._node_spec(node, None, job, in_tick=summary is not None)
            if built is None or built == "gone":
                continue
            spec, script, fresh = built
            key = _spec_key(spec)
            specs.append(spec)
            everything[key] = script
            if fresh:
                send[key] = script
        return specs, send, everything

    def _node_spec(self, node: Node, lane: Optional[Lane], job: Job, *, in_tick: bool):
        """(spec, script, whether the node may lack the script), "gone" when
        the job left the queue meanwhile, or None when it must wait.

        Outside a tick nothing is recorded: the job already belongs to the
        node, and what changes is recorded by whoever asked for the change,
        once the node has taken it.
        """
        attempt = job.attempt + 1
        run_dir = job.run_dir or (self._node_run_dir(node, job, attempt) if in_tick else None)
        if run_dir is None:
            return None
        spec, script = self._build_node_spec(node, lane, job, run_dir)
        digest = spec["script_sha256"]
        if not in_tick:
            return spec, script, digest != job.script_sha256
        with dbm.transaction(self.conn):
            current = dbm.get_job(self.conn, job.id)
            if (current is None or current.state != "pending" or current.attempt != job.attempt
                    or current.lane != (lane.name if lane else None)):
                return "gone"
            if (current.run_dir != job.run_dir or current.command != job.command
                    or current.vram_mb != job.vram_mb or current.workdir != job.workdir
                    or current.env != job.env or current.depends_on != job.depends_on
                    or current.depends_any != job.depends_any):
                return None
            # Recorded before the node can possibly start the attempt. A job
            # that runs and exits between two passes is found by its run
            # directory, and an edit knows the node may already hold it.
            updates: Dict[str, Any] = {}
            if current.run_dir != run_dir:
                updates.update(run_dir=run_dir, allocation_mode=self._gpu_mode())
            if current.synced_node != node.name:
                updates["synced_node"] = node.name
            if current.script_sha256 != digest:
                updates["script_sha256"] = digest
            fresh = current.synced_node != node.name or current.script_sha256 != digest
            if updates:
                dbm.update_job(self.conn, job.id, **updates)
        return spec, script, fresh

    def _build_node_spec(self, node: Node, lane: Optional[Lane], job: Job, run_dir: str):
        """The spec and script of `job`'s next attempt in `run_dir`."""
        attempt = job.attempt + 1
        gpu_ids = _lane_job_gpus(lane, job)
        # No cards known yet: the agent chooses them as the job starts.
        dynamic = job.gpus > 0 and not gpu_ids
        mode = (job.allocation_mode or "shared") if job.run_dir else self._gpu_mode()
        manifest = self._manifest(job, node=node.name, gpu_ids=gpu_ids,
                                  attempt=attempt, allocation_mode=mode)
        script = build_run_script(
            job_id=job.id, job_name=job.name, command=job.command, run_dir=run_dir,
            workdir=job.workdir, env=job.env, gpu_ids=gpu_ids, node_name=node.name,
            manifest=manifest, assigned_gpus=dynamic,
        )
        reservation = None
        if job.gpus > 0:
            # Recorded in the node's ledger by the agent as it starts the
            # job, with the cards it chose.
            reservation = ledger_mod.build_entry(
                queue_id=self.queue_id, queue_host=records.host_label(),
                owner=manifest["owner"], job_id=job.id, attempt=attempt, run_dir=run_dir,
                gpu_ids=gpu_ids, vram_mb=job.vram_mb, mode=mode,
                kind="lane" if lane else "node",
            )
        spec = {
            "job_id": job.id,
            "attempt": attempt,
            "name": job.name,
            "run_dir": run_dir,
            # The agent refuses a run directory holding someone else's job.
            "owner": manifest["owner"],
            "queue_id": self.queue_id,
            "lane": lane.name if lane else None,
            "seq": (job.lane_seq or job.id) if lane else None,
            "priority": int(job.priority or 0),
            "gpus": int(job.gpus),
            "gpu_ids": gpu_ids,
            "gpu_choices": self._gpu_choices(node, job) if dynamic else [],
            "vram_mb": int(job.vram_mb or 0),
            "gpu_mode": mode,
            "max_runtime_s": job.max_runtime_s,
            "depends_on": list(job.depends_on),
            "depends_any": list(job.depends_any),
            # A held job keeps its place and blocks its lane on the node too.
            "held": job.held_reason,
            "reservation": reservation,
            "script_sha256": node_agent.script_digest(script),
        }
        return spec, script

    def _gpu_choices(self, node: Node, job: Job) -> List[int]:
        """The cards the agent may give a job that names none: the node's
        queue GPUs, narrowed to its pool's on that node."""
        if node.gpus:
            choices = [gpu.index for gpu in self._schedulable_gpus(node)]
        else:
            choices = sorted(self._gpu_allowlists.get(node.name) or [])
        members = self._pool_members(job.pool)
        allowed = members.get(node.name) if members is not None else None
        return [index for index in choices if allowed is None or index in allowed]

    def _node_deps(self, node: Node, specs: Sequence[dict]) -> Dict[str, dict]:
        """What the node may know about every job its specs wait for.

        A job of this node - running there, or handed to its agent - is
        resolved by the agent from its run directory, which is what lets a
        dependency on it be met with the queue host away. Anything else is
        reported as the queue last saw it.
        """
        local = {spec["job_id"]: spec for spec in specs}
        wanted = sorted({int(dep) for spec in specs
                         for dep in list(spec["depends_on"]) + list(spec["depends_any"])})
        deps: Dict[str, dict] = {}
        for dep_id in wanted:
            dep = dbm.get_job(self.conn, dep_id)
            if dep_id in local and dep is not None:
                spec = local[dep_id]
                deps[str(dep_id)] = {"local": True, "run_dir": spec["run_dir"],
                                     "owner": spec["owner"],
                                     "may_retry": _may_retry(dep, spec["attempt"])}
            elif dep is None:
                deps[str(dep_id)] = {"local": False, "terminal": True, "state": "missing"}
            elif dep.is_terminal:
                deps[str(dep_id)] = {"local": False, "terminal": True, "state": dep.state}
            elif dep.state == "running" and dep.node == node.name and dep.run_dir:
                deps[str(dep_id)] = {
                    "local": True, "run_dir": dep.run_dir,
                    "owner": records.manifest_owner(self.queue_id, dep.id, dep.attempt,
                                                    dep.created_at),
                    "may_retry": _may_retry(dep, dep.attempt),
                }
            else:
                deps[str(dep_id)] = {"local": False, "terminal": False, "state": dep.state}
        return deps

    def _node_agent_config(self, node: Node) -> Dict[str, Any]:
        mask = self._gpu_allowlists.get(node.name)
        return {
            "queue_id": self.queue_id,
            "queue_host": records.host_label(),
            "node": node.name,
            "gpu_mode": self._gpu_mode(),
            "headroom_mb": int(self.settings["headroom_mb"]),
            "max_jobs_per_gpu": self._max_gpu_jobs(),
            "max_cpu_jobs_per_node": int(self.settings.get("max_cpu_jobs_per_node") or 0),
            # Every CPU job of this queue running there, by run directory: the
            # agent counts the ones it did not start itself against the same
            # limit as its own, and only it knows which those are.
            "cpu_runs": sorted(
                job.run_dir for job in dbm.live_jobs(self.conn, node.name)
                if job.gpus <= 0 and job.run_dir
            ),
            "placement": str(self.settings.get("placement") or "spread"),
            "gpu_allowlist": sorted(mask) if mask is not None else None,
            # A drained, ignored or removed node starts nothing new.
            "paused": bool(not node.enabled or node.ignored
                           or node.name not in self._configured_nodes),
            "lanes": {
                lane.name: {"gpu_ids": lane.gpu_ids, "concurrency": lane.concurrency,
                            "paused": bool(lane.paused)}
                for lane in self._agent_lanes(node)
            },
            "interval": float(
                self.settings.get("lane_poll_interval") or node_agent.DEFAULT_INTERVAL
            ),
            "idle_exit": float(
                self.settings.get("lane_idle_exit") or node_agent.DEFAULT_IDLE_EXIT
            ),
            "watchdog": self._watchdog_mode(),
        }

    def _watchdog_mode(self) -> str:
        mode = str(self.settings.get("node_watchdog") or "auto").lower()
        return mode if mode in ("auto", "cron", "none") else "auto"

    def _legacy_lanes(self, node: Node) -> List[dict]:
        """Lane runner spools from before node agents, until this node's
        have been taken over once."""
        if (dbm.get_meta(self.conn, "lane_runners") == "none"
                or dbm.get_meta(self.conn, f"node_agent_migrated:{node.name}") == "1"):
            return []
        return node_agent.legacy_lanes(
            [lane.name for lane in dbm.get_lanes(self.conn, node.name)], self._lane_spool_root()
        )

    def _sync_node_agent(
        self,
        node: Node,
        summary: Optional[Dict[str, Any]],
        *,
        payload: Optional[dict] = None,
        probe: Optional[NodeProbe] = None,
        exclude: Sequence[int] = (),
        overrides: Optional[Dict[int, Job]] = None,
        require: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Keep this node's agent stocked, alive and observed, in one round trip.

        With `require` (attempt key -> run directory), the node applies none
        of it when any of those attempts was already taken, and says so in
        the report's `refused`.

        Returns the node's report, with the digest of every script it now
        holds by job id (`digests`). Raises TransportError when the node could
        not be told: whether it got the new spool or kept the old one is then
        unknown, and the tick treats the node as down rather than reusing
        capacity it may have promised.
        """
        backend = self.backend(node)
        in_tick = summary is not None and payload is not None
        specs, send, everything = self._node_specs(
            node, summary if in_tick else None, exclude=exclude, overrides=overrides
        )
        sent = {_spec_key(spec) for spec in specs}
        held_back = [
            job for job in dbm.list_jobs(self.conn, states=["pending"])
            if job.synced_node == node.name and job.run_dir
            and f"{job.id}-{job.attempt + 1}" not in sent
        ]
        # Running work the agent started, whose time limit it enforces.
        busy = any(job.run_dir and (job.lane or self._bound_node(job) == node.name)
                   for job in dbm.live_jobs(self.conn, node.name))
        legacy = self._legacy_lanes(node)
        agent_key = f"node_agent:{node.name}"
        if not (specs or held_back or busy or legacy or dbm.get_meta(self.conn, agent_key)):
            # This node's agent has never been, and need not be, told anything.
            return {"claimed": [], "taken": [], "digests": {}}
        deps = self._node_deps(node, specs)
        config = self._node_agent_config(node)
        check = {f"{job.id}-{job.attempt + 1}": job.run_dir for job in held_back}
        timeout = float(self.settings["launch_timeout"])

        def sync(scripts):
            return backend.node_sync(
                node_name=node.name, spool_root=self._spool_root(), queue_id=self.queue_id,
                specs=specs, deps=deps, scripts=scripts, config=config,
                want_agent=bool(specs) or busy, legacy=legacy, check=check,
                require=dict(require or {}), timeout=timeout,
            )

        try:
            report, state, agent_pid = sync(send)
            if report.get("missing"):
                # The node lost a script it was sent before: send it again now.
                report, state, agent_pid = sync(
                    {key: everything[key] for key in report["missing"] if key in everything}
                )
        except TransportError as error:
            if summary is not None:
                summary["errors"].append({"node": node.name, "error": f"node sync: {error}"})
            raise
        self._renew_if_ticking(in_tick)
        # Not running, but on purpose: it left with nothing it could start,
        # and this sync brought nothing that would change that.
        idle = bool(report.get("idle")) and not agent_pid
        if report.get("refused"):
            # Nothing changed there, so nothing here changes either.
            self._record_agent_state(node, state if agent_pid or idle else None, idle=idle)
            if state:
                self._adopt_agent_state(node, state, summary if summary is not None else {})
            return dict(report, digests={})
        if legacy:
            dbm.set_meta(self.conn, f"node_agent_migrated:{node.name}", "1")
            if report.get("migrated"):
                dbm.add_event(self.conn, "node_agent", node=node.name,
                              message="took over lane runner(s) "
                                      + ", ".join(report["migrated"]))
        if specs or busy:
            dbm.set_meta(self.conn, agent_key, "1")
        elif not report.get("taken"):
            dbm.delete_meta(self.conn, agent_key)

        # Whatever the node no longer holds, and did not start, is a local
        # record again: editable, and placeable by the queue host.
        taken = set(report.get("taken") or [])
        with dbm.transaction(self.conn):
            for job in held_back:
                current = dbm.get_job(self.conn, job.id)
                if (current is None or current.synced_node != node.name
                        or f"{job.id}-{job.attempt + 1}" in taken):
                    continue
                updates: Dict[str, Any] = {"synced_node": None, "script_sha256": None}
                if current.state == "pending" and current.run_dir == job.run_dir:
                    updates["run_dir"] = None
                dbm.update_job(self.conn, job.id, **updates)

        self._record_agent_state(node, state if agent_pid or idle else None, idle=idle)
        if (summary is not None and state and agent_pid and self._watchdog_mode() == "cron"
                and state.get("watchdog") == "absent"):
            summary["errors"].append({
                "node": node.name,
                "error": "node_watchdog is cron, but crontab cannot be used there",
            })
        if state:
            self._adopt_agent_state(node, state, summary if summary is not None else {})
            if in_tick:
                # Refresh so dispatch sees what the agent just started.
                dbm.replace_node_gpus(self.conn, node.name, self._build_gpu_states(
                    node, payload, probe, dbm.live_jobs(self.conn, node.name)
                ))
        return dict(report, digests={spec["job_id"]: spec["script_sha256"] for spec in specs})

    def _amend_node(
        self,
        node_name: str,
        *,
        targets: Sequence[int],
        overrides: Optional[Dict[int, Job]] = None,
        exclude: Sequence[int] = (),
    ) -> Tuple[Set[int], Dict[int, str]]:
        """Change what a node's agent holds before the queue records the change.

        One round trip under the node's spool lock: jobs the agent has not
        started are updated, reordered (`overrides`) or withdrawn (`exclude`)
        there, and the ones of `targets` it had already started are returned
        instead - adopted as running from the agent's own report when it lists
        them - so the caller can refuse the change rather than record one the
        node never made. Also returns the digest of each script the node holds.

        The caller holds the scheduler lease, so no pass can sync the node
        between this and the commit. Raises TransportError when the node
        cannot be told.
        """
        node = dbm.get_node(self.conn, node_name)
        if node is None:
            raise TransportError(f"node {node_name} is not configured")
        require = {}
        for job_id in targets:
            job = dbm.get_job(self.conn, int(job_id))
            if self._synced(job) == node_name:
                require[f"{job.id}-{job.attempt + 1}"] = job.run_dir
        report = self._sync_node_agent(node, None, exclude=exclude, overrides=overrides,
                                       require=require)
        started = {int(entry["job_id"]) for entry in report.get("claimed") or []}
        started |= {int(key.split("-")[0]) for key in report.get("taken") or []}
        return started & {int(job_id) for job_id in targets}, report.get("digests") or {}

    def _synced(self, job: Optional[Job]) -> Optional[str]:
        """The node whose agent holds `job`'s next attempt, or None."""
        if job is not None and job.state == "pending" and job.run_dir and job.synced_node:
            return job.synced_node
        return None

    def _renew_if_ticking(self, in_tick: bool) -> None:
        if in_tick:
            self._renew_tick_lease()

    def _record_agent_state(self, node: Node, state: Optional[dict], *,
                            idle: bool = False) -> None:
        """Show each lane what the node's agent says about it - last said,
        for an agent that is `idle`: gone until there is new work for it."""
        for lane in dbm.get_lanes(self.conn, node.name):
            if not state or not lane.runner:
                if lane.runner_state is not None:
                    dbm.update_lane(self.conn, lane.name, runner_state=None,
                                    runner_seen_at=None)
                continue
            current = [entry for entry in state.get("current") or []
                       if entry.get("lane") == lane.name]
            lane_ids = {job.id for job in dbm.lane_jobs(self.conn, lane.name, states=["pending"])}
            view = {
                "lane": lane.name,
                "agent": True,
                "idle": idle,
                "version": state.get("version"),
                "pid": state.get("pid"),
                "at": state.get("at"),
                "stopping": state.get("stopping"),
                "current": current,
                "queued": [job_id for job_id in state.get("queued") or [] if job_id in lane_ids],
                "held": {key: value for key, value in (state.get("held") or {}).items()
                         if _int_or_none(key) in lane_ids},
                "waiting": {key: value for key, value in (state.get("waiting") or {}).items()
                            if _int_or_none(key) in lane_ids},
                "finished": [entry for entry in state.get("finished") or []
                             if entry.get("job_id") in lane_ids
                             or any(entry.get("job_id") == job.id
                                    for job in dbm.lane_jobs(self.conn, lane.name))][-20:],
            }
            dbm.update_lane(self.conn, lane.name, runner_state=view, runner_seen_at=utcnow())

    def _adopt_agent_state(self, node: Node, state: dict, summary: Dict[str, Any]) -> None:
        """Record what the agent started, and stop what it should not have.

        The agent decides *when* a synced job begins; the database is still
        where a job's state lives, so every start it reports is written back
        here before anything else reasons about the queue.
        """
        for entry in state.get("current") or []:
            job_id = _int_or_none(entry.get("job_id"))
            job = dbm.get_job(self.conn, job_id) if job_id is not None else None
            if job is None:
                continue
            if job.is_terminal:
                if (job.state != "cancelled" and job.started_at
                        and job.run_dir == entry.get("run_dir")):
                    # It ran and ended, and the agent has not noticed yet.
                    continue
                # Cancelled after it was synced, and the agent claimed it
                # before the withdrawal landed. Stop it now rather than
                # leave work nobody is tracking on the card.
                self._stop_unwanted(node, job, entry, summary)
                continue
            if job.run_dir != entry.get("run_dir") or (job.lane or None) != (entry.get("lane") or None):
                # A delayed report can belong to an attempt requeued or moved
                # since it was synced. Never adopt it into the new row.
                self._stop_unwanted(node, job, entry, summary)
                continue
            if job.state == "running":
                continue
            lane = dbm.get_lane(self.conn, job.lane) if job.lane else None
            gpu_ids = [int(index) for index in entry.get("gpu_ids") or []] or _lane_job_gpus(lane, job)
            started = _epoch_to_iso(entry.get("started_at")) or utcnow()
            with dbm.transaction(self.conn):
                dbm.update_job(
                    self.conn, job.id, state="running", node=node.name, gpu_ids=gpu_ids,
                    remote_pid=entry.get("pid"), remote_pgid=entry.get("pid"),
                    run_dir=entry.get("run_dir"), started_at=started, heartbeat_at=utcnow(),
                    attempt=job.attempt + 1, last_error=None,
                    synced_node=None, script_sha256=None,
                )
                dbm.add_event(
                    self.conn, "job_started", job_id=job.id, node=node.name,
                    message=(f"pid {entry.get('pid')} on GPU {join_ids(gpu_ids) or '-'}"
                             + (f" (lane {job.lane})" if job.lane else " (node agent)")),
                    data={"pid": entry.get("pid"), "gpu_ids": gpu_ids, "lane": job.lane,
                          "vram_mb": job.vram_mb, "runner": True},
                )
            summary.setdefault("dispatched", []).append(
                {"id": job.id, "node": node.name, "gpu_ids": gpu_ids, "lane": job.lane,
                 "runner": True}
            )

        # A hold the agent found before this queue did - an upstream on its
        # node that ended badly - is recorded the way any hold is.
        for key, reason in (state.get("held") or {}).items():
            job = dbm.get_job(self.conn, _int_or_none(key) or 0)
            match = re.match(r"dependency (\d+) ended as ", str(reason or ""))
            if (job is None or job.state != "pending" or job.held_reason or match is None
                    or int(match.group(1)) not in job.depends_on):
                continue
            # The report can predate this pass: a dependency requeued since
            # no longer holds anything, and one that just ended badly is
            # held by this queue's own dependency pass next time.
            dep = dbm.get_job(self.conn, int(match.group(1)))
            if dep is None or not dep.is_terminal or dep.state == "completed":
                continue
            self._hold(job, str(reason), summary)

    def _stop_unwanted(
        self, node: Node, job: Job, entry: dict, summary: Dict[str, Any]
    ) -> None:
        """Kill a job the agent started after its record was already closed."""
        run_dir = entry.get("run_dir") or job.run_dir
        pid = entry.get("pid")
        if not run_dir or not pid:
            return
        try:
            killed = self.backend(node).executor.reap(
                run_dir=run_dir, pid=int(pid), pgid=int(pid),
                mark_cancelled=job.state == "cancelled",
            )
        except TransportError:
            dbm.add_orphan(
                self.conn,
                node=node.name,
                job_id=job.id,
                run_dir=run_dir,
                pid=int(pid),
                pgid=int(pid),
                reason=f"started by the lane runner after being {job.state}",
            )
            return
        if killed:
            dbm.add_event(
                self.conn,
                "job_reaped",
                job_id=job.id,
                node=node.name,
                message=f"the node agent had already started this {job.state} job",
            )
            summary.setdefault("reaped", []).append(
                {"job": job.id, "node": node.name, "pid": pid}
            )

    def stop_lane_runner(
        self, lane: str, *, hard: bool = False, restart: bool = False
    ) -> Dict[str, Any]:
        """Ask the agent on a lane's node to exit, or to restart at once.
        Running jobs are left alone either way.

        One agent drives every lane of a node, so a stop holds for all of
        them until the next sync that hands the node work starts it again.
        """
        target = self.resolve_lane(lane)
        node = dbm.get_node(self.conn, target.node)
        if node is None:
            raise ValueError(f"Node {target.node!r} is not configured")
        self.backend(node).node_stop(
            node_name=node.name,
            spool_root=self._spool_root(),
            queue_id=self.queue_id,
            hard=hard,
            restart=restart,
            timeout=float(self.settings["probe_timeout"]),
        )
        for other in dbm.get_lanes(self.conn, node.name):
            dbm.update_lane(self.conn, other.name, runner_state=None, runner_seen_at=None)
        return {"lane": target.name, "node": node.name, "stopped": not restart,
                "restarted": restart, "hard": hard}

    def set_lane_runner(self, lane: str, enabled: bool) -> Lane:
        """Choose whether the node's agent starts this lane's jobs.

        Turning it off leaves the lane working - the order is kept either way -
        but it then only advances when a client runs a scheduler pass. The
        jobs its node already holds are taken back first; one the agent has
        already started stays with it.
        """
        with self._operation_lease("lane-runner"):
            target = self.resolve_lane(lane)
            if enabled == target.runner:
                return target
            dbm.update_lane(self.conn, target.name, runner=enabled)
            synced = [job for job in dbm.lane_jobs(self.conn, target.name, states=["pending"])
                      if job.synced_node]
            if not enabled and synced:
                node = dbm.get_node(self.conn, synced[0].synced_node)
                try:
                    if node is None:
                        raise TransportError(f"node {synced[0].synced_node} is not configured")
                    self._sync_node_agent(node, None)
                except TransportError as error:
                    dbm.update_lane(self.conn, target.name, runner=True)
                    raise ValueError(
                        f"lane {target.name} has jobs on its node that cannot be taken "
                        f"back right now ({error}); try again when the node is reachable"
                    ) from None
            return dbm.get_lane(self.conn, target.name)

    # --- lane dispatch ----------------------------------------------------

    def _dispatch_lanes(
        self,
        lane_pending: List[Job],
        nodes: List[Node],
        budgets: Dict[str, List[GpuBudget]],
        inventory: List[Node],
        headroom: int,
        max_jobs: int,
        summary: Dict[str, Any],
    ) -> None:
        """Run each lane's queue strictly in order.

        Head-of-line blocking is the feature, not a limitation: a lane exists
        so that what runs next is knowable in advance, and quietly skipping
        past a stuck job would make the printed order a lie.
        """
        queues: Dict[str, List[Job]] = {}
        for job in lane_pending:
            queues.setdefault(job.lane, []).append(job)

        nodes_by_name = {node.name: node for node in nodes}
        running: Dict[str, int] = {}
        for job in dbm.live_jobs(self.conn):
            if job.lane:
                running[job.lane] = running.get(job.lane, 0) + 1

        for lane_name in sorted(queues):
            self._renew_tick_lease()
            lane = self._lane_for(lane_name)
            if lane is None or lane.paused:
                continue
            if lane.runner:
                # A resident runner owns this lane's starts. Launching from
                # here too would race it into running the same job twice.
                continue
            node = nodes_by_name.get(lane.node)
            if node is None:
                continue  # the node is down, drained or ignored; the lane waits

            for job in sorted(queues[lane_name], key=_lane_order):
                if running.get(lane_name, 0) >= lane.concurrency:
                    break
                if job.synced_node:
                    break  # an agent may still start it; taken back on its next sync
                blocked = self._gate(job, inventory, headroom, summary)
                if blocked in ("impossible", "gone"):
                    # It was just failed, so it has left the queue. Carrying on
                    # is right: a job nothing can host must not wedge the lane.
                    continue
                if blocked:
                    break
                if not self._lane_has_room(lane, node, budgets, job, max_jobs):
                    break

                gpu_ids = _lane_job_gpus(lane, job)
                launched, errors = self._attempt_launch(job, node, gpu_ids, summary)
                if not launched:
                    if dbm.get_job(self.conn, job.id).state == "running":
                        _charge_budgets(budgets[node.name], gpu_ids, job.vram_mb)
                    if errors:
                        self._report_launch_failure(job, errors, summary)
                    break

                running[lane_name] = running.get(lane_name, 0) + 1
                _charge_budgets(budgets[node.name], gpu_ids, job.vram_mb)
                summary["dispatched"].append(
                    {
                        "id": job.id,
                        "node": node.name,
                        "gpu_ids": gpu_ids,
                        "lane": lane_name,
                    }
                )

    def _lane_for(self, lane_name: str) -> Optional[Lane]:
        """The lane's row, recreated from its name if the row went missing.

        Jobs outlive lane rows - a lane can be deleted while work is still
        pinned to it - and stranding those jobs forever would be worse than
        restoring the row the name already fully describes.
        """
        lane = dbm.get_lane(self.conn, lane_name)
        if lane is not None:
            return lane
        try:
            node_name, gpu_ids = parse_lane_name(lane_name)
        except ValueError:
            return None
        dbm.ensure_lane(self.conn, lane_name, node=node_name, gpu_ids=gpu_ids)
        return dbm.get_lane(self.conn, lane_name)

    def _lane_has_room(
        self,
        lane: Lane,
        node: Node,
        budgets: Dict[str, List[GpuBudget]],
        job: Job,
        max_jobs: int,
    ) -> bool:
        """Whether the lane's own GPUs can take this job right now.

        A lane owns its cards but does not own the machine: work nobody
        submitted through the queue can fill them, and the lane then waits
        rather than starting a job that would run into an out-of-memory error.
        """
        if job.gpus <= 0:
            return True
        by_index = {budget.index: budget for budget in budgets.get(node.name, [])}
        return all(
            index in by_index and by_index[index].fits(job.vram_mb, max_jobs)
            for index in lane.gpu_ids
        )

    def _attempt_launch(
        self,
        job: Job,
        node: Node,
        gpu_ids: Sequence[int],
        summary: Dict[str, Any],
    ) -> Tuple[bool, List[Tuple[str, str]]]:
        """Start one job on one placement, reporting rather than raising."""
        try:
            self._launch(node, job, [int(index) for index in gpu_ids])
        except LaunchBusy as error:
            summary.setdefault("busy", []).append({"job": job.id, "error": str(error)})
            self._renew_tick_lease()
            return False, []
        except (LaunchRejected, TransportError) as error:
            summary["errors"].append({"job": job.id, "error": str(error)})
            self._renew_tick_lease()
            return False, [(node.name, str(error))]
        self._renew_tick_lease()
        return True, []

    def _impossible_reason(
        self, job: Job, inventory: List[Node], headroom_mb: int
    ) -> Optional[str]:
        """Why this job can never run, or None if it is merely waiting for room.

        A job nothing can host would otherwise sit `pending` forever with no
        explanation, and any client blocked in `job wait` would sit with it.
        The judgement is made only against GPUs the queue has actually seen, so
        a request that outgrows the machines which happen to be reachable right
        now keeps waiting instead of being declared doomed.
        """
        if job.gpus <= 0:
            return None  # CPU-only work needs no GPU to fit on
        candidates = inventory
        if job.node_constraint:
            candidates = [node for node in inventory if node.name == job.node_constraint]
        if not candidates:
            return None
        pool_scope = f"pool {job.pool}" if job.pool else None

        if job.gpu_constraint and not job.lane:
            # Pinned to named cards, so judged against those alone, as a lane
            # job is. An allowlist that excludes one holds the job instead
            # (see `_request_hold_reason`), since that edit may be undone.
            node = candidates[0]
            present = {gpu.index: gpu for gpu in node.gpus}
            missing = [index for index in job.gpu_constraint if index not in present]
            if missing:
                return (
                    f"asks for GPU {join_ids(missing)} on {node.name}, which has "
                    f"no such GPU (has {join_ids(sorted(present))})"
                )
            for index in job.gpu_constraint:
                usable = max(0, present[index].mem_total_mb - headroom_mb)
                if job.vram_mb > usable:
                    return (
                        f"reserves {format_mb(job.vram_mb)}; GPU {index} on "
                        f"{node.name} holds {format_mb(usable)} at most"
                    )
            return None

        if job.lane:
            # A lane job is pinned to named cards, so it is judged against
            # those alone. Measuring it against the node's other GPUs would
            # let a job that cannot fit its own lane wait there forever.
            lane = dbm.get_lane(self.conn, job.lane)
            if lane is None:
                return None
            lane_gpus = set(lane.gpu_ids)
            gpu_inventory = [
                (node, [gpu for gpu in node.gpus if gpu.index in lane_gpus])
                for node in candidates
                if node.name == lane.node
            ]
            if not any(gpus for _node, gpus in gpu_inventory):
                return None  # the lane's cards are not in view yet
        else:
            gpu_inventory = [
                (node, self._placeable_gpus(node, job.pool)) for node in candidates
            ]
            if job.pool:
                # Judged against the pool's cards in view, as a lane is
                # against its own; none in view yet means wait, not fail.
                gpu_inventory = [(node, gpus) for node, gpus in gpu_inventory if gpus]
                if not gpu_inventory:
                    return None
        widest = max((len(gpus) for _node, gpus in gpu_inventory), default=0)
        if job.gpus > widest:
            where = (
                f"the largest node in {pool_scope}" if pool_scope
                else job.node_constraint or "the largest known node"
            )
            requested_unit = "GPU" if job.gpus == 1 else "GPUs"
            available_unit = "GPU" if widest == 1 else "GPUs"
            return (
                f"needs {job.gpus} {requested_unit}; {where} has {widest} "
                f"schedulable {available_unit}"
            )

        biggest = max(
            gpu.mem_total_mb for _node, gpus in gpu_inventory for gpu in gpus
        )
        usable = max(0, biggest - headroom_mb)
        if job.vram_mb > usable:
            if pool_scope:
                where = f"the largest schedulable GPU in {pool_scope}"
            elif job.node_constraint:
                where = f"the largest schedulable GPU on {job.node_constraint}"
            else:
                where = "the largest schedulable GPU the queue knows of"
            return (
                f"reserves {format_mb(job.vram_mb)}; {where} holds "
                f"{format_mb(usable)} at most"
            )

        fitting_width = max(
            (
                sum(
                    1
                    for gpu in gpus
                    if max(0, gpu.mem_total_mb - headroom_mb) >= job.vram_mb
                )
                for _node, gpus in gpu_inventory
            ),
            default=0,
        )
        if job.gpus > fitting_width:
            where = pool_scope or job.node_constraint or "any known node"
            return (
                f"needs {job.gpus} GPUs each reserving {format_mb(job.vram_mb)}; "
                f"{where} has at most {fitting_width} matching GPUs"
            )
        return None

    def _dependencies_ready(self, job: Job) -> Tuple[bool, Optional[str]]:
        """Return (ready, hold_reason).

        A dependency that ended badly *holds* the job rather than failing it.
        Cancelling one job used to fail everything queued behind it, which
        destroyed the queue position, the notes and the submission of every
        job in the chain over a decision that only concerned the first one.
        Holding keeps all of that and asks a person what they meant.
        """
        ready = True
        for dep_id in job.depends_on:
            dep = dbm.get_job(self.conn, dep_id)
            if dep is None:
                return False, f"dependency {dep_id} no longer exists"
            if dep.state == "completed":
                continue
            if dep.is_terminal:
                return False, f"dependency {dep_id} ended as {dep.state}"
            ready = False
        for dep_id in job.depends_any:
            dep = dbm.get_job(self.conn, dep_id)
            if dep is None:
                return False, f"dependency {dep_id} no longer exists"
            # This form waits for an outcome, not for a good one.
            if dep.is_terminal:
                continue
            ready = False
        return ready, None

    def _hold(self, job: Job, reason: str, summary: Dict[str, Any]) -> None:
        """Park a pending job and say so once, not once per tick."""
        if job.held_reason == reason:
            return
        with dbm.transaction(self.conn):
            current = dbm.get_job(self.conn, job.id)
            if current is None or current.state != "pending" or current.attempt != job.attempt:
                return
            dbm.update_job(self.conn, job.id, held_reason=reason)
            dbm.add_event(
                self.conn, "job_held", job_id=job.id, message=reason
            )
            self._raise_alert(
                "job_held",
                f"{job.name or 'job'} is waiting for a decision: {reason}",
                severity="warning",
                job_id=job.id,
                detail=(
                    f"Job {job.id} stays queued and keeps its place.\n"
                    f"  nvidb job release {job.id}          run it without that dependency\n"
                    f"  nvidb job edit {job.id} --add-after NEW --drop-after OLD\n"
                    f"  nvidb job cancel {job.id}           drop it instead"
                ),
                summary=summary,
            )
        summary.setdefault("held", []).append({"id": job.id, "reason": reason})

    def _unhold(self, job: Job) -> None:
        """Clear a hold whose cause went away (a dependency was re-run and passed)."""
        if not job.held_reason:
            return
        with dbm.transaction(self.conn):
            current = dbm.get_job(self.conn, job.id)
            if current is None or current.state != "pending" or current.attempt != job.attempt:
                return
            dbm.update_job(self.conn, job.id, held_reason=None)
            dbm.resolve_job_alerts(self.conn, job.id, "job_held")
            dbm.add_event(
                self.conn,
                "job_unheld",
                job_id=job.id,
                message="dependencies are satisfiable again",
            )

    def _refresh_holds(self, summary: Dict[str, Any], jobs=None) -> None:
        """Re-evaluate holds even when the job is outside its lane's window."""
        for job in dbm.held_jobs(self.conn) if jobs is None else jobs:
            with dbm.transaction(self.conn):
                job = dbm.get_job(self.conn, job.id)
                if job is None or job.state != "pending" or not job.held_reason:
                    continue
                if self._request_hold_reason(job):
                    continue
                _ready, reason = self._dependencies_ready(job)
                if reason is None:
                    self._unhold(job)
                elif reason != job.held_reason:
                    self._hold(job, reason, summary)

    def _find_placement(
        self,
        job: Job,
        nodes: List[Node],
        budgets: Dict[str, List[GpuBudget]],
        max_jobs: int,
        cpu_slots: Optional[Dict[str, int]],
        excluded_nodes: Set[str],
    ) -> Optional[Tuple[str, List[int]]]:
        """Pick a node and GPU set for one job, or None when nothing fits."""
        candidates = [node for node in nodes if node.name not in excluded_nodes]
        if job.node_constraint:
            candidates = [
                node for node in candidates if node.name == job.node_constraint
            ]
        members = self._pool_members(job.pool)
        if members is not None:
            candidates = [node for node in candidates if node.name in members]
        if not candidates:
            return None

        if job.gpus <= 0:
            # CPU-only work: any live node with a free slot, least loaded first.
            if cpu_slots is not None:
                candidates = [
                    node for node in candidates if cpu_slots.get(node.name, 0) > 0
                ]
                if not candidates:
                    return None
            best = min(
                candidates,
                key=lambda node: sum(b.jobs for b in budgets.get(node.name, [])),
            )
            return best.name, []

        spread = str(self.settings.get("placement", "spread")).lower() != "pack"
        best_choice: Optional[Tuple[Any, str, List[int]]] = None

        for node in candidates:
            allowed = members.get(node.name) if members is not None else None
            usable = [
                budget
                for budget in budgets.get(node.name, [])
                if (allowed is None or budget.index in allowed)
                and budget.fits(job.vram_mb, max_jobs)
            ]
            if job.gpu_constraint:
                # Exactly the named cards, in the order asked for: that order
                # becomes CUDA_VISIBLE_DEVICES. Never a substitute card.
                by_index = {budget.index: budget for budget in usable}
                if any(index not in by_index for index in job.gpu_constraint):
                    continue
                chosen = [by_index[index] for index in job.gpu_constraint]
            else:
                if len(usable) < job.gpus:
                    continue
                # Spread hands out the emptiest cards; pack hands out the fullest
                # card that still fits, keeping large GPUs free for large jobs.
                usable.sort(
                    key=lambda b: (-b.free_mb if spread else b.free_mb, b.util_percent, b.index)
                )
                chosen = usable[: job.gpus]
            slack = sum(budget.free_mb for budget in chosen)
            rank = (-slack if spread else slack, min(b.util_percent for b in chosen))
            if best_choice is None or rank < best_choice[0]:
                best_choice = (rank, node.name, [budget.index for budget in chosen])

        if best_choice is None:
            return None
        return best_choice[1], best_choice[2]

    def _launch(self, node: Node, job: Job, gpu_ids: List[int]) -> None:
        backend = self.backend(node)
        attempt = job.attempt + 1
        try:
            run_dir = backend.executor.run_dir(job.id, attempt)
        except TransportError as error:
            raise LaunchRejected(str(error)) from error
        # The placement is durable before sending anything that can start a
        # process. A crash or lost reply leaves a running reservation with no
        # pid, which is reconciled on this exact node and attempt directory.
        dbm.update_job(self.conn, job.id, state="running", node=node.name,
                       gpu_ids=gpu_ids, run_dir=run_dir, attempt=attempt,
                       allocation_mode=self._gpu_mode(), remote_pid=None,
                       remote_pgid=None, started_at=None, heartbeat_at=None,
                       last_error="launch awaiting acknowledgement")
        reserved = dbm.get_job(self.conn, job.id)
        try:
            self._start_reserved_job(node, backend, reserved)
        except LaunchRejected:
            # Only a positive pre-start rejection releases the reservation.
            dbm.update_job(self.conn, job.id, **_FRESH_ATTEMPT, attempt=job.attempt)
            raise

    def _resume_launch(self, node: Node, backend: NodeBackend, job: Job,
                       summary: Dict[str, Any]) -> None:
        """Recover an unconfirmed start without choosing a new placement."""
        try:
            self._start_reserved_job(node, backend, job)
        except TransportError as error:
            # Even a rejection here cannot revoke an earlier uncertain send.
            # Retain the intent until the node reports its attempt's outcome.
            self._report_launch_failure(job, [(node.name, str(error))], summary)

    def _start_reserved_job(self, node: Node, backend: NodeBackend, job: Job) -> None:
        reservation = self._reservation(
            job, gpu_ids=job.gpu_ids, attempt=job.attempt,
            mode=job.allocation_mode, kind="pool",
        )
        launched = backend.executor.launch(
            job_id=job.id,
            job_name=job.name,
            command=job.command,
            workdir=job.workdir,
            env=job.env,
            gpu_ids=job.gpu_ids,
            node_name=node.name,
            attempt=job.attempt,
            timeout=float(self.settings["launch_timeout"]),
            run_dir=job.run_dir,
            manifest=self._manifest(
                job, node=node.name, gpu_ids=job.gpu_ids,
                attempt=job.attempt, allocation_mode=job.allocation_mode,
            ),
            reservation=reservation,
            seen=self._ledger_seen.get(node.name, ()),
        )
        if reservation:
            # Planned for in this pass, so the next launch here is not
            # refused because of it.
            self._ledger_seen.setdefault(node.name, []).append(
                ledger_mod.entry_name(self.queue_id, job.id, job.attempt))
        if launched.pid is None:
            dbm.update_job(self.conn, job.id,
                           last_error="launch claimed on node; waiting for its pid or exit status")
            return
        now = utcnow()
        with dbm.transaction(self.conn):
            dbm.update_job(
                self.conn,
                job.id,
                state="running",
                allocation_mode=job.allocation_mode,
                node=node.name,
                gpu_ids=job.gpu_ids,
                remote_pid=launched.pid,
                remote_pgid=launched.pgid,
                run_dir=launched.run_dir,
                started_at=now,
                heartbeat_at=now,
                attempt=job.attempt,
                last_error=None,
            )
            dbm.add_event(
                self.conn,
                "job_started",
                job_id=job.id,
                node=node.name,
                message=f"pid {launched.pid} on GPU {join_ids(job.gpu_ids) or '-'}",
                data={
                    "pid": launched.pid,
                    "gpu_ids": job.gpu_ids,
                    "vram_mb": job.vram_mb,
                    "vram": format_mb(job.vram_mb),
                },
            )

    # --- reads ------------------------------------------------------------

    def _node_view(self, node: Node, headroom: int) -> Dict[str, Any]:
        """One node as reported to the UIs, masked by its GPU allowlist.

        A host may hand the queue only some of its cards; the rest are
        somebody else's business and would only be noise on screen. The
        inventory kept in the database stays complete either way - the
        mask is a view, not a deletion - and a card excluded after a job
        of ours landed on it stays visible until that job is gone.
        """
        view = node.to_dict(headroom)
        mask = self._gpu_allowlists.get(node.name)
        if mask is None:
            return view
        view["gpus"] = [
            gpu
            for gpu in view.get("gpus") or []
            if gpu.get("index") in mask or gpu.get("queue_jobs")
        ]
        return view

    def node_views(self, *, include_ignored: bool = False) -> List[Dict[str, Any]]:
        """The nodes the UIs show, each masked by its GPU allowlist."""
        headroom = int(self.settings["headroom_mb"])
        nodes = dbm.get_nodes(self.conn, include_ignored=include_ignored)
        if not include_ignored:
            # The database deliberately retains removed nodes while their
            # detached jobs or deferred cleanup are still being observed.  It
            # is history and lifecycle state, not part of the current server
            # list: ordinary queue views should match the active configured
            # list instead of showing stale rows forever.  When queue.yml does
            # not override servers, this is the monitor TUI's list exactly.
            # Administrative callers can still request the complete inventory.
            nodes = [
                node for node in nodes if node.name in self._configured_nodes
            ]
        return [self._node_view(node, headroom) for node in nodes]

    def snapshot(self, *, include_ignored: bool = False) -> Dict[str, Any]:
        """A single JSON-friendly view of the whole queue, for other tools."""
        headroom = int(self.settings["headroom_mb"])
        nodes = self.node_views(include_ignored=include_ignored)
        jobs = dbm.list_jobs(self.conn, states=["pending", "running"])
        recent = dbm.list_jobs(self.conn, limit=20, newest_first=True)
        recent_terminal = [job for job in recent if job.is_terminal][:10]
        # The recent list is bounded, but an active job can depend on a much
        # older result. Include just enough metadata to explain every edge.
        known_ids = {job.id for job in jobs + recent_terminal}
        dependency_ids = sorted({dep for job in jobs for dep in job.depends_on + job.depends_any} - known_ids)
        dependencies = []
        for start in range(0, len(dependency_ids), 500):
            batch = dependency_ids[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            dependencies.extend(dict(row) for row in self.conn.execute(
                f"SELECT id, name, state FROM jobs WHERE id IN ({placeholders})", batch,
            ))
        holder = dbm.lock_holder(self.conn, TICK_LOCK)
        return {
            "generated_at": utcnow(),
            "db_path": dbm.connection_path(self.conn),
            "last_tick_at": dbm.get_meta(self.conn, "last_tick_at"),
            "last_backup_at": dbm.get_meta(self.conn, "last_backup_at"),
            "tick_lock": dict(holder) if holder else None,
            # Whether this machine has something keeping the queue moving while
            # no client is looking. Reported rather than acted on: a queue with
            # a stopped keeper is not broken, only idle.
            "keeper": keeper_mod.status(),
            "settings": {
                "headroom_mb": headroom,
                "gpu_mode": self._gpu_mode(),
                "effective_max_jobs_per_gpu": self._max_gpu_jobs(),
                "max_jobs_per_gpu": int(self.settings["max_jobs_per_gpu"]),
                "placement": self.settings.get("placement"),
            },
            "counts": dbm.job_counts(self.conn),
            # Pending jobs that will not move until someone decides what they
            # should have waited for. They are counted as pending above, so
            # they need saying separately or they read as ordinary queueing.
            "held": [job.to_dict() for job in dbm.held_jobs(self.conn)],
            "nodes": nodes,
            "lanes": self.lanes(),
            "pools": self.pools(),
            "jobs": [job.to_dict() for job in jobs],
            "recent": [job.to_dict() for job in recent_terminal],
            "dependencies": dependencies,
            "alerts": dbm.list_alerts(self.conn, open_only=True, limit=20),
            "open_alerts": dbm.open_alert_count(self.conn),
            # Processes still to be killed on nodes that were unreachable when
            # their job was cancelled or timed out.
            "pending_reaps": dbm.orphan_count(self.conn),
        }

    def deliver_alerts(self, notifier) -> int:
        """Push any undelivered alerts through a notifier. Used by the daemon.

        Alerts are stamped as delivered whether or not a channel accepted them,
        so a misconfigured hook cannot make the daemon replay the same failure
        on every pass.
        """
        pending = dbm.undelivered_alerts(self.conn)
        if not pending:
            return 0
        delivered = notifier.deliver(pending)
        dbm.mark_alerts_delivered(self.conn, delivered)
        return len(delivered)

    def job_logs(self, job_id: int, *, stream: str = "stdout", lines: int = 200) -> str:
        job = dbm.get_job(self.conn, job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        if not job.run_dir or not job.node:
            return ""
        node = dbm.get_node(self.conn, job.node)
        if node is None:
            return ""
        backend = self.backend(node)
        return backend.executor.read_log(job.run_dir, stream=stream, lines=lines)


def _with_reason(message: str, detail: Optional[str]) -> str:
    """`message` plus the last line of a failure's detail, which is the part
    a job row has room for; the whole tail goes to the alert."""
    lines = (detail or "").strip().splitlines()
    return f"{message}: {lines[-1][:200]}" if lines else message


def _lane_job_gpus(lane: Optional[Lane], job: Job) -> List[int]:
    """The cards a job handed to a node runs on, when they are known before
    it starts: all of its lane's for a lane GPU job, the ones it is pinned to
    outside a lane, and none for a CPU job or one whose node chooses them."""
    if job.gpus <= 0:
        return []
    if lane is not None:
        return list(lane.gpu_ids)
    return [] if job.lane else list(job.gpu_constraint or [])


def _shared_charge(
    gpu: GpuState,
    active: List[Job],
    promised: List[Job],
    concurrency: Dict[str, int],
    staging_lane: Optional[str],
) -> Tuple[int, int]:
    """(MiB, job slots) this queue holds on one shared card.

    A job outside any lane holds what it reserved, or what it uses if that
    is more. A lane runs at most `concurrency` of its jobs at once, whatever
    is queued in it, so it never holds more than that many slots and the
    largest that many footprints among its running jobs and the next ones in
    line. Summing every staged job instead would make a serial lane of 50 GB
    evaluations on a 72 GB card look as if it needed 100 GB, and nothing
    behind the running one could ever be staged.

    Seen from the lane being staged (`staging_lane`), the job being staged
    only ever runs beside `concurrency - 1` others of its own lane.
    """
    measured: Dict[int, int] = {}
    for process in gpu.processes or []:
        if process.job_id is not None:
            measured[process.job_id] = measured.get(process.job_id, 0) + int(process.mem_mb or 0)

    def footprint(job: Job) -> int:
        return max(int(job.vram_mb or 0), measured.get(job.id, 0))

    loose = [job for job in active if not job.lane]
    # Promised outside any lane: each starts on its own, whenever it fits.
    loose_promised = [job for job in promised if not job.lane]
    lanes: Dict[str, Tuple[List[int], List[int]]] = {}
    for job in active:
        if job.lane:
            lanes.setdefault(job.lane, ([], []))[0].append(footprint(job))
    for job in sorted((job for job in promised if job.lane), key=_lane_order):
        lanes.setdefault(job.lane, ([], []))[1].append(int(job.vram_mb or 0))

    reserved = (sum(footprint(job) for job in loose)
                + sum(int(job.vram_mb or 0) for job in loose_promised))
    slots = len(loose) + len(loose_promised)
    own_mb = own_jobs = 0
    for name, (running, queued) in lanes.items():
        limit = max(1, int(concurrency.get(name, 1)))
        if staging_lane is not None and name == staging_lane:
            limit -= 1
            own_mb, own_jobs = sum(running), len(running)
        candidates = sorted(running + queued[:limit], reverse=True)
        mb = sum(candidates[:limit])
        jobs = min(len(running) + len(queued), limit)
        if name != staging_lane:
            # What already runs is in use, even beyond a lowered limit.
            mb, jobs = max(mb, sum(running)), max(jobs, len(running))
        reserved += mb
        slots += jobs
    # The probe's own count of what runs here, which may include starts the
    # database has not placed on this card yet.
    reserved = max(reserved, gpu.reserved_mb - own_mb)
    slots = max(slots, gpu.queue_jobs - own_jobs)
    return reserved, slots


def _spec_key(spec: dict) -> str:
    """How a node agent names one attempt: `<job id>-<attempt>`."""
    return f"{int(spec['job_id'])}-{int(spec['attempt'])}"


def _may_retry(job: Job, attempt: int) -> bool:
    """Whether the queue would run `attempt` again if it vanished."""
    return job.max_retries > 0 and attempt <= job.max_retries


def _int_or_none(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _charge_budgets(budgets: List[GpuBudget], gpu_ids, vram_mb: int) -> None:
    """Count a job just launched against the planning budgets of its GPUs."""
    for budget in budgets:
        if budget.index in gpu_ids:
            budget.free_mb = max(0, budget.free_mb - vram_mb)
            budget.jobs += 1


def _explicit_position(at) -> bool:
    """Whether `--at` asks for a slot other than the default back of the lane."""
    return str(at) not in ("tail", "", "None")


def _lane_order(job: Job):
    """A lane's running order. A job with no place yet goes to the back."""
    return (job.lane_seq is None, job.lane_seq or 0, job.id)


def _leftover_group_pids(job: Job, probe: NodeProbe) -> List[int]:
    """Live pids still in the process group of a job whose wrapper is gone.

    A wrapper can die on its own - a full disk taking down the shell that
    publishes the exit code, an OOM kill that picks the parent - and leave the
    work it started reparented to init but still in the process group it
    created. The group is therefore the evidence that a job outlived the
    process this queue was watching.

    A group id can be recycled the way a pid can, so a stale match is possible.
    This only ever reports, never signals, which is what makes that acceptable:
    the cost is a wrong sentence in an alert rather than someone else's job.
    """
    pgid = job.remote_pgid
    if not pgid:
        return []
    return sorted(
        pid
        for pid, group in probe.process_groups.items()
        if group == pgid and pid != job.remote_pid
    )


def _bytes_to_mb(value) -> int:
    try:
        return int(int(value) / (1024 * 1024))
    except (TypeError, ValueError):
        return 0


def _epoch_to_iso(value) -> Optional[str]:
    """Convert a node-reported finish time into the queue's storage format.

    A node clock that is wildly out of step would produce nonsense elapsed
    times, so obviously bad values are discarded in favour of the local clock.
    """
    try:
        epoch = int(value)
    except (TypeError, ValueError):
        return None
    if epoch <= 0:
        return None
    moment = datetime.fromtimestamp(epoch, tz=timezone.utc)
    drift = abs((datetime.now(timezone.utc) - moment).total_seconds())
    if drift > 86400:
        return None
    return moment.isoformat(timespec="seconds")
