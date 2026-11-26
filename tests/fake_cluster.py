"""An in-memory stand-in for a GPU cluster, used by the queue tests.

`FakeNode` models what the scheduler can actually observe on a machine: NVML
memory figures, GPU processes with pids, and the pid/pgid table. Tests drive it
directly - start a foreign process, let a job exit, take the node offline - and
assert on what the scheduler decides.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from nvidb.sched.executor import JobProbe, LaunchBusy, LaunchRejected, LaunchResult, NodeProbe
from nvidb.sched.scheduler import Scheduler
from nvidb.sched.transport import CommandResult, TransportError

MB = 1024 * 1024

# The scheduler settings most queue tests run with; a test adds its own keys.
SCHEDULER_SETTINGS = {
    "headroom_mb": 512,
    "max_jobs_per_gpu": 4,
    "probe_timeout": 5,
    "launch_timeout": 5,
    "tick_min_interval": 0,
    "lock_ttl": 60,
    "job_root": ".nvidb/jobs",
    "default_vram": "0",
    "placement": "spread",
    "include_local": False,
}


class FakeGpu:
    def __init__(self, index: int, name: str, total_mb: int):
        self.index = index
        self.name = name
        self.total_mb = total_mb
        # pid -> MiB, covering both foreign work and this queue's jobs
        self.processes: Dict[int, int] = {}
        # pid -> (process name, username), as NVML would report them
        self.identities: Dict[int, tuple] = {}
        self.util = 0
        self.mem_util = 0

    def used_mb(self) -> int:
        return sum(self.processes.values())


class FakeNode:
    """One machine: GPUs, running job processes, and reachability."""

    def __init__(self, name: str, gpus: List[FakeGpu]):
        self.name = name
        self.gpus = gpus
        self.online = True
        self.nvml_ok = True
        # WSL passes the GPU through the Windows driver: NVML reports memory in
        # use but cannot attribute it. That shows up two ways on real machines -
        # no process list at all, or a list whose memory figures are all zero.
        self.hide_processes = False
        self.hide_process_memory = False
        self.launch_error: Optional[str] = None
        self.jobs: Dict[int, dict] = {}
        self.results: Dict[str, object] = {}
        self.logs: Dict[str, str] = {}
        self.killed: List[int] = []
        # Jobs whose leftover process was cleaned up after the fact.
        self.reaped: List[int] = []
        # Run directories a cancel sealed before their attempt started.
        self.sealed: set = set()
        # Jobs a reap was asked to leave a `cancelled` marker for.
        self.cancel_marked: List[int] = []
        # Run directories that already hold another queue's job, as what a
        # probe of them reports. Launches and the runner refuse them.
        self.foreign_dirs: Dict[str, dict] = {}
        # Other queues' reservations in the node's ledger, as a probe reads
        # them; `ledger_late` ones appear only after the probe, just before a
        # launch, which is the race a launch's claim exists to catch.
        self.ledger: List[dict] = []
        self.ledger_late: List[dict] = []
        # What this queue's launches recorded in the ledger.
        self.reservations: List[dict] = []
        # Free space where jobs are written; None when the node cannot say.
        self.disk_free_mb: Optional[int] = 100_000
        self._next_pid = 1000

    # --- test-facing helpers ---------------------------------------------

    def add_foreign_process(
        self,
        gpu_index: int,
        mb: int,
        pid: Optional[int] = None,
        name: str = "python",
        username: str = "someone",
    ) -> int:
        """Simulate work this queue did not start (a hand-launched training run)."""
        pid = pid if pid is not None else self._allocate_pid()
        self.gpus[gpu_index].processes[pid] = mb
        self.gpus[gpu_index].identities[pid] = (name, username)
        return pid

    def clear_gpu(self, gpu_index: int) -> None:
        self.gpus[gpu_index].processes.clear()

    def job_allocates(self, job_id: int, gpu_index: int, mb: int) -> None:
        """Let a running job actually take VRAM on a card."""
        record = self.jobs[job_id]
        self.gpus[gpu_index].processes[record["gpu_pid"]] = mb
        self.gpus[gpu_index].identities[record["gpu_pid"]] = ("python", "tester")

    def report_progress(self, job_id: int, text: str) -> None:
        """Simulate the job writing its own status line to $NVIDB_STATUS_FILE."""
        self.jobs[job_id]["progress"] = text

    def finish_job(self, job_id: int, exit_code: int = 0, result=None) -> None:
        record = self.jobs[job_id]
        record["exit_code"] = exit_code
        record["alive"] = False
        self._release_job_memory(record)
        if result is not None:
            self.results[record["run_dir"]] = result

    def vanish_job(self, job_id: int, *, leaves_group_behind: bool = False) -> None:
        """The process disappears with no exit code (reboot, OOM killer, ...).

        `leaves_group_behind` models the wrapper dying on its own: the shell
        the queue was watching is gone, but what it started is still running in
        the process group it created, reparented to init.
        """
        record = self.jobs[job_id]
        record["alive"] = False
        record["group_alive"] = leaves_group_behind
        if not leaves_group_behind:
            self._release_job_memory(record)

    def _release_job_memory(self, record: dict) -> None:
        for gpu in self.gpus:
            gpu.processes.pop(record["gpu_pid"], None)

    def _allocate_pid(self) -> int:
        self._next_pid += 1
        return self._next_pid

    # --- backend-facing -----------------------------------------------------

    def nvml_payload(self) -> dict:
        if not self.nvml_ok:
            return {"ok": False, "error": "NVML init failed"}
        return {
            "ok": True,
            "backend": "fake",
            "gpus": [
                {
                    "gpu_index": gpu.index,
                    "name": gpu.name,
                    "memory_total_bytes": gpu.total_mb * MB,
                    "memory_used_bytes": gpu.used_mb() * MB,
                    "gpu_util_percent": gpu.util,
                    "memory_util_percent": gpu.mem_util,
                    "temperature_c": 45,
                    "processes": []
                    if self.hide_processes
                    else [
                        {
                            "pid": pid,
                            "used_gpu_memory_bytes": None
                            if self.hide_process_memory
                            else mb * MB,
                            "process_name": gpu.identities.get(pid, ("python", "someone"))[0],
                            "username": gpu.identities.get(pid, ("python", "someone"))[1],
                            "type": "C",
                        }
                        for pid, mb in sorted(gpu.processes.items())
                    ],
                }
                for gpu in self.gpus
            ],
        }

    def start_lane_job(self, spec: dict) -> dict:
        """Start a job the way the node's lane runner would: as its own child.

        Records it exactly as a scheduler-launched job, so everything else the
        fake cluster can do to a job - finish it, let it take VRAM, make it
        vanish - works the same whichever started it.
        """
        pid = self._allocate_pid()
        self.jobs[spec["job_id"]] = {
            "pid": pid,
            "pgid": pid,
            "gpu_pid": self._allocate_pid(),
            "exit_code": None,
            "alive": True,
            "run_dir": spec["run_dir"],
            "gpu_ids": list(spec.get("gpu_ids") or []),
            "command": spec.get("command", ""),
            "progress": None,
        }
        self.logs[spec["run_dir"]] = ""
        return {
            "job_id": spec["job_id"],
            "pid": pid,
            "run_dir": spec["run_dir"],
            "started_at": None,
        }

    def process_groups(self) -> Dict[int, int]:
        table: Dict[int, int] = {}
        for record in self.jobs.values():
            if record["alive"]:
                table[record["pid"]] = record["pgid"]
            elif not record.get("group_alive"):
                continue
            # The GPU process is a child of run.sh, sharing its process group,
            # which is why it is still listed once the wrapper itself is gone.
            table[record["gpu_pid"]] = record["pgid"]
        return table


class FakeTransport:
    def __init__(self, node: FakeNode):
        self.node = node
        self.name = node.name
        self.commands: List[str] = []

    def run(self, command: str, timeout=None) -> CommandResult:
        if not self.node.online:
            raise TransportError(f"{self.name}: unreachable")
        self.commands.append(command)
        return CommandResult(0, "", "")

    def close(self) -> None:
        pass


class FakeExecutor:
    def __init__(self, node: FakeNode):
        self.node = node

    def run_dir(self, job_id, attempt: int = 1) -> str:
        if not self.node.online:
            raise TransportError(f"{self.node.name}: unreachable")
        suffix = str(job_id) if int(attempt) <= 1 else f"{job_id}-attempt-{attempt}"
        return f"/fake/{self.node.name}/jobs/{suffix}"

    def launch(
        self,
        *,
        job_id,
        job_name,
        command,
        workdir=None,
        env=None,
        gpu_ids=None,
        node_name=None,
        attempt=1,
        timeout=None,
        run_dir=None,
        manifest=None,
        reservation=None,
        seen=(),
    ) -> LaunchResult:
        if not self.node.online:
            raise TransportError(f"{self.node.name}: unreachable")
        if self.node.launch_error:
            raise LaunchRejected(self.node.launch_error)
        run_dir = run_dir or self.run_dir(job_id, attempt)
        if run_dir in self.node.foreign_dirs:
            raise LaunchRejected(f"{self.node.name}: {run_dir} holds another queue's job")
        existing = self.node.jobs.get(job_id)
        if existing and existing["run_dir"] == run_dir:
            return LaunchResult(pid=existing["pid"], pgid=existing["pgid"],
                                run_dir=run_dir, adopted=True)
        if reservation:
            # As the node's claim does: any reservation on these cards that
            # the placement was not planned around, whichever queue made it.
            cards = set(reservation["gpu_ids"])
            for entry in self.node.ledger + self.node.ledger_late:
                same_attempt = all(entry.get(key) == reservation.get(key)
                                   for key in ("queue_id", "job_id", "attempt"))
                if (not same_attempt and cards & set(entry["gpu_ids"])
                        and entry["name"] not in seen):
                    raise LaunchBusy(f"{self.node.name}: GPU taken by another queue's job")
            self.node.reservations.append(dict(reservation, run_dir=run_dir))
        pid = self.node._allocate_pid()
        self.node.jobs[job_id] = {
            "pid": pid,
            "pgid": pid,
            "gpu_pid": self.node._allocate_pid(),
            "exit_code": None,
            "alive": True,
            "run_dir": run_dir,
            "gpu_ids": list(gpu_ids or []),
            "command": command,
            "progress": None,
            "manifest": manifest,
        }
        self.node.logs[run_dir] = f"$ {command}\n"
        return LaunchResult(pid=pid, pgid=pid, run_dir=run_dir)

    def probe(self, specs, timeout=None, ledger=False) -> NodeProbe:
        if not self.node.online:
            raise TransportError(f"{self.node.name}: unreachable")
        probe = NodeProbe(ledger=[dict(entry) for entry in self.node.ledger] if ledger else [])
        for job_id, _run_dir in specs:
            foreign = self.node.foreign_dirs.get(_run_dir)
            if foreign is not None:
                probe.jobs[job_id] = JobProbe(job_id=job_id, **foreign)
                continue
            record = self.node.jobs.get(job_id)
            if record is None or record["run_dir"] != _run_dir:
                continue
            probe.jobs[job_id] = JobProbe(
                job_id=job_id,
                pid=record["pid"],
                pgid=record["pgid"],
                exit_code=record["exit_code"],
                alive=record["alive"],
                progress=record.get("progress"),
                timed_out=record.get("timed_out", False),
                finished_epoch=record.get("finished_epoch"),
                owner=record.get("owner"),
            )
        probe.process_groups = self.node.process_groups()
        probe.disk_free_mb = self.node.disk_free_mb
        return probe

    def reap(self, *, run_dir, pid, pgid=None, grace=5, mark_cancelled=False):
        if not self.node.online:
            raise TransportError(f"{self.node.name}: unreachable")
        if not pid:
            self.node.sealed.add(run_dir)  # under the launch lock: it never starts now
        for job_id, record in self.node.jobs.items():
            if (pid and record["pid"] != pid) or record["run_dir"] != run_dir:
                continue
            if mark_cancelled:
                self.node.cancel_marked.append(job_id)
            if not record["alive"]:
                return False
            record["alive"] = False
            self.node._release_job_memory(record)
            self.node.reaped.append(job_id)
            return True
        return False

    def terminate(self, *, run_dir, pid, pgid=None, grace=5):
        if not self.node.online:
            raise TransportError(f"{self.node.name}: unreachable")
        for job_id, record in self.node.jobs.items():
            if (pid and record["pid"] != pid) or record["run_dir"] != run_dir:
                continue
            if not record["alive"]:
                return False
            record["alive"] = False
            self.node._release_job_memory(record)
            self.node.killed.append(job_id)
            return True
        return False

    def request_timeout(self, *, run_dir, pid, pgid=None):
        if not self.node.online:
            raise TransportError(f"{self.node.name}: unreachable")
        for record in self.node.jobs.values():
            if record["run_dir"] == run_dir and record["pid"] == pid and record["alive"]:
                record["timed_out"] = True
                return self.terminate(run_dir=run_dir, pid=pid, pgid=pgid)
        return False

    def read_result(self, run_dir):
        return self.node.results.get(run_dir)

    def read_log(self, run_dir, stream="stdout", lines=200):
        return self.node.logs.get(run_dir, "")


class FakeNodeAgent:
    """The node agent, as a node sees it.

    Models the behaviour the scheduler depends on rather than the shell that
    delivers it: specs are synced and withdrawn under the spool lock, a
    claimed one is never withdrawn or synced again, lane heads start in order
    once their dependencies are met and their cards have room, and the agent
    reports what it did. The shipped program is covered for real by
    test_sched_node_agent.
    """

    def __init__(self, node: FakeNode):
        self.node = node
        self.specs: List[dict] = []
        self.deps: Dict[str, dict] = {}
        self.config: dict = {}
        self.current: List[dict] = []
        self.finished: List[dict] = []
        self.claimed: set = set()
        self.held: Dict[str, str] = {}
        self.waiting: Dict[str, str] = {}
        self.up = False
        self.ever = False
        # Every script the controller sent, by attempt (`<job>-<attempt>`).
        self.scripts: Dict[str, str] = {}
        # Every sync the controller performed, as (job ids handed over,
        # whether it wanted an agent running), so tests can assert on what
        # was synced rather than only on the outcome.
        self.syncs: List[tuple] = []

    @staticmethod
    def _key(spec: dict) -> str:
        return f"{spec['job_id']}-{spec['attempt']}"

    @property
    def lanes(self) -> Dict[str, dict]:
        """Per lane: the specs it holds unclaimed, in order, and what runs."""
        names = set(self.config.get("lanes") or {}) | {s["lane"] for s in self.specs if s.get("lane")}
        return {
            name: {
                "queued": sorted((s for s in self.specs if s.get("lane") == name),
                                 key=lambda s: (s.get("seq") or 0, s["job_id"])),
                "current": [entry for entry in self.current if entry.get("lane") == name],
                "up": self.up,
            }
            for name in names
        }

    def _taken(self, run_dir) -> bool:
        return any(record["run_dir"] == run_dir for record in self.node.jobs.values())

    def sync(self, specs, deps, scripts, config, want_agent, check):
        self.config = config
        self.deps = deps
        self.scripts.update(scripts or {})
        self.syncs.append(([spec["job_id"] for spec in specs], want_agent))
        report = {"claimed": [], "kept": [], "missing": [], "migrated": [], "taken": []}
        kept = []
        for spec in specs:
            if self._key(spec) in self.claimed or self._taken(spec["run_dir"]):
                report["claimed"].append({"job_id": spec["job_id"], "attempt": spec["attempt"],
                                          "run_dir": spec["run_dir"]})
                continue
            kept.append(spec)
            report["kept"].append(self._key(spec))
        for key, run_dir in (check or {}).items():
            if key in self.claimed or self._taken(run_dir):
                report["taken"].append(key)
        self.specs = kept
        if want_agent:
            self.up = self.ever = True
        self._advance(None)
        return report, (self._state() if self.ever else None), (99000 if self.up else None)

    def poll(self, lane_name: Optional[str] = None) -> dict:
        """One turn of the agent's own loop, with no controller involved."""
        self._advance(lane_name)
        state = self._state()
        if lane_name is not None:
            state["current"] = [e for e in state["current"] if e.get("lane") == lane_name]
        return state

    def stop(self, hard: bool = False) -> None:
        if hard or not self.current:
            self.up = False

    def _free_mb(self, gpu_ids) -> int:
        free = []
        for index in gpu_ids:
            gpu = self.node.gpus[index]
            free.append(gpu.total_mb - gpu.used_mb())
        return min(free) if free else 0

    def _upstream(self, dep) -> Optional[str]:
        info = self.deps.get(str(dep))
        if not isinstance(info, dict):
            return None
        if not info.get("local"):
            return info.get("state") if info.get("terminal") else None
        record = next((r for r in self.node.jobs.values() if r["run_dir"] == info["run_dir"]), None)
        if record is None:
            return "pending"
        if record["alive"]:
            return "running"
        if record["exit_code"] is None:
            return None if info.get("may_retry") else "lost"
        return "completed" if record["exit_code"] == 0 else "failed"

    def _readiness(self, spec):
        if spec.get("held"):
            return "held", spec["held"]
        terminal = ("completed", "failed", "cancelled", "timeout", "lost", "missing")
        waiting = None
        for dep in spec.get("depends_on") or []:
            state = self._upstream(dep)
            if state == "completed":
                continue
            if state in terminal:
                return "held", f"dependency {dep} ended as {state}"
            waiting = waiting or f"waits for job {dep}"
        for dep in spec.get("depends_any") or []:
            if self._upstream(dep) not in terminal:
                waiting = waiting or f"waits for job {dep}"
        return ("waiting", waiting) if waiting else ("ready", None)

    def _advance(self, lane_name=None) -> None:
        still = []
        for entry in self.current:
            record = self.node.jobs.get(entry["job_id"])
            if record is not None and record["alive"] and record["run_dir"] == entry["run_dir"]:
                still.append(entry)
            else:
                self.finished.append({"job_id": entry["job_id"], "attempt": entry.get("attempt"),
                                      "exit_code": (record or {}).get("exit_code"),
                                      "run_dir": entry["run_dir"]})
        self.current = still
        self.held, self.waiting = {}, {}
        for spec in self.specs:
            state, reason = self._readiness(spec)
            if state == "held":
                self.held[str(spec["job_id"])] = reason
            elif state == "waiting":
                self.waiting[str(spec["job_id"])] = reason
        config = self.config
        if not self.up or config.get("paused"):
            return
        exclusive = config.get("gpu_mode") == "exclusive"
        for name, lane in sorted(self.lanes.items()):
            settings = (config.get("lanes") or {}).get(name, {})
            if settings.get("paused"):
                continue
            limit = 1 if exclusive else max(1, min(int(settings.get("concurrency") or 1),
                                                   int(config.get("max_jobs_per_gpu") or 99)))
            busy = len(lane["current"])
            for spec in lane["queued"]:
                if busy >= limit or self._readiness(spec)[0] != "ready":
                    break
                needed = int(spec.get("vram_mb") or 0)
                if needed and self._free_mb(spec.get("gpu_ids") or []) < needed + int(
                        config.get("headroom_mb", 0)):
                    break  # the card filled up with work the queue did not start
                self.specs.remove(spec)
                if spec.get("run_dir") in self.node.sealed:
                    continue  # cancelled before the withdrawal got here
                self.claimed.add(self._key(spec))
                if spec.get("run_dir") in self.node.foreign_dirs:
                    continue  # the real agent leaves such a directory untouched
                entry = self.node.start_lane_job(spec)
                entry.update(attempt=spec["attempt"], lane=name, gpu_ids=list(spec.get("gpu_ids") or []))
                self.current.append(entry)
                busy += 1

    def _state(self) -> dict:
        return {
            "pid": 99000,
            "version": "fake",
            "current": [dict(entry) for entry in self.current],
            "queued": [spec["job_id"] for spec in self.specs],
            "held": dict(self.held),
            "waiting": dict(self.waiting),
            "finished": list(self.finished),
        }


class FakeBackend:
    def __init__(self, node: FakeNode):
        self.name = node.name
        self.node = node
        self.transport = FakeTransport(node)
        self.executor = FakeExecutor(node)
        self.runner = FakeNodeAgent(node)
        self.agent = self.runner

    def probe_gpus(self) -> dict:
        if not self.node.online:
            raise TransportError(f"{self.name}: unreachable")
        return self.node.nvml_payload()

    def node_sync(self, *, node_name, spool_root, queue_id, specs, deps, scripts, config,
                  want_agent, legacy=(), check=None, timeout=None):
        if not self.node.online:
            raise TransportError(f"{self.name}: unreachable")
        return self.runner.sync(list(specs), deps, scripts, config, want_agent, check)

    def node_stop(self, *, node_name, spool_root=None, hard=False, timeout=None, restart=False):
        if not self.node.online:
            raise TransportError(f"{self.name}: unreachable")
        if not restart:  # a restarted agent is up again at once
            self.runner.stop(hard=hard)

    def close(self) -> None:
        pass


class FakeCluster:
    """Holds the nodes and hands the scheduler a backend factory."""

    def __init__(self, *nodes: FakeNode):
        self.nodes = {node.name: node for node in nodes}
        self.backends = {node.name: FakeBackend(node) for node in nodes}

    def config(self) -> dict:
        return {
            "servers": [
                {
                    "hostname": f"10.0.0.{index + 1}",
                    "port": 22,
                    "username": "tester",
                    "nickname": name,
                }
                for index, name in enumerate(self.nodes)
            ]
        }

    def backend_factory(self, node):
        return self.backends[node.name]

    def __getitem__(self, name: str) -> FakeNode:
        return self.nodes[name]


def two_node_cluster() -> FakeCluster:
    """Two single-GPU machines shaped like the real ones: 72G and 24G."""
    return FakeCluster(
        FakeNode("big-node", [FakeGpu(0, "RTX PRO 6000 72GB", 73415)]),
        FakeNode("small-node", [FakeGpu(0, "RTX 3090 Ti", 24564)]),
    )


def make_scheduler(conn, cluster: FakeCluster, cfg: Optional[dict] = None, **settings) -> Scheduler:
    """A scheduler on `cluster` with SCHEDULER_SETTINGS plus `settings`, nodes synced."""
    sched = Scheduler(
        conn,
        cfg=cluster.config() if cfg is None else cfg,
        settings={**SCHEDULER_SETTINGS, **settings},
        backend_factory=cluster.backend_factory,
        owner="test",
    )
    sched.sync_nodes_from_config()
    return sched
