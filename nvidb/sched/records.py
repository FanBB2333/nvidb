"""What a node can say about the jobs that ran on it, with no queue database.

A job directory on a node describes its job by itself. The wrapper (`run.sh`)
holds the command and leaves `pid`, `started` and `exit_code` behind, and the
manifest (`job.json`) it writes when it starts names the queue that launched
the job and what was asked for. Reading those files back is all the node-local
view does - no database and no network - so any machine can answer "what ran
here?" whichever machine submitted the work, including jobs started before
manifests existed, which are reported with what their files still say.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from .. import config as nvidb_config
from .model import Job

DEFAULT_JOB_ROOT = ".nvidb/jobs"
# Where node agents keep the work handed to them, relative to $HOME.
DEFAULT_SPOOL_ROOT = ".nvidb/spool"
MANIFEST_NAME = "job.json"
MANIFEST_FORMAT = 1

# The markers `build_run_script` puts around the user's command.
COMMAND_START = "# --- job command ---"
COMMAND_END = "# --- end job command ---"

# `<id>` for a job's first attempt, `<id>-attempt-<n>` for the ones after it.
_JOB_DIR = re.compile(r"^(\d+)(?:-attempt-(\d+))?$")
# One queue's own directory under a shared job root. The prefix keeps it from
# ever looking like a job id.
_QUEUE_DIR = re.compile(r"^q-[0-9a-f]+$")

# Enough of a run.sh to find everything before a very large inline command.
_LISTING_SCRIPT_BYTES = 64 * 1024

# Where a queue keeps its files under a root it may share with other queues.
# Flat (`<root>/<id>`) is what every queue did before queues could share a
# node, and stays with a queue that already launched work that way; a new
# queue keeps its files in `<root>/q-<queue id>/`.
LAYOUT_FLAT = "flat"
LAYOUT_QUEUE = "queue"

# Prints the owner a run directory's manifest names. A manifest is one line of
# compact JSON whose strings escape every quote, so the pattern can only
# match the top-level key; `sed` keeps it one process on any node.
_OWNER_SED = r's/.*"owner":"\([^"]*\)".*/\1/p'


# --- writing ----------------------------------------------------------------

def host_label() -> str:
    """This machine's short name, as a manifest records its queue's host."""
    return socket.gethostname().split(".")[0] or "unknown"


def manifest_owner(queue_id: Optional[str], job_id: int, attempt: int,
                   submitted_at: Optional[str]) -> str:
    """The identity a run directory belongs to.

    Job ids only mean something inside one queue, and a queue's database can
    be copied, so the submit time is part of it: two different jobs never
    agree on all four.
    """
    return f"{queue_id or '-'}/{int(job_id)}/{int(attempt)}/{submitted_at or '-'}"


def build_manifest(
    job: Job,
    *,
    queue_id: Optional[str],
    node: Optional[str],
    gpu_ids: Sequence[int],
    attempt: int,
    allocation_mode: Optional[str],
) -> Dict[str, Any]:
    """What one attempt leaves on its node about itself, beside `run.sh`.

    The command is not repeated: it is in run.sh, and a large inline script
    stored twice would double what every launch sends. Nothing here may
    change between two builds of the same attempt, because a lane rebuilds
    its staged script on every pass.
    """
    return {
        "format": MANIFEST_FORMAT,
        "nvidb": nvidb_config.VERSION,
        "queue_id": queue_id,
        "queue_host": host_label(),
        "owner": manifest_owner(queue_id, job.id, attempt, job.created_at),
        "job_id": int(job.id),
        "attempt": int(attempt),
        "name": job.name or "",
        "notes": job.notes,
        "submitter": job.submitter,
        "tags": list(job.tags or []),
        "workdir": job.workdir,
        "node": node,
        "gpu_ids": [int(index) for index in gpu_ids or []],
        "gpus": int(job.gpus),
        "vram_mb": int(job.vram_mb or 0),
        "allocation_mode": allocation_mode,
        "lane": job.lane,
        "pool": job.pool,
        "priority": int(job.priority or 0),
        "depends_on": list(job.depends_on),
        "depends_any": list(job.depends_any),
        "max_runtime_s": job.max_runtime_s,
        "submitted_at": job.created_at,
    }


def queue_dir_name(queue_id: str) -> str:
    """A queue's own directory under a shared root."""
    return f"q-{queue_id}"


def queue_root(root: str, queue_id: str, layout: str) -> str:
    """The part of a shared node root that belongs to one queue."""
    if layout == LAYOUT_FLAT:
        return root
    return f"{root.rstrip('/')}/{queue_dir_name(queue_id)}"


def owner_command(manifest_path: str) -> str:
    """Shell printing the owner named by the manifest at `manifest_path`
    (already shell syntax), or nothing when there is no such manifest."""
    return f"sed -n {shlex.quote(_OWNER_SED)} {manifest_path} 2>/dev/null"


def manifest_text(manifest: Dict[str, Any]) -> str:
    """One line of ASCII JSON: safe inside a shell script, and the same text
    for the same manifest, so a node can compare owners without parsing."""
    return json.dumps(manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


# --- reading ----------------------------------------------------------------

@dataclass
class NodeRecord:
    """One attempt's directory on this machine, read back from its files."""

    run_dir: str
    job_id: int
    attempt: int
    state: str
    manifest: Optional[Dict[str, Any]] = None
    exit_code: Optional[int] = None
    pid: Optional[int] = None
    pgid: Optional[int] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    progress: Optional[str] = None
    name: str = ""
    command: str = ""
    workdir: Optional[str] = None
    node: Optional[str] = None
    gpu_ids: List[int] = field(default_factory=list)
    # When the record was last touched, for ordering jobs whose files carry
    # no start time (older wrappers did not write one).
    sort_epoch: float = 0.0

    @property
    def partial(self) -> bool:
        """Launched before manifests existed: only the job's files describe it."""
        return self.manifest is None

    @property
    def queue_id(self) -> Optional[str]:
        return (self.manifest or {}).get("queue_id")

    @property
    def queue_host(self) -> Optional[str]:
        return (self.manifest or {}).get("queue_host")

    @property
    def queue_label(self) -> str:
        """How a listing names the queue: its host, or `?` when the files
        cannot say which queue launched the job."""
        return self.queue_host or (self.queue_id or "?")

    def matches_queue(self, query: str) -> bool:
        """Whether `--queue QUERY` names this record's queue: its host name,
        its id or a prefix of it, or `?` for records without a manifest."""
        query = (query or "").strip()
        if query in ("?", "-", "legacy"):
            return self.partial
        if query.startswith("q-"):
            query = query[2:]
        return bool(query) and (
            query == self.queue_host or (self.queue_id or "").startswith(query)
        )

    def to_job(self) -> Job:
        """The record as a queue `Job`, so the usual renderers can show it."""
        manifest = self.manifest or {}
        return Job(
            id=self.job_id,
            name=self.name,
            command=self.command,
            state=self.state,
            workdir=self.workdir,
            priority=int(manifest.get("priority") or 0),
            gpus=int(manifest.get("gpus", len(self.gpu_ids)) or 0),
            vram_mb=int(manifest.get("vram_mb") or 0),
            depends_on=[int(i) for i in manifest.get("depends_on") or []],
            depends_any=[int(i) for i in manifest.get("depends_any") or []],
            max_runtime_s=manifest.get("max_runtime_s"),
            submitter=manifest.get("submitter"),
            tags=list(manifest.get("tags") or []),
            created_at=manifest.get("submitted_at"),
            started_at=self.started_at,
            finished_at=self.finished_at,
            node=self.node,
            gpu_ids=list(self.gpu_ids),
            lane=manifest.get("lane"),
            pool=manifest.get("pool"),
            remote_pid=self.pid,
            remote_pgid=self.pgid,
            run_dir=self.run_dir,
            exit_code=self.exit_code,
            attempt=self.attempt,
            notes=manifest.get("notes"),
            progress=self.progress,
            allocation_mode=manifest.get("allocation_mode"),
        )

    def to_dict(self) -> Dict[str, Any]:
        payload = self.to_job().to_dict()
        payload.update(
            queue_id=self.queue_id,
            queue_host=self.queue_host,
            partial=self.partial,
        )
        return payload


def queue_labels(records: Sequence[NodeRecord]) -> Dict[Optional[str], str]:
    """How a listing names each queue among `records`.

    A queue goes by its host's name. Two queues on one host would share it,
    so those get the start of their id as well, which `--queue` accepts.
    """
    ids_by_label: Dict[str, set] = {}
    for record in records:
        ids_by_label.setdefault(record.queue_label, set()).add(record.queue_id)
    return {
        record.queue_id: (
            f"{record.queue_label}:{record.queue_id[:4]}"
            if record.queue_id and len(ids_by_label[record.queue_label]) > 1
            else record.queue_label
        )
        for record in records
    }


def default_root() -> str:
    """The job root this machine's own queue settings name, as a path."""
    try:
        cfg = nvidb_config.load_queue_config()
    except Exception:  # an unreadable queue.yml must not hide the node's history
        cfg = {}
    root = str(((cfg or {}).get("queue") or {}).get("job_root") or DEFAULT_JOB_ROOT)
    return expand_root(root)


def default_spool_root() -> str:
    """Where node agents on this machine keep the work handed to them."""
    try:
        cfg = nvidb_config.load_queue_config()
    except Exception:
        cfg = {}
    root = str(((cfg or {}).get("queue") or {}).get("node_spool_root") or DEFAULT_SPOOL_ROOT)
    return expand_root(root)


def expand_root(root: str) -> str:
    """A job root as hosts write it - relative to $HOME unless absolute."""
    root = os.path.expanduser(str(root))
    return root if os.path.isabs(root) else os.path.join(os.path.expanduser("~"), root)


def job_dirs(root: str) -> Iterator[Tuple[str, int, int]]:
    """`(run_dir, job_id, attempt)` for every job directory under a root.

    Jobs live directly under the root, or one level down in a queue's own
    directory once queues keep separate namespaces on shared nodes.
    """
    for directory in _subdirectories(root):
        name = os.path.basename(directory)
        match = _JOB_DIR.match(name)
        if match:
            yield directory, int(match.group(1)), int(match.group(2) or 1)
        elif _QUEUE_DIR.match(name):
            for inner in _subdirectories(directory):
                match = _JOB_DIR.match(os.path.basename(inner))
                if match:
                    yield inner, int(match.group(1)), int(match.group(2) or 1)


def scan(root: str, *, full_scripts: bool = False,
         spool_root: Optional[str] = None) -> List[NodeRecord]:
    """Every job directory under `root`, oldest first - and, with
    `spool_root`, every job a node agent here holds and has not started.

    One process listing serves every liveness check, so a node with
    thousands of finished jobs costs one `ps`, not thousands.
    """
    processes: Optional[Dict[int, str]] = None
    listed = False
    records = []
    for run_dir, job_id, attempt in job_dirs(root):
        if not listed and _needs_liveness(run_dir):
            processes, listed = _process_table(), True
        records.append(read_record(
            run_dir, job_id, attempt, processes=processes or {},
            full_script=full_scripts, have_table=processes is not None,
        ))
    if spool_root:
        started = {record.run_dir for record in records if record.state != "pending"}
        records.extend(spool_records(spool_root, started=started))
    records.sort(key=lambda record: (record.sort_epoch, record.job_id, record.attempt))
    return records


def spool_records(spool_root: str, *, started=()) -> List[NodeRecord]:
    """Jobs handed to a node agent on this machine that it has not started.

    They have no job directory yet: what they are comes from the script the
    queue host sent, and why they wait from what the agent last reported.
    """
    out = []
    taken = set(started)
    for spool in _spools(spool_root):
        queue = _load_json(os.path.join(spool, "queue.json"))
        if not isinstance(queue, dict):
            continue
        state = _load_json(os.path.join(spool, "state.json"))
        state = state if isinstance(state, dict) else {}
        reasons = dict(state.get("waiting") or {})
        reasons.update(state.get("held") or {})
        since = _mtime(os.path.join(spool, "queue.json")) or 0.0
        for spec in queue.get("specs") or []:
            if not isinstance(spec, dict):
                continue
            job_id, attempt = _as_int(spec.get("job_id")), _as_int(spec.get("attempt"))
            run_dir = str(spec.get("run_dir") or "")
            key = f"{job_id}-{attempt}"
            if (job_id is None or attempt is None or not run_dir or run_dir in taken
                    or os.path.exists(os.path.join(spool, "claimed", key + ".json"))
                    or any(os.path.exists(os.path.join(run_dir, name))
                           for name in ("pid", "exit_code", "cancelled"))):
                continue
            script = _read_text(os.path.join(spool, "scripts", key + ".sh"),
                                limit=_LISTING_SCRIPT_BYTES) or ""
            parsed = parse_run_script(script)
            manifest = script_manifest(script)
            record = NodeRecord(
                run_dir=run_dir, job_id=job_id, attempt=attempt, state="pending",
                manifest=manifest, progress=reasons.get(str(job_id)),
                name=str(spec.get("name") or (manifest or {}).get("name") or ""),
                command=parsed.get("command", ""),
                workdir=(manifest or {}).get("workdir") or parsed.get("workdir"),
                node=(manifest or {}).get("node") or parsed.get("node") or None,
                gpu_ids=[int(index) for index in spec.get("gpu_ids") or []],
            )
            record.sort_epoch = since
            out.append(record)
    return out


def script_manifest(script: str) -> Optional[Dict[str, Any]]:
    """The manifest a run script writes as its job starts, or None."""
    for line in script.splitlines():
        if not line.startswith("printf ") or f"{MANIFEST_NAME}.tmp" not in line:
            continue
        try:
            words = shlex.split(line)
            # The redirection, as its own word: a `>` inside the quoted
            # manifest, in a job's name say, is part of a word.
            words = words[:words.index(">")] if ">" in words else words
            if len(words) == 3:
                return json.loads(words[2])
            if len(words) == 5:  # its cards are chosen on the node as it starts
                return json.loads(words[2] + '"gpu_ids":[]' + words[4])
        except ValueError:
            return None
    return None


def _spools(spool_root: str) -> List[str]:
    """Every agent spool under a spool root: one per node, flat or inside a
    queue's own directory."""
    out = []
    for directory in _subdirectories(spool_root):
        if os.path.isfile(os.path.join(directory, "queue.json")):
            out.append(directory)
        elif _QUEUE_DIR.match(os.path.basename(directory)):
            out.extend(inner for inner in _subdirectories(directory)
                       if os.path.isfile(os.path.join(inner, "queue.json")))
    return out


def _as_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _load_json(path: str) -> Any:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def read_record(
    run_dir: str,
    job_id: int,
    attempt: int,
    *,
    processes: Optional[Dict[int, str]] = None,
    full_script: bool = True,
    have_table: bool = False,
) -> NodeRecord:
    """Read one job directory. `processes` is a pid → command-line table."""
    manifest = _load_manifest(os.path.join(run_dir, MANIFEST_NAME))
    pid = _read_int(os.path.join(run_dir, "pid"))
    status = (_read_text(os.path.join(run_dir, "exit_code")) or "").split()
    exit_code = _parse_int(status[0]) if status else None
    finished_epoch = _parse_int(status[1]) if len(status) > 1 else None
    if exit_code is not None and finished_epoch is None:
        finished_epoch = _mtime(os.path.join(run_dir, "exit_code"))
    started_epoch = _read_int(os.path.join(run_dir, "started"))
    if started_epoch is None and pid is not None:
        # Wrappers older than the `started` file still wrote their pid first.
        started_epoch = _mtime(os.path.join(run_dir, "pid"))

    script = _read_text(
        os.path.join(run_dir, "run.sh"),
        limit=None if full_script else _LISTING_SCRIPT_BYTES,
    ) or ""
    parsed = parse_run_script(script)

    if processes is None:
        processes = _process_table() or {}
        have_table = True
    state = _derive_state(
        run_dir, pid=pid, exit_code=exit_code, processes=processes, have_table=have_table,
    )
    manifest_or_empty = manifest or {}
    record = NodeRecord(
        run_dir=run_dir,
        job_id=job_id,
        attempt=attempt,
        state=state,
        manifest=manifest,
        exit_code=exit_code,
        pid=pid,
        pgid=_read_int(os.path.join(run_dir, "pgid")),
        started_at=_iso(started_epoch),
        finished_at=_iso(finished_epoch),
        progress=_last_line(os.path.join(run_dir, "status")),
        name=str(manifest_or_empty.get("name") or parsed.get("name") or ""),
        command=parsed.get("command", ""),
        workdir=manifest_or_empty.get("workdir") or parsed.get("workdir"),
        node=manifest_or_empty.get("node") or parsed.get("node") or None,
        gpu_ids=[int(i) for i in (manifest_or_empty.get("gpu_ids")
                                  if manifest is not None else parsed.get("gpu_ids")) or []],
    )
    record.sort_epoch = float(
        started_epoch or _mtime(os.path.join(run_dir, "run.sh")) or _mtime(run_dir) or 0
    )
    return record


def read_result(run_dir: str) -> Any:
    """The job's `result.json`, if it left one."""
    raw = (_read_text(os.path.join(run_dir, "result.json")) or "").strip()
    if not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return {"raw": raw[:4000]}


def read_log(run_dir: str, *, stream: str = "stdout", lines: int = 200) -> str:
    """The last `lines` lines of a job's stdout or stderr."""
    name = "stderr.log" if stream == "stderr" else "stdout.log"
    path = os.path.join(run_dir, name)
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            # Read backwards in blocks until enough lines are in hand.
            block, data = 64 * 1024, b""
            position = size
            while position > 0 and data.count(b"\n") <= lines:
                step = min(block, position)
                position -= step
                handle.seek(position)
                data = handle.read(step) + data
    except OSError:
        return ""
    text = data.decode("utf-8", "replace")
    kept = text.splitlines(keepends=True)[-lines:] if lines > 0 else []
    return "".join(kept)


def parse_run_script(text: str) -> Dict[str, Any]:
    """What a generated run.sh says about its job: name, node, GPUs, working
    directory and the command between its markers.

    This is how jobs from before manifests are described, and where the
    command always comes from: manifests do not repeat it.
    """
    info: Dict[str, Any] = {}
    command: Optional[List[str]] = None
    for line in text.splitlines():
        if command is not None:
            if line == COMMAND_END:
                break
            command.append(line)
            continue
        if line == COMMAND_START:
            command = []
        elif line.startswith("export "):
            name, value = _assignment(line[len("export "):])
            if name == "NVIDB_JOB_NAME":
                info["name"] = value
            elif name == "NVIDB_NODE":
                info["node"] = value
            elif name == "CUDA_VISIBLE_DEVICES":
                info["gpu_ids"] = [int(part) for part in value.split(",") if part.strip().isdigit()]
        elif line.startswith("cd -- "):
            try:
                words = shlex.split(line)
            except ValueError:
                continue
            if len(words) >= 3:
                directory = words[2]
                if directory == "$HOME" or directory.startswith("$HOME/"):
                    directory = "~" + directory[len("$HOME"):]
                info["workdir"] = directory
    if command is not None:
        info["command"] = "\n".join(command)
    return info


# --- helpers ----------------------------------------------------------------

def _derive_state(run_dir: str, *, pid: Optional[int], exit_code: Optional[int],
                  processes: Dict[int, str], have_table: bool) -> str:
    """The job's state as the queue would call it, from its files alone."""
    if exit_code is not None:
        if os.path.exists(os.path.join(run_dir, "timeout")):
            return "timeout"
        if os.path.exists(os.path.join(run_dir, "cancelled")):
            return "cancelled"
        return "completed" if exit_code == 0 else "failed"
    if pid is not None and _wrapper_alive(run_dir, pid, processes, have_table):
        return "running"
    if os.path.exists(os.path.join(run_dir, "cancelled")):
        return "cancelled"
    if pid is not None:
        # Gone without publishing a status: killed outright, or its disk was
        # full when it tried. The host calls this `lost` too.
        return "lost"
    # Claimed or staged but not started yet - or a launch that died before
    # its process existed, which looks the same from here.
    return "pending"


def _wrapper_alive(run_dir: str, pid: int, processes: Dict[int, str], have_table: bool) -> bool:
    """A pid proves nothing alone: it must still be running this run.sh."""
    if have_table:
        return os.path.join(run_dir, "run.sh") in processes.get(pid, "")
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _needs_liveness(run_dir: str) -> bool:
    return (not os.path.exists(os.path.join(run_dir, "exit_code"))
            and os.path.exists(os.path.join(run_dir, "pid")))


def _process_table() -> Optional[Dict[int, str]]:
    """Every process's full command line, or None when `ps` cannot say."""
    try:
        result = subprocess.run(
            ["ps", "-ww", "-eo", "pid=,args="],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
            env=dict(os.environ, LC_ALL="C"),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    table = {}
    for line in result.stdout.decode("utf-8", "replace").splitlines():
        pid, _, command = line.strip().partition(" ")
        if pid.isdigit():
            table[int(pid)] = command.strip()
    return table


def _subdirectories(path: str) -> List[str]:
    try:
        entries = list(os.scandir(path))
    except OSError:
        return []
    return [entry.path for entry in entries if entry.is_dir(follow_symlinks=False)]


def _assignment(text: str) -> Tuple[Optional[str], str]:
    try:
        words = shlex.split(text)
    except ValueError:
        return None, ""
    if len(words) != 1 or "=" not in words[0]:
        return None, ""
    name, _, value = words[0].partition("=")
    return name, value


def _load_manifest(path: str) -> Optional[Dict[str, Any]]:
    raw = _read_text(path)
    if not raw:
        return None
    try:
        manifest = json.loads(raw)
    except ValueError:
        return None
    # A future format is still worth reading: unknown keys are ignored, and
    # a manifest that is not even an object reads as no manifest at all.
    return manifest if isinstance(manifest, dict) else None


def _read_text(path: str, *, limit: Optional[int] = None) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            data = handle.read() if limit is None else handle.read(limit)
    except OSError:
        return None
    return data.decode("utf-8", "replace")


def _read_int(path: str) -> Optional[int]:
    return _parse_int(_read_text(path, limit=64))


def _parse_int(value: Optional[str]) -> Optional[int]:
    try:
        return int((value or "").strip())
    except ValueError:
        return None


def _last_line(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 4096))
            data = handle.read()
    except OSError:
        return None
    lines = [line.strip() for line in data.decode("utf-8", "replace").splitlines() if line.strip()]
    return lines[-1] if lines else None


def _mtime(path: str) -> Optional[float]:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def _iso(epoch: Optional[float]) -> Optional[str]:
    if epoch is None:
        return None
    try:
        return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):
        return None
