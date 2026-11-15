"""A node's ledger of GPU reservations, shared by every queue that uses it.

Each queue knows its own reservations from its database and sees everyone
else's work only through NVML. That is enough once the other work is running,
but a job that has been placed and has not yet grown into its memory is
invisible there, so two queues could promise the same card. The ledger closes
that gap: every GPU reservation a queue makes on a node is also a small file
in `~/.nvidb/ledger/` on that node, which every queue reads when it probes the
node and checks, under one node-wide lock, just before it starts a job.

An entry needs no cleanup protocol. It holds for as long as its job has not
finished and is either running or still being launched, which the files in
the job's own run directory say; whoever reads the ledger next drops the
entries that no longer hold. The programs below are shipped inline, the way
the lane runner is, and are plain stdlib.
"""
from __future__ import annotations

import base64
import json
import shlex
from typing import Dict, Iterable, List, Optional, Sequence

LEDGER_FORMAT = 1

# The first line of the ledger section in a probe's output.
LEDGER_MARKER = "NVIDB_LEDGER"

# Shared by every node-side program that reads or writes the ledger: the
# probe's reader, the launch bootstrap's claim and the lane runner.
LEDGER_CORE = r'''
import fcntl, json, os, subprocess, time

# The same place for every queue on the node, whatever its job root.
LEDGER = os.path.join(os.path.expanduser("~"), ".nvidb", "ledger")
# A reservation whose job has not written its pid yet. A launch does that
# within seconds; one that never does died before starting the job.
LEDGER_LAUNCH_GRACE = 120.0


def ledger_lock():
    """Hold the node-wide lock reservations are checked and written under."""
    try:
        os.makedirs(LEDGER)
    except OSError:
        if not os.path.isdir(LEDGER):
            raise
    handle = open(os.path.join(LEDGER, "lock"), "a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def ledger_processes():
    """{pid: command line} for every process on the node, from one listing."""
    output = subprocess.check_output(["ps", "-ww", "-eo", "pid=,args="])
    table = {}
    for line in output.decode("utf-8", "replace").splitlines():
        fields = line.strip().split(None, 1)
        if fields and fields[0].isdigit():
            table[int(fields[0])] = fields[1] if len(fields) > 1 else ""
    return table


def _ledger_file(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except (IOError, OSError):
        return ""


def ledger_holds(entry, processes, now):
    """Whether a reservation still holds: its job has not finished, and it is
    either running or still being launched."""
    run_dir = entry.get("run_dir") or ""
    if not run_dir or os.path.exists(os.path.join(run_dir, "exit_code")):
        return False
    pid = _ledger_file(os.path.join(run_dir, "pid"))
    if pid.isdigit():
        return os.path.join(run_dir, "run.sh") in processes.get(int(pid), "")
    if os.path.exists(os.path.join(run_dir, "cancelled")):
        return False
    return now - float(entry.get("at") or 0) < LEDGER_LAUNCH_GRACE


def ledger_entries(processes=None):
    """Every reservation that still holds, with its job's pid and group.

    The ones that no longer hold are removed on the way: whoever reads the
    ledger next cleans up after a job that ended.
    """
    try:
        names = sorted(os.listdir(LEDGER))
    except OSError:
        return []
    if processes is None:
        processes = ledger_processes()
    now = time.time()
    live = []
    for name in names:
        path = os.path.join(LEDGER, name)
        if ".tmp-" in name:
            # Left by a writer that died; anything recent may still be written.
            try:
                if now - os.path.getmtime(path) > 3600:
                    os.unlink(path)
            except OSError:
                pass
            continue
        if not name.endswith(".json"):
            continue
        try:
            with open(path) as handle:
                entry = json.load(handle)
        except (IOError, OSError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        if not ledger_holds(entry, processes, now):
            try:
                os.unlink(path)
            except OSError:
                pass
            continue
        run_dir = entry.get("run_dir") or ""
        pid = _ledger_file(os.path.join(run_dir, "pid"))
        group = _ledger_file(os.path.join(run_dir, "pgid"))
        if _ledger_file(os.path.join(run_dir, "session")) not in ("", "1"):
            group = ""  # a launch without setsid shares its caller's group
        entry["name"] = name
        entry["pid"] = int(pid) if pid.isdigit() else None
        entry["pgid"] = int(group) if group.isdigit() else None
        live.append(entry)
    return live


def ledger_write(entry):
    """Record one reservation. The caller holds the ledger lock."""
    entry = dict(entry, at=time.time())
    name = "%s-%d-%d.json" % (entry["queue_id"], int(entry["job_id"]), int(entry["attempt"]))
    path = os.path.join(LEDGER, name)
    temporary = path + ".tmp-%d" % os.getpid()
    with open(temporary, "w") as handle:
        json.dump(entry, handle)
    os.rename(temporary, path)
    return name


def ledger_conflicts(entry, others):
    """Other queues' reservations on any card this one wants."""
    cards = set(entry.get("gpu_ids") or [])
    return [other for other in others
            if other.get("queue_id") != entry.get("queue_id")
            and cards & set(other.get("gpu_ids") or [])]
'''

# Prints every reservation that still holds, one JSON object per line. A node
# where no queue ever wrote one has no ledger, and reading creates none.
_READ_PROGRAM = LEDGER_CORE + r'''
import sys
if os.path.isdir(LEDGER):
    lock = ledger_lock()
    try:
        for entry in ledger_entries():
            sys.stdout.write(json.dumps(entry, sort_keys=True) + "\n")
    finally:
        lock.close()
'''

# Writes one reservation unless another queue reserved one of its cards since
# the caller last read the ledger: the caller's placement was then planned
# without it, and has to be planned again.
_CLAIM_PROGRAM = LEDGER_CORE + r'''
import base64, sys
entry = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
seen = set(json.loads(base64.b64decode(sys.argv[2]).decode("utf-8")))
lock = ledger_lock()
try:
    if any(other["name"] not in seen for other in ledger_conflicts(entry, ledger_entries())):
        sys.stdout.write("NVIDB_BUSY=1\n")
    else:
        ledger_write(entry)
finally:
    lock.close()
'''


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _python(program: str, *args: str) -> str:
    """A `python3 -c` command running `program`, quoted for any POSIX shell."""
    bootstrap = "import base64; exec(base64.b64decode(%r))" % _b64(program)
    return " ".join(["python3", "-c", shlex.quote(bootstrap), *args])


def read_command() -> str:
    """Shell printing the node's live reservations after `LEDGER_MARKER`.

    A broken or missing python3 leaves the section empty rather than failing
    the probe it rides along with.
    """
    return f"echo {LEDGER_MARKER}\n{_python(_READ_PROGRAM)} 2>/dev/null || true"


def claim_command(entry: dict, seen: Iterable[str]) -> str:
    """Shell that records `entry`, or prints `NVIDB_BUSY=1` and records nothing."""
    return _python(
        _CLAIM_PROGRAM,
        shlex.quote(_b64(json.dumps(entry, sort_keys=True))),
        shlex.quote(_b64(json.dumps(sorted(seen)))),
    )


def build_entry(
    *,
    queue_id: str,
    queue_host: str,
    owner: str,
    job_id: int,
    attempt: int,
    run_dir: str,
    gpu_ids: Sequence[int],
    vram_mb: int,
    mode: str,
    kind: str,
) -> Dict:
    """One reservation, as the ledger stores it (the node adds the time)."""
    return {
        "format": LEDGER_FORMAT,
        "queue_id": queue_id,
        "queue_host": queue_host,
        "owner": owner,
        "job_id": int(job_id),
        "attempt": int(attempt),
        "run_dir": run_dir,
        "gpu_ids": [int(index) for index in gpu_ids],
        "vram_mb": int(vram_mb or 0),
        "mode": mode,
        "kind": kind,
    }


def parse_entries(lines: Iterable[str]) -> List[Dict]:
    """The reservations in a probe's ledger section; unreadable lines are skipped."""
    out = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("name") and entry.get("queue_id"):
            out.append(entry)
    return out


def label(entry: Dict) -> str:
    """How a reservation of another queue is named: its host and job id."""
    return f"{entry.get('queue_host') or entry.get('queue_id')}:{entry.get('job_id')}"


def others(entries: Iterable[Dict], queue_id: Optional[str]) -> List[Dict]:
    """The reservations that belong to queues other than `queue_id`."""
    return [entry for entry in entries if entry.get("queue_id") != queue_id]
