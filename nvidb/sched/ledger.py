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
    output = subprocess.check_output(["ps", "-ww", "-eo", "pid=,args="], timeout=10)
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


def ledger_same_attempt(entry, other):
    """Whether two reservations are the same attempt of the same job."""
    return all(entry.get(key) == other.get(key) for key in ("queue_id", "job_id", "attempt"))


def ledger_overlaps(entry, others):
    """Every reservation, this queue's included, on a card this one wants,
    other than this attempt's own."""
    cards = set(entry.get("gpu_ids") or [])
    return [other for other in others
            if not ledger_same_attempt(entry, other)
            and cards & set(other.get("gpu_ids") or [])]
'''

# Shared by the node-side programs that decide, on the node and with no
# controller, whether a job may start on its cards now. Appended after
# LEDGER_CORE, whose ledger it reads.
ADMISSION_CORE = r'''
# Every call into the driver or the process table is bounded: a wedged
# driver must stall one decision, never the loop that enforces timeouts.
COMMAND_TIMEOUT = 10.0


def bounded_output(argv, timeout=COMMAND_TIMEOUT):
    """A command's output, or None when it fails or does not answer in time."""
    try:
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except (OSError, ValueError):
        return None
    try:
        out, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.communicate(timeout=1)
        except Exception:
            pass
        return None
    if process.returncode != 0:
        return None
    return out.decode("utf-8", "replace")


def gpu_snapshot():
    """({index: {total, used, free}}, {(index, pid): MiB}), or None.

    None means the driver could not say how much memory is free. Processes
    whose memory the driver does not report (WSL) are simply absent from the
    second map.
    """
    cards_out = bounded_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits"])
    if cards_out is None:
        return None
    cards, by_uuid = {}, {}
    for line in cards_out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        try:
            total, used, free = (int(float(value)) for value in parts[2:5])
        except ValueError:
            continue
        cards[int(parts[0])] = {"total": total, "used": used, "free": free}
        by_uuid[parts[1]] = int(parts[0])
    usage = {}
    apps_out = bounded_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
        "--format=csv,noheader,nounits"]) or ""
    for line in apps_out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[0] in by_uuid and parts[1].isdigit():
            # A process whose memory the driver does not report still counts
            # as present on its card, with nothing attributed to it.
            key = (by_uuid[parts[0]], int(parts[1]))
            usage[key] = usage.get(key, 0) + (int(parts[2]) if parts[2].isdigit() else 0)
    return cards, usage


def process_group_table():
    """{pid: pgid} for every process on the node, or {} when ps cannot say."""
    groups = {}
    for line in (bounded_output(["ps", "-eo", "pid=,pgid="]) or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            groups[int(parts[0])] = int(parts[1])
    return groups


def entry_label(entry):
    return "%s:%s" % (entry.get("queue_host") or entry.get("queue_id"), entry.get("job_id"))


def unallocated_mb(entries, index, usage, groups):
    """MiB the reservations on card `index` promised and do not use yet.

    A job grows into its reservation some time after it starts. Until then
    the memory is promised but still free in the driver's eyes.
    """
    pending = 0
    for entry in entries:
        if index not in (entry.get("gpu_ids") or []):
            continue
        pid, group = entry.get("pid"), entry.get("pgid")
        used = sum(mb for (card, process), mb in usage.items()
                   if card == index and (process == pid or (group and groups.get(process) == group)))
        pending += max(0, int(entry.get("vram_mb") or 0) - used)
    return pending


def card_room(index, cards, usage, groups, held):
    """MiB card `index` can still give, after what `held` (the reservations
    on it) promised and does not use yet."""
    card = cards[index]
    attributed = sum(mb for (card_index, _pid), mb in usage.items() if card_index == index)
    if card["used"] > 0 and attributed == 0 and held:
        # The driver names no memory per process (WSL), so how much of a
        # reservation is already in use cannot be told: charge it whole.
        reserved = sum(int(entry.get("vram_mb") or 0) for entry in held)
        return card["total"] - max(card["used"], reserved)
    return card["free"] - unallocated_mb(held, index, usage, groups)


def choose_cards(candidates, count, needed, headroom, mode, entries, queue_id, max_jobs,
                 spread=True, snapshot=None, groups=None):
    """(the `count` cards of `candidates` to give a job asking `needed` MiB
    on each, None) - or (None, why none can be given now).

    Spread hands out the cards with the most room, pack the ones with the
    least that still fit, as the queue host would have placed the job.
    `snapshot` and `groups` reuse a `gpu_snapshot()` and a
    `process_group_table()` already taken.
    """
    if snapshot is None:
        snapshot = gpu_snapshot() if (mode or needed) else None
    if groups is None:
        groups = process_group_table() if snapshot and snapshot[1] else {}
    fitting, problems = [], []
    for index in candidates:
        problem = admission_problem([index], needed, headroom, mode, entries, queue_id,
                                    max_jobs, snapshot=snapshot or False, groups=groups)
        if problem is not None:
            problems.append(problem)
            continue
        held = [entry for entry in entries if index in (entry.get("gpu_ids") or [])]
        room = card_room(index, snapshot[0], snapshot[1], groups, held) if snapshot else 0
        fitting.append((-room if spread else room, index))
    if len(fitting) < count:
        return None, "%d of the %d GPUs it may use can take it (%s)" % (
            len(fitting), len(candidates), "; ".join(problems) or "none fit")
    return [index for _rank, index in sorted(fitting)[:count]], None


def admission_problem(indices, needed, headroom, mode, entries, queue_id, max_jobs,
                      snapshot=None, groups=None):
    """Why a job asking `needed` MiB on each card in `indices` cannot start
    now, or None when it can.

    `entries` are the live reservations on the node, every queue's and this
    one's alike, without the job's own. A card is never handed out twice:
    in exclusive mode it must be free of reservations and processes, and in
    shared mode it must hold what the job asks for after everything already
    promised there, whether or not those jobs have allocated it yet.
    `snapshot` reuses a `gpu_snapshot()` already taken (False: it failed),
    and `groups` a `process_group_table()`.
    """
    on_card = dict((index, [entry for entry in entries
                            if index in (entry.get("gpu_ids") or [])]) for index in indices)
    for index in indices:
        holders = on_card[index]
        if holders and (mode == "exclusive"
                        or any(entry.get("mode") == "exclusive" for entry in holders)):
            return "GPU %d is reserved by %s" % (
                index, ", ".join(sorted(entry_label(entry) for entry in holders)))
        ours = [entry for entry in holders if entry.get("queue_id") == queue_id]
        if mode == "shared" and max_jobs and len(ours) >= max_jobs:
            return "GPU %d already runs %d of this queue's jobs" % (index, len(ours))
    if not mode and not needed:
        # A spec from a controller that sent neither: nothing to measure.
        return None
    if snapshot is None:
        snapshot = gpu_snapshot()
    if not snapshot or any(index not in snapshot[0] for index in indices):
        # Unknown is not free. Only a spec that named no mode starts anyway,
        # as it always did.
        return "GPU memory cannot be read" if mode else None
    cards, usage = snapshot
    if mode == "exclusive":
        for index in indices:
            if any(card == index for card, _pid in usage):
                return "GPU %d runs processes this queue did not start" % index
        return None
    if groups is None:
        groups = process_group_table() if usage else {}
    for index in indices:
        free = card_room(index, cards, usage, groups, on_card[index])
        if free < needed + headroom:
            return "GPU %d has %d MiB to give, the job needs %d" % (index, free, needed + headroom)
    return None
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

# Writes one reservation unless one of its cards was reserved since the caller
# last read the ledger - by another queue, or by this queue's own node agent:
# the caller's placement was then planned without it, and has to be planned
# again.
_CLAIM_PROGRAM = LEDGER_CORE + r'''
import base64, sys
entry = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
seen = set(json.loads(base64.b64decode(sys.argv[2]).decode("utf-8")))
lock = ledger_lock()
try:
    if any(other["name"] not in seen for other in ledger_overlaps(entry, ledger_entries())):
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


def entry_name(queue_id: str, job_id: int, attempt: int) -> str:
    """The file a node's ledger keeps one attempt's reservation in."""
    return "%s-%d-%d.json" % (queue_id, int(job_id), int(attempt))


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
