"""The node agent: one queue's own scheduler, resident on one of its nodes.

A scheduler pass on the queue host decides what may run; until now it also
had to be the one to start it, so a queue on a laptop stopped moving the
moment the laptop slept, even when every remaining step was already decided:
the next job in a lane, a job waiting for another job on the same machine.

The agent removes that dependency. Each scheduler pass hands every pending
job whose machine is already decided to that machine's spool, with its order,
its dependencies and its script. The agent, started on demand and gone again
once there is nothing it could start, starts each of them when its turn comes:

* lanes strictly in order, a held or waiting head blocking the lane;
* a dependency on a job of the same node resolved from that job's own run
  directory, so `C -> Y` advances on the node while the queue host is away;
* a card handed out only after the node's ledger and the driver agree that
  it has room, under the ledger's lock (see `ledger.ADMISSION_CORE`).

What is in the spool is `Synced`: still the controller's to edit, reorder or
withdraw. What the agent started is `Claimed`, recorded in `claimed/` and in
the attempt's run directory before the job starts, and never started twice.

Everything below is shipped inline over the transport, like the NVML agent,
so a node needs nothing installed beyond python3.
"""
from __future__ import annotations

import base64
import hashlib
import json
import shlex
from typing import Dict, List, Optional, Sequence

from .ledger import ADMISSION_CORE, LEDGER_CORE
from .runner_agent import lane_slug, runner_marker, spool_path_expr

# --- the node-side program -------------------------------------------------

# What an agent holds, as one digest the agent and the sync program compute
# alike: an agent that exited because none of it could start is not started
# again for the same work.
WORK_DIGEST = r'''
def work_digest(specs, deps, config):
    text = json.dumps([specs, deps, config], sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
'''

AGENT_SCRIPT = r'''
"""nvidb node agent - starts one queue's synced work on this node."""
import errno
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
#@LEDGER_CORE@
#@ADMISSION_CORE@
#@WORK_DIGEST@

SPOOL = os.path.abspath(sys.argv[1])
VERSION = sys.argv[2] if len(sys.argv) > 2 else ""

CONFIG = os.path.join(SPOOL, "config.json")
QUEUE = os.path.join(SPOOL, "queue.json")
SCRIPTS = os.path.join(SPOOL, "scripts")
CLAIMED = os.path.join(SPOOL, "claimed")
STATE = os.path.join(SPOOL, "state.json")
ENVIRONMENT = os.path.join(SPOOL, "env.json")
PIDFILE = os.path.join(SPOOL, "agent.pid")
VERSIONFILE = os.path.join(SPOOL, "agent.version")
STOPFILE = os.path.join(SPOOL, "stop")
RESTARTFILE = os.path.join(SPOOL, "restart")
SPOOL_LOCK = os.path.join(SPOOL, "spool.lock")
AGENT_LOCK = os.path.join(SPOOL, "agent.lock")
# Left by an agent that exited with nothing it could start: what it held then.
IDLEFILE = os.path.join(SPOOL, "idle")

EXIT_DONE = 0
EXIT_ALREADY = 3     # another agent holds this spool
EXIT_RESTART = 75    # a newer agent was installed: the supervisor starts it now

# Jobs kept in the state file after they finish: enough for a controller that
# missed many passes to see what happened without reading every run directory.
FINISHED_MEMORY = 50
# Match the controller's timeout grace, including when no controller is online.
TIMEOUT_GRACE_SECONDS = 5
# A claimed job whose wrapper has not written its pid yet. It does that within
# milliseconds; one that never does was not started.
START_GRACE_SECONDS = 120
DEFAULT_INTERVAL = 3.0
DEFAULT_IDLE_EXIT = 900.0
TERMINAL = ("completed", "failed", "cancelled", "timeout", "lost")
# Exit status recorded for an attempt the agent could not start.
START_FAILED = 126


def log(message):
    sys.stderr.write("[%s] %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), message))
    sys.stderr.flush()


# Files are bytes on disk and UTF-8 text here, whatever the locale (cron's
# is C): a text-mode read would also turn a script's carriage returns into
# newlines, and its digest would never match the one it was sent with.
def write_atomic(path, text, mode=None):
    temporary = path + ".tmp-%d" % os.getpid()
    with open(temporary, "wb") as handle:
        handle.write(text.encode("utf-8"))
    if mode is not None:
        os.chmod(temporary, mode)
    os.rename(temporary, path)


def read_json(path, default=None):
    try:
        with open(path, "rb") as handle:
            return json.loads(handle.read().decode("utf-8"))
    except (IOError, OSError, ValueError):
        return default


def read_text(path):
    try:
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8")
    except (IOError, OSError, UnicodeDecodeError):
        return None


def read_int(path):
    text = (read_text(path) or "").strip()
    return int(text) if text.isdigit() else None


def mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except OSError as error:
        return error.errno == errno.EPERM
    return True


def pid_runs(pid, run_dir):
    """True when `pid` is alive *and* still running this attempt's run.sh.

    A pid alone proves nothing: the node recycles them, and crediting or
    killing an unrelated process would be far worse than losing one of ours.
    """
    if not pid_alive(pid):
        return False
    # -ww: procps otherwise trims the line to $COLUMNS, pipe or not.
    out = bounded_output(["ps", "-ww", "-o", "command=", "-p", str(pid)])
    return out is not None and os.path.join(run_dir, "run.sh") in out


def process_group_alive(pgid):
    """Whether a timed-out job still has live work in its private session.

    A failed process listing is unknown, not permission to release its
    cards; zombies do no work and must not keep them forever.
    """
    output = subprocess.check_output(
        ["ps", "-eo", "pgid=,stat="], stderr=subprocess.PIPE, timeout=COMMAND_TIMEOUT,
    ).decode("utf-8", "replace")
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] == str(pgid) and not fields[1].startswith("Z"):
            return True
    return False


def manifest_owner(run_dir):
    """Whom a run directory's manifest says it belongs to, if anyone."""
    manifest = read_json(os.path.join(run_dir, "job.json"))
    return manifest.get("owner") if isinstance(manifest, dict) else None


def attempt_claimed(run_dir):
    """Whether something already took this attempt: it is never started twice."""
    return any(os.path.exists(os.path.join(run_dir, name))
               for name in ("launch.claimed", "pid", "started", "exit_code"))


def shell_quote(text):
    return "'" + text.replace("'", "'\\''") + "'"


def crontab_lines():
    """The user's crontab, [] when they have none, None when cron is not
    usable here."""
    try:
        process = subprocess.Popen(["crontab", "-l"], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, stdin=open(os.devnull, "rb"))
        out, err = process.communicate(timeout=COMMAND_TIMEOUT)
    except Exception:
        return None
    if process.returncode != 0:
        return [] if b"no crontab" in err.lower() else None
    return out.decode("utf-8", "replace").splitlines()


def write_crontab(lines):
    """Replace the user's crontab with `lines`; none removes it."""
    try:
        if not lines:
            return subprocess.call(["crontab", "-r"], stdout=open(os.devnull, "wb"),
                                   stderr=open(os.devnull, "wb"), timeout=COMMAND_TIMEOUT) == 0
        process = subprocess.Popen(["crontab", "-"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        process.communicate(("\n".join(lines) + "\n").encode("utf-8"), timeout=COMMAND_TIMEOUT)
        return process.returncode == 0
    except Exception:
        return False


def attempt_sealed(run_dir):
    """Whether a cancel sealed this attempt before it started: its run.sh
    would exit before the command, so it is not started at all."""
    return os.path.exists(os.path.join(run_dir, "cancelled")) and not attempt_claimed(run_dir)


def attempt_state(run_dir, owner):
    """An attempt's state as the queue would call it, from its files alone.

    Liveness is read before the exit code: a wrapper publishes its code and is
    gone a moment later, so in this order a process seen dead has already
    written whatever it was going to write. None when the directory holds
    someone else's job, which only the controller can sort out.
    """
    found = manifest_owner(run_dir)
    if found and owner and found != owner:
        return None
    pid = read_int(os.path.join(run_dir, "pid"))
    alive = bool(pid) and pid_runs(pid, run_dir)
    status = (read_text(os.path.join(run_dir, "exit_code")) or "").split()
    timed_out = os.path.exists(os.path.join(run_dir, "timeout"))
    if status:
        if timed_out:
            # Terminal only once the whole session has gone.
            return "running" if pid and process_group_alive(pid) else "timeout"
        if os.path.exists(os.path.join(run_dir, "cancelled")):
            return "cancelled"
        return "completed" if status[0] == "0" else "failed"
    if alive:
        return "running"
    if os.path.exists(os.path.join(run_dir, "cancelled")):
        return "cancelled"
    if pid:
        if timed_out and process_group_alive(pid):
            return "running"
        return "lost"
    return "pending"


def spec_key(spec):
    return "%d-%d" % (int(spec.get("job_id") or 0), int(spec.get("attempt") or 1))


class Job(object):
    """One claimed attempt and the process running it."""

    def __init__(self, spec, path, gpu_ids):
        self.spec = spec
        self.path = path
        self.gpu_ids = [int(index) for index in gpu_ids or []]
        self.proc = None
        self.pid = None
        self.started_at = None
        self.claimed_at = time.time()
        # Adopted after a restart with its wrapper gone but its session still
        # alive: it holds its cards until the session ends, and is never
        # signalled, since a saved group id alone cannot prove ownership.
        self.unverified = False
        self.start_failed = False

    job_id = property(lambda self: self.spec.get("job_id"))
    attempt = property(lambda self: int(self.spec.get("attempt") or 1))
    run_dir = property(lambda self: self.spec.get("run_dir") or "")
    lane = property(lambda self: self.spec.get("lane"))
    key = property(lambda self: spec_key(self.spec))

    def record(self):
        return {"spec": self.spec, "gpu_ids": self.gpu_ids, "pid": self.pid,
                "claimed_at": self.claimed_at, "started_at": self.started_at}

    def save(self):
        write_atomic(self.path, json.dumps(self.record()))

    def alive(self):
        if self.proc is not None:
            # Our own child: poll() also reaps it, so a finished job cannot
            # linger as a zombie that still answers `kill -0`.
            running = self.proc.poll() is None
        elif self.unverified:
            return process_group_alive(self.pid)
        elif self.pid is None:
            # Claimed by an agent that stopped before seeing the pid.
            self.pid = read_int(os.path.join(self.run_dir, "pid"))
            if self.pid is None:
                if os.path.exists(os.path.join(self.run_dir, "exit_code")):
                    return False
                if time.time() - self.claimed_at < START_GRACE_SECONDS:
                    return True
                self.fail_start("the node agent stopped while starting this job")
                return False
            running = pid_runs(self.pid, self.run_dir)
        else:
            running = pid_runs(self.pid, self.run_dir)
        if running:
            return True
        return os.path.exists(os.path.join(self.run_dir, "timeout")) and process_group_alive(self.pid)

    def exit_code(self):
        parts = (read_text(os.path.join(self.run_dir, "exit_code")) or "").split()
        if parts and parts[0].lstrip("-").isdigit():
            return int(parts[0])
        if self.proc is not None and self.proc.returncode is not None:
            return int(self.proc.returncode)
        return None

    def start(self, script, environment):
        """Start the attempt; False when something else took it first."""
        run_dir = self.run_dir
        try:
            os.makedirs(run_dir)
        except OSError as error:
            if error.errno != errno.EEXIST:
                raise
        # The lock a controller's own launch of an attempt holds while it
        # checks and marks it. Under it, the attempt is marked as taken before
        # anything can run - for this agent, the next one and every
        # controller - so it never starts twice, whoever else tries.
        with open(os.path.join(run_dir, "launch.lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if attempt_claimed(run_dir) or attempt_sealed(run_dir):
                return False
            open(os.path.join(run_dir, "launch.claimed"), "a").close()
        write_atomic(os.path.join(run_dir, "run.sh"), script, 0o755)
        out = open(os.path.join(run_dir, "stdout.log"), "wb")
        err = open(os.path.join(run_dir, "stderr.log"), "wb")
        try:
            # Its own session, so the job outlives this agent: an agent that
            # is restarted or upgraded must never take the work down with it.
            self.proc = subprocess.Popen(
                ["bash", os.path.join(run_dir, "run.sh")],
                stdout=out, stderr=err, stdin=open(os.devnull, "rb"),
                preexec_fn=os.setsid, close_fds=True, env=environment,
            )
        finally:
            out.close()
            err.close()
        self.pid = self.proc.pid
        self.started_at = time.time()
        try:
            self.save()
        except (IOError, OSError):
            pass
        log("job %s started as pid %s" % (self.job_id, self.pid))
        return True

    def recover(self, record):
        """Take over an attempt a previous agent claimed. False when it is over."""
        self.claimed_at = float(record.get("claimed_at") or mtime(self.path) or time.time())
        pid = read_int(os.path.join(self.run_dir, "pid")) or record.get("pid")
        if pid and pid_runs(pid, self.run_dir):
            self.pid = int(pid)
            self.started_at = (record.get("started_at")
                               or mtime(os.path.join(self.run_dir, "pid")) or time.time())
            log("adopted job %s (pid %s)" % (self.job_id, pid))
            return True
        if pid and os.path.exists(os.path.join(self.run_dir, "timeout")) \
                and process_group_alive(pid):
            self.pid, self.unverified = int(pid), True
            log("job %s timed out and its session %s is still alive; its cards stay taken "
                "until it ends, and nothing signals it" % (self.job_id, pid))
            return True
        if not pid and not os.path.exists(os.path.join(self.run_dir, "exit_code")):
            if time.time() - self.claimed_at < START_GRACE_SECONDS:
                return True  # still being started; alive() keeps checking
            self.fail_start("the node agent stopped while starting this job")
        return False

    def fail_start(self, reason):
        """Record on the attempt itself that it never ran, so the controller
        reports a failure instead of waiting for it for ever."""
        self.start_failed = True
        log("job %s could not start: %s" % (self.job_id, reason))
        try:
            os.makedirs(self.run_dir)
        except OSError:
            pass
        try:
            with open(os.path.join(self.run_dir, "stderr.log"), "ab") as handle:
                handle.write(("nvidb node agent could not start this job: %s\n"
                              % reason).encode("utf-8"))
            path = os.path.join(self.run_dir, "exit_code")
            if not os.path.exists(path):
                write_atomic(path, "%d %d" % (START_FAILED, int(time.time())))
        except (IOError, OSError):
            pass

    def kill(self, sig):
        if not self.pid or self.unverified:
            return
        try:
            # start() created a private session whose group id is this pid.
            os.killpg(self.pid, sig)
        except OSError:
            pass


class Agent(object):
    def __init__(self):
        self.lock = None
        self.watchdog = "off"
        self.probe = {}
        self.current = []
        self.finished = []
        self.idle_since = time.time()
        self.stopping = False
        self.held = {}
        self.waiting = {}
        self.progressable = False
        self.said = {}
        self.retired = set()
        self.queued = []

    def watchdog_tag(self, config):
        return "# nvidb-watchdog:%s:%s" % (config.get("queue_id") or "-", os.path.basename(SPOOL))

    def install_watchdog(self, config):
        """Have cron run ensure.sh every minute while this spool has work.

        cron runs outside any login session, so it starts an agent again
        after a logout swept this one away, or a reboot. One tagged line in
        the user's own crontab, which is otherwise left exactly as it was.
        """
        if (config.get("watchdog") or "auto") == "none":
            return "off"
        lines = crontab_lines()
        if lines is None:
            return "absent"
        tag = self.watchdog_tag(config)
        entry = "* * * * * /bin/sh %s >/dev/null 2>&1 %s" % (
            shell_quote(os.path.join(SPOOL, "ensure.sh")), tag)
        if entry in lines:
            return "installed"
        if write_crontab([line for line in lines if tag not in line] + [entry]):
            return "installed"
        return "absent"

    def remove_watchdog(self, config):
        """Leave no trace in cron once there is nothing left to watch over."""
        lines = crontab_lines()
        if not lines:
            return
        tag = self.watchdog_tag(config)
        kept = [line for line in lines if tag not in line]
        if len(kept) != len(lines) and not write_crontab(kept):
            log("could not remove the watchdog from crontab")

    def say(self, key, message):
        """Log a reason once per change, not once per poll."""
        if self.said.get(key) != message:
            self.said[key] = message
            log(message)

    # --- claimed work ----------------------------------------------------

    def recover(self):
        """Re-establish what was running before this agent existed."""
        try:
            names = sorted(os.listdir(CLAIMED))
        except OSError:
            return
        for name in names:
            if not name.endswith(".json"):
                continue
            path = os.path.join(CLAIMED, name)
            record = read_json(path)
            if not isinstance(record, dict):
                os.unlink(path)
                continue
            spec = record.get("spec") if isinstance(record.get("spec"), dict) else record
            job = Job(spec, path, record.get("gpu_ids") or spec.get("gpu_ids"))
            if job.recover(record):
                self.current.append(job)
            else:
                self.retire(job)

    def absorb_claims(self):
        """Adopt claims this agent did not make: a sync that took over a lane
        runner's spool moves the jobs that runner started in here, and they
        count against their lane and cards from this poll on."""
        known = set(job.key for job in self.current) | self.retired
        try:
            names = sorted(os.listdir(CLAIMED))
        except OSError:
            return
        for name in names:
            if not name.endswith(".json") or name[:-5] in known:
                continue
            path = os.path.join(CLAIMED, name)
            record = read_json(path)
            if not isinstance(record, dict):
                continue
            spec = record.get("spec") if isinstance(record.get("spec"), dict) else record
            job = Job(spec, path, record.get("gpu_ids") or spec.get("gpu_ids"))
            if job.recover(record):
                self.current.append(job)
            else:
                self.retire(job)

    def retire(self, job):
        self.retired.add(job.key)
        code = job.exit_code()
        self.finished.append({
            "job_id": job.job_id, "attempt": job.attempt, "exit_code": code,
            "finished_at": time.time(), "run_dir": job.run_dir, "gpu_ids": job.gpu_ids,
            "start_failed": job.start_failed,
        })
        del self.finished[:-FINISHED_MEMORY]
        try:
            os.unlink(job.path)
        except OSError:
            pass
        log("job %s finished with exit code %s" % (job.job_id, code))

    def reap(self):
        still = []
        for job in self.current:
            if job.alive():
                still.append(job)
            else:
                self.retire(job)
        self.current = still

    def enforce_timeouts(self):
        now = time.time()
        for job in self.current:
            limit = job.spec.get("max_runtime_s")
            if not limit or not job.started_at or job.unverified:
                continue
            timeout_path = os.path.join(job.run_dir, "timeout")
            # The marker is also the termination clock. Adopting a job after a
            # restart continues its grace period instead of starting it over.
            timeout_at = read_json(timeout_path)
            if timeout_at is None:
                if now - job.started_at <= float(limit):
                    continue
                log("job %s exceeded %ss; stopping it" % (job.job_id, limit))
                write_atomic(timeout_path, str(now))
                job.kill(signal.SIGTERM)
            elif now - float(timeout_at) >= TIMEOUT_GRACE_SECONDS:
                self.say("kill-%s" % job.key, "job %s did not stop after %ss; killing it" % (
                    job.job_id, TIMEOUT_GRACE_SECONDS))
                job.kill(signal.SIGKILL)

    # --- what may start ----------------------------------------------------

    def upstream(self, dep_id, deps):
        """(state, why not known) of one dependency, as far as this node can tell."""
        info = deps.get(str(dep_id))
        if not isinstance(info, dict):
            return None, "waits for job %s, which this node knows nothing about" % dep_id
        if not info.get("local"):
            if info.get("terminal"):
                return info.get("state"), None
            return None, "waits for job %s, which this node cannot see" % dep_id
        state = attempt_state(info.get("run_dir") or "", info.get("owner"))
        if state is None:
            return None, "waits for job %s, whose run directory holds another job" % dep_id
        if state == "lost" and info.get("may_retry"):
            return None, "waits for job %s, which the queue may run again" % dep_id
        return state, None

    def readiness(self, spec, deps):
        """("ready" | "held" | "waiting", reason)."""
        if spec.get("held"):
            return "held", spec["held"]
        waiting = None
        for dep in spec.get("depends_on") or []:
            state, why = self.upstream(dep, deps)
            if state == "completed":
                continue
            if state in TERMINAL:
                # The controller says the same once it knows, and keeps the
                # job's place: a person decides what it should have waited for.
                return "held", "dependency %s ended as %s" % (dep, state)
            waiting = waiting or why or "waits for job %s" % dep
        for dep in spec.get("depends_any") or []:
            state, why = self.upstream(dep, deps)
            if state in TERMINAL:
                continue
            waiting = waiting or why or "waits for job %s" % dep
        if waiting:
            return "waiting", waiting
        return "ready", None

    def can_progress(self, spec, deps, by_id, status, seen=None):
        """Whether this spec could start without the controller's help."""
        state, _reason = status[spec_key(spec)]
        if state == "ready":
            return True
        if state == "held":
            return False
        seen = set(seen or ())
        seen.add(spec.get("job_id"))
        for dep in list(spec.get("depends_on") or []) + list(spec.get("depends_any") or []):
            info = deps.get(str(dep))
            if not isinstance(info, dict) or not info.get("local"):
                if isinstance(info, dict) and info.get("terminal"):
                    continue
                return False
            upstream = attempt_state(info.get("run_dir") or "", info.get("owner"))
            if upstream in TERMINAL or upstream == "running":
                continue
            other = by_id.get(dep)
            if other is None or dep in seen or not self.can_progress(other, deps, by_id, status, seen):
                return False
        return True

    def untaken(self, queue):
        """The specs nothing has taken yet. An attempt with files of its own
        was started once already - by this agent, an earlier one, or a lane
        runner before agents existed - and is never started again; a live
        one found that way is adopted, so it still counts against its lane
        and its cards."""
        running = set(job.key for job in self.current)
        out = []
        for spec in queue.get("specs") or []:
            if not isinstance(spec, dict) or spec_key(spec) in running:
                continue
            if spec_key(spec) in self.retired:
                continue
            run_dir = spec.get("run_dir") or ""
            if not run_dir:
                continue
            owner = manifest_owner(run_dir)
            if owner and spec.get("owner") and owner != spec["owner"]:
                # Its files belong to that other job: nothing is written or
                # adopted there. The controller reads the same manifest and
                # fails this job.
                self.say("foreign-%s" % spec_key(spec), "job %s not started: %s holds another "
                         "queue's job (%s)" % (spec.get("job_id"), run_dir, owner))
                continue
            if attempt_claimed(run_dir):
                self.adopt_unclaimed(spec)
                continue
            if attempt_sealed(run_dir):
                # Cancelled by the queue before its withdrawal reached here.
                self.say("sealed-%s" % spec_key(spec), "job %s not started: it was cancelled"
                         % spec.get("job_id"))
                continue
            out.append(spec)
        return out

    def probed(self, name, read):
        """What the driver or the process table said during this poll: read
        once, and again after each start, rather than once per waiting job."""
        if name not in self.probe:
            self.probe[name] = read()
        return self.probe[name]

    def own_reservations(self, config):
        """This agent's running GPU jobs as reservations, so that a card is
        never handed out twice even when the node ledger did not record one
        of them (its write failed, or it cannot be used at all)."""
        out = []
        for job in self.current:
            if not job.gpu_ids:
                continue
            spec = job.spec
            entry = dict(spec.get("reservation") or {})
            entry.update({
                "queue_id": entry.get("queue_id") or config.get("queue_id"),
                "job_id": spec.get("job_id"), "attempt": spec.get("attempt"),
                "vram_mb": int(entry.get("vram_mb") or spec.get("vram_mb") or 0),
                "mode": entry.get("mode") or spec.get("gpu_mode") or config.get("gpu_mode"),
                "gpu_ids": list(job.gpu_ids), "run_dir": spec.get("run_dir"),
                "pid": job.pid, "pgid": job.pid,
            })
            out.append(entry)
        return out

    def dispatch(self, config, queue):
        self.probe = {}
        deps = queue.get("deps") or {}
        specs = self.untaken(queue)
        self.queued = [spec.get("job_id") for spec in specs]
        status = dict((spec_key(spec), self.readiness(spec, deps)) for spec in specs)
        self.held = dict((str(spec.get("job_id")), status[spec_key(spec)][1]) for spec in specs
                         if status[spec_key(spec)][0] == "held")
        self.waiting = dict((str(spec.get("job_id")), status[spec_key(spec)][1]) for spec in specs
                            if status[spec_key(spec)][0] == "waiting")
        for spec in specs:
            if status[spec_key(spec)][0] == "held":
                self.say("held-%s" % spec_key(spec), "job %s held: %s"
                         % (spec.get("job_id"), status[spec_key(spec)][1]))
        by_id = dict((spec.get("job_id"), spec) for spec in specs)

        lanes = {}
        for spec in specs:
            if spec.get("lane"):
                lanes.setdefault(spec["lane"], []).append(spec)
        lane_config = config.get("lanes") or {}
        paused = bool(config.get("paused")) or self.stopping
        self.progressable = False
        for name in sorted(lanes):
            ordered = sorted(lanes[name], key=lambda s: (s.get("seq") or 0, s.get("job_id") or 0))
            settings = lane_config.get(name) or {}
            if settings.get("paused") or paused:
                continue
            # Head-of-line: a lane runs in its order, so nothing behind a job
            # that cannot start yet may be started past it.
            if self.can_progress(ordered[0], deps, by_id, status):
                self.progressable = True
            limit = self.lane_limit(config, settings)
            busy = len([job for job in self.current if job.lane == name])
            for spec in ordered:
                if busy >= limit or status[spec_key(spec)][0] != "ready":
                    break
                outcome = self.try_start(spec, config)
                if outcome == "blocked":
                    self.progressable = True  # waiting for room is still progress
                    break
                if outcome == "started":
                    busy += 1
        # Jobs bound to this node outside any lane, in the order the queue
        # host would have placed them: by priority, then by age. Nothing
        # waits behind one that cannot start yet.
        loose = sorted((spec for spec in specs if not spec.get("lane")),
                       key=lambda s: (-int(s.get("priority") or 0), int(s.get("job_id") or 0)))
        for spec in [] if paused else loose:
            if self.can_progress(spec, deps, by_id, status):
                self.progressable = True
            if status[spec_key(spec)][0] != "ready":
                continue
            if self.try_start(spec, config) == "blocked":
                self.progressable = True
        running = set(job.job_id for job in self.current)
        self.queued = [job_id for job_id in self.queued if job_id not in running]

    def lane_limit(self, config, settings):
        if config.get("gpu_mode") == "exclusive":
            return 1
        limit = max(1, int(settings.get("concurrency") or 1))
        return max(1, min(limit, int(config.get("max_jobs_per_gpu") or limit)))

    def try_start(self, spec, config):
        """"started", "blocked" (try again later) or "skipped" (never this spec)."""
        run_dir = spec.get("run_dir")
        script = read_text(os.path.join(SCRIPTS, spec_key(spec) + ".sh"))
        if script is None or hashlib.sha256(script.encode("utf-8")).hexdigest() != spec.get(
                "script_sha256"):
            self.waiting[str(spec.get("job_id"))] = "waits for its script from the queue host"
            return "blocked"
        gpus = int(spec.get("gpus") or 0)
        indices = [int(index) for index in spec.get("gpu_ids") or []]
        # No cards named: this agent chooses them, among the ones it may use.
        dynamic = gpus > 0 and not indices
        if dynamic and not spec.get("gpu_choices"):
            self.wait(spec, "no GPU of this node may be given to it")
            return "blocked"
        mode = spec.get("gpu_mode") or config.get("gpu_mode")
        needed = int(spec.get("vram_mb") or 0)
        if gpus > 0 and mode == "shared" and needed <= 0:
            return "blocked"
        if gpus <= 0:
            limit = int(config.get("max_cpu_jobs_per_node") or 0)
            own = [job for job in self.current if int(job.spec.get("gpus") or 0) <= 0]
            mine = set(job.spec.get("run_dir") for job in own)
            # The queue's CPU jobs here that this agent did not start itself.
            busy = len(own) + len([run_dir for run_dir in config.get("cpu_runs") or []
                                   if run_dir not in mine])
            if limit > 0 and busy >= limit:
                self.wait(spec, "all %d CPU slots of this node are taken" % limit)
                return "blocked"
        reservation = dict(spec.get("reservation") or {})
        lock = None
        if gpus > 0:
            try:
                lock = ledger_lock()
            except Exception as error:
                self.say("ledger", "node ledger unavailable (%s); judging by the driver alone"
                         % error)
        try:
            if gpus > 0:
                entries = []
                if lock is not None:
                    try:
                        entries = [entry for entry in ledger_entries()
                                   if not ledger_same_attempt(reservation, entry)]
                    except Exception as error:
                        self.wait(spec, "the node ledger cannot be read (%s)" % error)
                        return "blocked"
                known = set(entry.get("run_dir") for entry in entries)
                entries += [entry for entry in self.own_reservations(config)
                            if entry.get("run_dir") not in known]
                headroom = int(config.get("headroom_mb") or 0)
                max_jobs = int(config.get("max_jobs_per_gpu") or 0)
                snapshot = groups = None
                if mode or needed:
                    snapshot = self.probed("gpus", lambda: gpu_snapshot() or False)
                    groups = (self.probed("groups", process_group_table)
                              if snapshot and snapshot[1] else {})
                if dynamic:
                    indices, problem = choose_cards(
                        [int(index) for index in spec["gpu_choices"]], gpus, needed, headroom,
                        mode, entries, config.get("queue_id"), max_jobs,
                        spread=config.get("placement") != "pack", snapshot=snapshot,
                        groups=groups)
                else:
                    problem = admission_problem(indices, needed, headroom, mode, entries,
                                                config.get("queue_id"), max_jobs,
                                                snapshot=snapshot, groups=groups)
                if problem is not None:
                    self.wait(spec, problem)
                    return "blocked"
            job = Job(spec, os.path.join(CLAIMED, spec_key(spec) + ".json"), indices)
            try:
                job.save()
            except (IOError, OSError) as error:
                self.wait(spec, "its claim cannot be recorded (%s)" % error)
                return "blocked"
            self.probe = {}  # what this start takes is not in the driver's view yet
            if lock is not None and reservation:
                try:
                    ledger_write(dict(reservation, gpu_ids=indices, run_dir=run_dir))
                except Exception as error:
                    log("could not record job %s in the node ledger: %s" % (job.job_id, error))
        finally:
            if lock is not None:
                lock.close()
        self.said.pop("wait-%s" % spec_key(spec), None)
        environment = self.environment()
        if dynamic:
            environment["NVIDB_ASSIGNED_GPUS"] = ",".join(str(index) for index in indices)
        try:
            started = job.start(script, environment)
        except Exception as error:  # a bad spec must not stop the agent
            job.fail_start(str(error))
            self.retire(job)
            return "skipped"
        if not started:
            # Launched by a controller a moment ago: never a second copy.
            try:
                os.unlink(job.path)
            except OSError:
                pass
            self.adopt_unclaimed(spec)
            return "started" if any(other.key == job.key for other in self.current) else "skipped"
        self.current.append(job)
        return "started"

    def adopt_unclaimed(self, spec):
        """An attempt with files of its own and no claim here: it was started
        once already, and is never started again. A live one is adopted, so it
        still counts against its lane and its cards."""
        run_dir = spec.get("run_dir")
        pid = read_int(os.path.join(run_dir, "pid"))
        if pid and pid_runs(pid, run_dir):
            # The cards it actually got: chosen as it started, for a job
            # that names none.
            manifest = read_json(os.path.join(run_dir, "job.json")) or {}
            job = Job(spec, os.path.join(CLAIMED, spec_key(spec) + ".json"),
                      spec.get("gpu_ids") or manifest.get("gpu_ids"))
            job.pid, job.started_at = pid, mtime(os.path.join(run_dir, "pid")) or time.time()
            try:
                job.save()
            except (IOError, OSError):
                pass
            self.current.append(job)
            log("adopted job %s (pid %s), which was already running" % (job.job_id, pid))

    def wait(self, spec, reason):
        self.waiting[str(spec.get("job_id"))] = reason
        self.say("wait-%s" % spec_key(spec), "job %s waits: %s" % (spec.get("job_id"), reason))

    def environment(self):
        """The environment jobs start with: the one the queue host's own
        commands ran in, whichever way this agent itself was started."""
        saved = read_json(ENVIRONMENT)
        environment = dict(saved) if isinstance(saved, dict) else dict(os.environ)
        environment["NVIDB_SPOOL_DIR"] = SPOOL
        return dict((str(key), str(value)) for key, value in environment.items())

    # --- reporting -----------------------------------------------------------

    def publish(self, config, queue):
        write_atomic(STATE, json.dumps({
            "format": 1,
            "version": VERSION,
            "pid": os.getpid(),
            "at": time.time(),
            "stopping": self.stopping,
            "watchdog": self.watchdog,
            "queue_id": config.get("queue_id"),
            "current": [{
                "job_id": job.job_id, "attempt": job.attempt, "pid": job.pid,
                "run_dir": job.run_dir, "started_at": job.started_at,
                "gpu_ids": job.gpu_ids, "lane": job.lane,
            } for job in self.current],
            "queued": self.queued,
            "held": self.held,
            "waiting": self.waiting,
            "finished": self.finished,
        }))

    # --- the loop --------------------------------------------------------------

    def replaced(self):
        installed = (read_text(VERSIONFILE) or "").strip()
        return bool(VERSION and installed and installed != VERSION)

    def run(self):
        for path in (CLAIMED, SCRIPTS):
            try:
                os.makedirs(path)
            except OSError as error:
                if error.errno != errno.EEXIST:
                    raise
        # One agent per spool: a second one must never recover or retire
        # this one's claims.
        self.lock = open(AGENT_LOCK, "a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (IOError, OSError):
            return EXIT_ALREADY
        write_atomic(PIDFILE, "%d\n" % os.getpid())
        for path in (RESTARTFILE, IDLEFILE):
            try:
                os.unlink(path)
            except OSError:
                pass
        self.recover()
        log("node agent up (version %s, pid %d)" % (VERSION, os.getpid()))
        startup = read_json(CONFIG, {})
        self.watchdog = self.install_watchdog(startup if isinstance(startup, dict) else {})

        code = EXIT_DONE
        while True:
            config = read_json(CONFIG, {})
            config = config if isinstance(config, dict) else {}
            if self.replaced() or os.path.exists(RESTARTFILE):
                log("handing over to the agent installed since; running jobs keep running")
                code = EXIT_RESTART
                break
            self.stopping = os.path.exists(STOPFILE)
            self.reap()
            self.enforce_timeouts()
            with open(SPOOL_LOCK, "a") as lock:
                # The controller syncs and amends under this lock, so a spec is
                # either withdrawn before it is claimed or claimed before it is
                # withdrawn, never both.
                fcntl.flock(lock, fcntl.LOCK_EX)
                queue = read_json(QUEUE, {})
                queue = queue if isinstance(queue, dict) else {}
                self.absorb_claims()
                self.dispatch(config, queue)
                self.publish(config, queue)

                leaving = None
                idle_exit = float(config.get("idle_exit") or DEFAULT_IDLE_EXIT)
                if self.stopping and not self.current:
                    leaving = "stopping: no running jobs"
                elif self.current or self.progressable:
                    self.idle_since = time.time()
                elif time.time() - self.idle_since > idle_exit:
                    # Nothing could start without the queue host. Exiting
                    # keeps idle machines free of processes; the next sync
                    # starts an agent again when there is work.
                    leaving = "nothing to start for %.0fs; exiting" % (
                        time.time() - self.idle_since)
                if leaving:
                    # Still under the spool lock: a sync that lands before
                    # this has its work seen above, and one that lands after
                    # finds no agent and starts one - unless it brings
                    # nothing new, which this agent could not start either.
                    if not self.stopping:
                        try:
                            write_atomic(IDLEFILE, work_digest(
                                queue.get("specs") or [], queue.get("deps") or {}, config))
                        except (IOError, OSError):
                            pass
                    self.remove_watchdog(config)
                    self.leave()
            if leaving:
                log(leaving)
                return code
            time.sleep(float(config.get("interval") or DEFAULT_INTERVAL))

        self.leave()
        return code

    def leave(self):
        """Give up the spool to whichever agent comes next."""
        if read_int(PIDFILE) == os.getpid():
            try:
                os.unlink(PIDFILE)
            except OSError:
                pass
        if self.lock is not None:
            self.lock.close()
            self.lock = None


if __name__ == "__main__":
    try:
        sys.exit(Agent().run())
    except KeyboardInterrupt:
        sys.exit(EXIT_DONE)
'''

AGENT_SCRIPT = AGENT_SCRIPT.replace("#@LEDGER_CORE@\n", LEDGER_CORE, 1)
AGENT_SCRIPT = AGENT_SCRIPT.replace("#@ADMISSION_CORE@\n", ADMISSION_CORE, 1)
AGENT_SCRIPT = AGENT_SCRIPT.replace("#@WORK_DIGEST@\n", WORK_DIGEST, 1)

# Runs the agent, restarting it after a crash or an upgrade, until it exits
# cleanly: with nothing left to start, no process of nvidb stays behind.
SUPERVISOR_SCRIPT = r'''#!/bin/sh
# nvidb node agent supervisor
d=$1
py=$2
failures=0
while :; do
  v=$(cat "$d/agent.version" 2>/dev/null | tr -d ' \n\r')
  started=$(date +%s)
  "$py" -u "$d/agent.py" "$d" "$v"
  rc=$?
  case "$rc" in
    0|3) exit 0 ;;
    75) failures=0; continue ;;
  esac
  [ -f "$d/stop" ] && exit 0
  if [ $(( $(date +%s) - started )) -gt 60 ]; then failures=0; fi
  failures=$((failures + 1))
  if [ "$failures" -ge 30 ]; then
    echo "[$(date +%Y-%m-%dT%H:%M:%S)] agent keeps failing (exit $rc); supervisor gives up" >&2
    exit 1
  fi
  sleep 5
done
'''

# Starts a supervisor unless an agent already runs or nothing needs one. Safe
# to run at any time, from a sync, a job's exit or a watchdog: two that race
# both start one, and the second agent finds the spool taken and leaves.
ENSURE_SCRIPT = r'''#!/bin/sh
# nvidb node agent: start one if this spool has work and nobody runs it.
# Also run by cron, and by a job as it ends, so it must be cheap and safe
# to run at any time.
PATH="$PATH:/usr/local/bin:/usr/bin:/bin"
d=$(cd "$(dirname "$0")" && pwd) || exit 1
[ -f "$d/agent.py" ] && [ -f "$d/supervisor.sh" ] || exit 0
[ -f "$d/stop" ] && exit 0
p=$(cat "$d/agent.pid" 2>/dev/null | tr -d ' \n\r')
if [ -n "$p" ] && kill -0 "$p" 2>/dev/null && \
   ps -ww -o command= -p "$p" 2>/dev/null | grep -F -q -- "$d/agent.py"; then
  exit 0
fi
ls "$d/claimed/"*.json >/dev/null 2>&1 || grep -q '"job_id"' "$d/queue.json" 2>/dev/null || exit 0
py=$(cat "$d/python" 2>/dev/null | tr -d '\n\r')
[ -n "$py" ] || py=python3
# A session of its own, so neither a closing SSH connection nor a job's
# process group being signalled takes the agent with it.
if command -v setsid >/dev/null 2>&1; then
  setsid /bin/sh "$d/supervisor.sh" "$d" "$py" >> "$d/agent.log" 2>&1 < /dev/null &
else
  "$py" -c 'import os, sys; os.setsid(); os.execv("/bin/sh", ["/bin/sh"] + sys.argv[1:])' \
    "$d/supervisor.sh" "$d" "$py" >> "$d/agent.log" 2>&1 < /dev/null &
fi
exit 0
'''

AGENT_VERSION = hashlib.sha256(
    (AGENT_SCRIPT + SUPERVISOR_SCRIPT + ENSURE_SCRIPT).encode("utf-8")
).hexdigest()[:12]

DEFAULT_SPOOL_ROOT = ".nvidb/spool"
DEFAULT_INTERVAL = 3.0
# How long an agent stays with nothing it could start. Long enough that a node
# being refilled does not restart it every time, short enough that a machine
# nobody is using ends up with no nvidb processes on it.
DEFAULT_IDLE_EXIT = 900.0

SYNC_MARKER = "NVIDB_NODE_SYNC"
STATE_MARKER = "NVIDB_NODE_STATE"
STOP_MARKER = "NVIDB_NODE_STOPPED"
AGENT_MARKER = "NVIDB_NODE_AGENT"

# Written into a migrated lane runner's spool. Controllers that still run the
# old code check that a spool names their queue before staging into it; this
# names none of them, so they leave it alone.
LEGACY_FENCE = "f" * 16


def node_slug(node_name: str) -> str:
    """A directory name for a node that is readable and cannot collide."""
    return lane_slug(node_name)


def spool_dir_expr(spool_root: str, node_name: str) -> str:
    """Shell for one node's spool directory, `$HOME` left outside the quoting."""
    return spool_path_expr(spool_root, node_slug(node_name))


def script_digest(script: str) -> str:
    return hashlib.sha256(script.encode("utf-8")).hexdigest()


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _python_command(program: str, python_exe: str, *args: str) -> str:
    bootstrap = "import base64; exec(base64.b64decode(%r))" % _b64(program)
    return " ".join([shlex.quote(python_exe), "-c", shlex.quote(bootstrap), *args])


def _write_file(path_expr: str, text: str, executable: bool = False) -> str:
    """Shell that writes a file atomically from an inline base64 payload."""
    chmod = f" && chmod +x {path_expr}.tmp" if executable else ""
    return (
        f"printf '%s' {shlex.quote(_b64(text))} | base64 -d > {path_expr}.tmp{chmod} && "
        f"mv {path_expr}.tmp {path_expr}"
    )


# Brings the spool up to date with the controller's view under spool.lock, so
# the agent claims a spec either before this replaces it or after, never in
# between. A spec whose attempt was already taken stays out of the queue and is
# reported as claimed: replaying a sync never starts an attempt twice.
_SYNC_PROGRAM = r'''
import errno, fcntl, hashlib, json, os, signal, subprocess, sys, time
d = sys.argv[1]
#@WORK_DIGEST@
payload = json.load(sys.stdin)
queue_id = payload["queue_id"]
FENCE = payload["fence"]


def read_json(path):
    try:
        with open(path, "rb") as handle:
            return json.loads(handle.read().decode("utf-8"))
    except (IOError, OSError, ValueError):
        return None


def write_atomic(path, text, mode=None):
    temporary = path + ".tmp-%d" % os.getpid()
    with open(temporary, "wb") as handle:
        handle.write(text.encode("utf-8"))
    if mode is not None:
        os.chmod(temporary, mode)
    os.replace(temporary, path)


def taken(run_dir):
    return bool(run_dir) and any(os.path.exists(os.path.join(run_dir, name))
                                 for name in ("launch.claimed", "pid", "started", "exit_code"))


def alive_with(pid, marker):
    if not pid:
        return False
    result = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=10)
    return result.returncode == 0 and marker in result.stdout.decode("utf-8", "replace")


def migrate(legacy):
    """Take over a lane runner's spool from before node agents existed.

    A lane that never had one gets a fenced spool all the same: a controller
    still running the old code would otherwise create it and start a lane
    runner beside this agent, and the two would start the same job.
    """
    lane_dir = os.path.expanduser(legacy["dir"])
    if os.path.exists(os.path.join(lane_dir, "migrated")):
        return False
    existed = os.path.isdir(lane_dir)
    try:
        os.makedirs(lane_dir)
    except OSError as error:
        if error.errno != errno.EEXIST:
            raise
    lane = read_json(os.path.join(lane_dir, "lane.json")) or {}
    if lane.get("queue_id") and lane["queue_id"] != queue_id:
        return False  # another queue's lane, sharing the flat layout
    try:
        pid = int(open(os.path.join(lane_dir, "runner.pid")).read().strip())
    except (IOError, OSError, ValueError):
        pid = None
    if alive_with(pid, legacy["marker"]):
        # Stop it dispatching, then let it go; the jobs it started keep
        # running in their own sessions and are adopted below.
        open(os.path.join(lane_dir, "stop"), "a").close()
        deadline = time.monotonic() + float(payload["quiesce_timeout"])
        while alive_with(pid, legacy["marker"]):
            state = read_json(os.path.join(lane_dir, "state.json")) or {}
            if state.get("pid") == pid and state.get("stopping"):
                os.kill(pid, signal.SIGTERM)
                break
            if time.monotonic() >= deadline:
                raise SystemExit("lane runner %s did not stop; it stays in charge" % lane_dir)
            time.sleep(.05)
        while alive_with(pid, legacy["marker"]):
            if time.monotonic() >= deadline:
                raise SystemExit("lane runner %s did not exit" % lane_dir)
            time.sleep(.05)
    with open(os.path.join(lane_dir, "queue.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        claimed_dir = os.path.join(lane_dir, "claimed")
        for name in sorted(os.listdir(claimed_dir)) if os.path.isdir(claimed_dir) else []:
            path = os.path.join(claimed_dir, name)
            spec = read_json(path)
            if isinstance(spec, dict) and spec.get("run_dir"):
                spec.setdefault("attempt", 1)
                spec.setdefault("lane", legacy["lane"])
                target = os.path.join(d, "claimed", "%d-%d.json" % (
                    int(spec["job_id"]), int(spec["attempt"])))
                if not os.path.exists(target):
                    write_atomic(target, json.dumps({
                        "spec": spec, "gpu_ids": spec.get("gpu_ids") or [],
                        "claimed_at": os.path.getmtime(path), "legacy": True}))
            os.unlink(path)
        # Staged work is withdrawn: this queue hands it to its agent instead.
        # A regular file where the queue directory was makes every older
        # controller's sync of this spool fail before it stages anything or
        # starts another runner, and the fenced queue id tells it why.
        queue_dir = os.path.join(lane_dir, "queue")
        if os.path.isdir(queue_dir):
            for name in os.listdir(queue_dir):
                os.unlink(os.path.join(queue_dir, name))
            os.rmdir(queue_dir)
        write_atomic(queue_dir, "migrated to the node agent in %s\n" % d)
        lane["queue_id"] = FENCE
        write_atomic(os.path.join(lane_dir, "lane.json"), json.dumps(lane))
        open(os.path.join(lane_dir, "stop"), "a").close()
        write_atomic(os.path.join(lane_dir, "migrated"), "%s\n" % d)
    return existed


for name in ("claimed", "scripts"):
    try:
        os.makedirs(os.path.join(d, name))
    except OSError as error:
        if error.errno != errno.EEXIST:
            raise
config = read_json(os.path.join(d, "config.json")) or {}
if config.get("queue_id") and config["queue_id"] != queue_id:
    sys.stderr.write("node spool %s belongs to queue %s\n" % (d, config["queue_id"]))
    raise SystemExit(1)

report = {"claimed": [], "kept": [], "missing": [], "migrated": [], "taken": []}
for legacy in payload.get("legacy") or []:
    if migrate(legacy):
        report["migrated"].append(legacy["lane"])

def apply(claimed):
    """Write the queue the controller sent, under the spool lock."""
    specs = []
    # Only something new can get an agent that left idle anywhere.
    idle = os.path.join(d, "idle")
    if os.path.exists(idle):
        try:
            with open(idle, "rb") as handle:
                left_with = handle.read().decode("utf-8").strip()
        except (IOError, OSError, ValueError):
            left_with = None
        kept = [spec for spec in payload["specs"]
                if "%d-%d" % (int(spec["job_id"]), int(spec["attempt"])) not in claimed
                and not taken(spec.get("run_dir"))]
        if left_with != work_digest(kept, payload["deps"], payload["config"]):
            os.unlink(idle)
    for spec in payload["specs"]:
        key = "%d-%d" % (int(spec["job_id"]), int(spec["attempt"]))
        if key in claimed or taken(spec.get("run_dir")):
            report["claimed"].append({"job_id": spec["job_id"], "attempt": spec["attempt"],
                                      "run_dir": spec.get("run_dir")})
            continue
        path = os.path.join(d, "scripts", key + ".sh")
        body = payload["scripts"].get(key)
        if body is not None:
            if hashlib.sha256(body.encode("utf-8")).hexdigest() != spec["script_sha256"]:
                raise SystemExit("script for %s does not match its digest" % key)
            write_atomic(path, body)
        else:
            try:
                with open(path, "rb") as handle:
                    present = hashlib.sha256(handle.read()).hexdigest()
            except (IOError, OSError):
                present = None
            if present != spec["script_sha256"]:
                report["missing"].append(key)
        specs.append(spec)
        report["kept"].append(key)
    # Attempts the controller no longer hands over, and whether something
    # already took them: one that started is the controller's to adopt, not
    # to forget.
    for key, run_dir in sorted((payload.get("check") or {}).items()):
        if key in claimed or taken(run_dir):
            report["taken"].append(key)
    wanted = set(key + ".sh" for key in report["kept"])
    for name in os.listdir(os.path.join(d, "scripts")):
        if name.endswith(".sh") and name not in wanted:
            os.unlink(os.path.join(d, "scripts", name))
    write_atomic(os.path.join(d, "config.json"), json.dumps(payload["config"]))
    write_atomic(os.path.join(d, "queue.json"), json.dumps(
        {"specs": specs, "deps": payload["deps"], "at": time.time()}))
    # Jobs start in the environment the queue host's commands get here, even
    # when the agent itself was started some other way.
    write_atomic(os.path.join(d, "env.json"), json.dumps(dict(os.environ)), 0o600)


with open(os.path.join(d, "spool.lock"), "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    claimed = {}
    for name in os.listdir(os.path.join(d, "claimed")):
        if not name.endswith(".json"):
            continue
        record = read_json(os.path.join(d, "claimed", name))
        if not isinstance(record, dict):
            raise SystemExit("cannot safely read claimed job %s" % name)
        spec = record.get("spec") if isinstance(record.get("spec"), dict) else record
        claimed[name[:-5]] = spec.get("run_dir")
    refused = sorted(key for key, run_dir in (payload.get("require") or {}).items()
                     if key in claimed or taken(run_dir))
    if refused:
        # A change to jobs one of which started a moment ago applies whole or
        # not at all: the spool stays exactly as it was.
        report["refused"] = refused
        report["taken"] = list(refused)
    else:
        apply(claimed)
    # The agent left with nothing it could start, and nothing since changes that.
    report["idle"] = os.path.exists(os.path.join(d, "idle"))
sys.stdout.write("%s %s\n" % (payload["marker"], json.dumps(report)))
'''
_SYNC_PROGRAM = _SYNC_PROGRAM.replace("#@WORK_DIGEST@", WORK_DIGEST.strip(), 1)


def build_sync_command(
    *,
    node_name: str,
    spool_root: str,
    queue_id: str,
    specs: Sequence[dict],
    deps: Dict[str, dict],
    scripts: Dict[str, str],
    config: dict,
    want_agent: bool,
    legacy: Sequence[dict] = (),
    check: Optional[Dict[str, str]] = None,
    require: Optional[Dict[str, str]] = None,
    python_exe: str = "python3",
    quiesce_timeout: float = 15.0,
) -> str:
    """One round trip: bring the node's spool up to date, install or upgrade
    the agent, start it if there is work, and read its state back."""
    payload = json.dumps({
        "queue_id": queue_id, "marker": SYNC_MARKER, "fence": LEGACY_FENCE,
        "specs": list(specs), "deps": deps, "scripts": scripts, "config": config,
        "legacy": list(legacy), "check": dict(check or {}), "require": dict(require or {}),
        "quiesce_timeout": float(quiesce_timeout),
    })
    lines = [
        f"d={spool_dir_expr(spool_root, node_name)}",
        'mkdir -p "$d" || exit 1',
        # Job scripts inside this document can exceed execve's per-argument
        # limit, so it travels on stdin. JSON escapes newlines, so the quoted
        # heredoc's delimiter cannot occur as a line of it.
        _python_command(_SYNC_PROGRAM, python_exe, '"$d"')
        + " <<'NVIDB_NODE_PAYLOAD' || exit 1",
        payload,
        "NVIDB_NODE_PAYLOAD",
        'v=$(cat "$d/agent.version" 2>/dev/null | tr -d " \\n\\r")',
        f'if [ "$v" != {shlex.quote(AGENT_VERSION)} ]; then',
        "  " + _write_file('"$d/agent.py"', AGENT_SCRIPT) + " || exit 1",
        "  " + _write_file('"$d/supervisor.sh"', SUPERVISOR_SCRIPT, executable=True) + " || exit 1",
        "  " + _write_file('"$d/ensure.sh"', ENSURE_SCRIPT, executable=True) + " || exit 1",
        f'  echo {shlex.quote(AGENT_VERSION)} > "$d/agent.version"',
        "fi",
        # By its full path: cron, which also runs ensure.sh, has a short PATH.
        f'py=$(command -v {shlex.quote(python_exe)} 2>/dev/null || printf %s {shlex.quote(python_exe)})',
        'printf "%s\\n" "$py" > "$d/python"',
    ]
    if want_agent:
        # Not when the agent left idle and this sync brought it nothing new.
        lines += ['rm -f "$d/stop"', '[ -f "$d/idle" ] || /bin/sh "$d/ensure.sh" || true']
    lines += [
        # Whether an agent runs right now. One just started may not have
        # written its pid yet; the next sync sees it.
        'p=$(cat "$d/agent.pid" 2>/dev/null | tr -d " \\n\\r")',
        'if [ -n "$p" ] && ps -ww -o command= -p "$p" 2>/dev/null | grep -F -q -- "$d/agent.py"; then',
        f'  echo "{AGENT_MARKER}=$p"',
        "fi",
        f"echo {STATE_MARKER}", 'cat "$d/state.json" 2>/dev/null || true',
    ]
    return "\n".join(lines)


def build_stop_command(*, node_name: str, spool_root: str, hard: bool = False,
                       restart: bool = False, timeout: float = 15.0,
                       queue_id: str = "") -> str:
    """Stop the node's agent, or restart it, without touching a running job.

    A soft stop lets the agent finish watching its running jobs first; a
    hard one ends it now. Either way the next sync that hands the node work
    starts an agent again.
    """
    lines = [
        f"d={spool_dir_expr(spool_root, node_name)}",
        '[ -d "$d" ] || { echo ' + STOP_MARKER + '; exit 0; }',
    ]
    if restart:
        lines += [': > "$d/restart"', 'rm -f "$d/stop"', '/bin/sh "$d/ensure.sh" 2>/dev/null || true']
    else:
        lines.append(': > "$d/stop"')
        # A stopped agent is not to be started again by cron either. Its
        # line goes, and the rest of the crontab stays as it was.
        tag = shlex.quote(f"# nvidb-watchdog:{queue_id or '-'}:")
        lines += [
            'if command -v crontab >/dev/null 2>&1 && t=$(crontab -l 2>/dev/null); then',
            f'  tag={tag}"$(basename "$d")"',
            '  if printf "%s\\n" "$t" | grep -F -q -- "$tag"; then',
            '    k=$(printf "%s\\n" "$t" | grep -v -F -- "$tag")',
            '    if [ -n "$k" ]; then printf "%s\\n" "$k" | crontab -; else crontab -r; fi',
            "  fi",
            "fi",
        ]
    if hard and not restart:
        lines += [
            'p=$(cat "$d/agent.pid" 2>/dev/null | tr -d " \\n\\r")',
            'if [ -n "$p" ] && ps -ww -o command= -p "$p" 2>/dev/null | grep -F -q -- "$d/agent.py"; then',
            '  kill "$p" 2>/dev/null',
            "  i=0",
            f'  while kill -0 "$p" 2>/dev/null && [ "$i" -lt {int(timeout * 20)} ]; do sleep 0.05; i=$((i+1)); done',
            '  if kill -0 "$p" 2>/dev/null; then echo "node agent $p did not stop" >&2; exit 1; fi',
            "fi",
        ]
    lines.append(f"echo {STOP_MARKER}")
    return "\n".join(lines)


def parse_sync(stdout: str) -> Optional[dict]:
    """The sync report the node wrote under its spool lock, or None."""
    for line in (stdout or "").splitlines():
        if line.startswith(SYNC_MARKER + " "):
            try:
                report = json.loads(line[len(SYNC_MARKER) + 1:])
            except ValueError:
                return None
            return report if isinstance(report, dict) else None
    return None


def parse_agent(stdout: str) -> Optional[int]:
    """The pid of the agent running when the sync finished, or None."""
    for line in (stdout or "").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name == AGENT_MARKER and value.isdigit():
            return int(value)
        if line.startswith(STATE_MARKER):
            break
    return None


def parse_state(stdout: str) -> Optional[dict]:
    """The agent's state document after the sync's state marker, or None."""
    _, marker, tail = (stdout or "").partition(STATE_MARKER + "\n")
    if not marker:
        return None
    try:
        state = json.loads(tail)
    except ValueError:
        return None
    return state if isinstance(state, dict) else None


def legacy_lanes(lane_names: Sequence[str], lane_spool_root: str) -> List[dict]:
    """The pre-agent lane spools of these lanes, for a sync to take over."""
    root = lane_spool_root.rstrip("/")
    out = []
    for name in lane_names:
        slug = lane_slug(name)
        path = f"{root}/{slug}" if root.startswith("/") else f"~/{root.strip('/')}/{slug}"
        out.append({"lane": name, "dir": path, "marker": runner_marker(name)})
    return out
