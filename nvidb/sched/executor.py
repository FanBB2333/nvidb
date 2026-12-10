"""Launching, probing and killing queue jobs on a node.

Jobs run as detached process groups started from a generated `run.sh`. Nothing
is installed on the target machine: the script is delivered over the transport,
and every later interaction is a single shell round trip. A job therefore
survives the client that submitted it - which is exactly what is needed when
several short-lived clients take turns driving the same queue.
"""
from __future__ import annotations

import base64
import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from . import ledger as ledger_mod
from .records import DEFAULT_JOB_ROOT, MANIFEST_NAME, manifest_text, owner_command
from .transport import Transport, TransportError
from .termination import build_termination_command

PROBE_MARKER = "NVIDB_PROBE_V1"
PS_MARKER = "PSTABLE"
DISK_MARKER = "DISKFREE"

# The argument run.sh gives itself when it starts again to run the command.
_COMMAND_PASS = "nvidb-job-command"

# What a POSIX shell will accept on the left of `export NAME=value`.
VALID_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _process_guard(pid_expr: str, script_expr: str) -> str:
    """Return the shell predicate that proves a pid still owns ``run.sh``.

    `-ww` matters: procps trims a command line to the terminal width, which it
    takes from ``$COLUMNS`` even when writing to a pipe, and a run.sh path cut
    off at 80 columns reads as a process that is not ours.
    """
    return (
        f'[ -n "{pid_expr}" ] && kill -0 "{pid_expr}" 2>/dev/null && '
        f'ps -ww -o command= -p "{pid_expr}" 2>/dev/null | '
        f'grep -F -q -- "{script_expr}"'
    )


class LaunchRejected(TransportError):
    """The node proved that this request never reached process creation."""


class LaunchBusy(LaunchRejected):
    """Another queue reserved one of the cards since this queue last looked.

    Nothing is wrong: the placement was planned on a view of the node that is
    now out of date, and the next pass plans it again.
    """


@dataclass
class LaunchResult:
    pid: Optional[int]
    pgid: Optional[int]
    run_dir: str
    # True when this attempt was already claimed, including finished work.
    adopted: bool = False


@dataclass
class JobProbe:
    """What one shell round trip learned about a single job."""

    job_id: int
    pid: Optional[int] = None
    pgid: Optional[int] = None
    exit_code: Optional[int] = None
    alive: bool = False
    started_epoch: Optional[int] = None
    finished_epoch: Optional[int] = None
    progress: Optional[str] = None
    timed_out: bool = False
    # Whom the run directory's manifest says it belongs to, or None when it
    # has none. A different owner means another queue's job lives there.
    owner: Optional[str] = None
    # The cards the manifest names: for a job whose node chose them, the
    # only record of where it ran.
    gpu_ids: Optional[List[int]] = None

    @property
    def finished(self) -> bool:
        return self.exit_code is not None


@dataclass
class NodeProbe:
    jobs: Dict[int, JobProbe] = field(default_factory=dict)
    process_groups: Dict[int, int] = field(default_factory=dict)
    # Free space where this node keeps its job directories, or None when the
    # node could not say. Everything the queue learns about a job is written
    # there, so a filesystem with nothing left is a queue that stops reporting.
    disk_free_mb: Optional[int] = None
    # Every queue's GPU reservations on the node that still hold, from its
    # ledger (see `ledger.py`). Only read when asked for.
    ledger: List[Dict] = field(default_factory=list)


def build_run_script(
    *,
    job_id: int,
    job_name: str,
    command: str,
    run_dir: str,
    workdir: Optional[str],
    env: Optional[Dict[str, str]] = None,
    gpu_ids: Optional[Sequence[int]] = None,
    node_name: Optional[str] = None,
    manifest: Optional[Dict] = None,
    assigned_gpus: bool = False,
) -> str:
    """Generate the wrapper script that owns one job's lifetime on a node.

    The user command is embedded verbatim as script text, so it needs no shell
    quoting and multi-line commands work as written. The script records its own
    pid and process-group id before doing anything else, then runs itself a
    second time for the command and publishes that shell's exit code from an
    EXIT trap. The command therefore has a shell to itself: whatever it does
    there - its own `exit`, `exec` or EXIT trap, or an end by a signal - still
    leaves a status behind, and the file appears atomically so a probe never
    reads a half-written value.

    `manifest` (see `records.build_manifest`) is written beside the script
    as the job starts, so the node keeps a description of the job that does
    not depend on any queue's database. The wrapper writes it rather than
    the launcher because lane jobs are started by the node's own runner from
    this same script.

    With `assigned_gpus`, the cards are chosen on the node as the job starts
    and passed in `NVIDB_ASSIGNED_GPUS` (`0,1`): they become
    `CUDA_VISIBLE_DEVICES` and the manifest's `gpu_ids`, so the script - and
    its digest - stays the same whichever cards the job gets.
    """
    quoted_dir = shlex.quote(run_dir)
    lines = [
        "#!/bin/bash",
        f"# nvidb queue job {job_id}",
        f"NVIDB_JOB_DIR={quoted_dir}",
    ]
    if assigned_gpus:
        # Digits and commas only: anything else is dropped rather than
        # written into the manifest or the environment.
        lines.append('nvidb_gpus=$(printf "%s" "${NVIDB_ASSIGNED_GPUS:-}" | tr -cd "0-9,")')
    lines += [
        # The wrapper's half, up to the matching `fi`.
        f'if [ "${{1:-}}" != {_COMMAND_PASS} ]; then',
        'mkdir -p "$NVIDB_JOB_DIR"',
        'echo $$ > "$NVIDB_JOB_DIR/pid"',
        'ps -o pgid= -p $$ 2>/dev/null | tr -d " \\n" > "$NVIDB_JOB_DIR/pgid" || true',
        # The job records when it began, so a client that was not watching can
        # still report an honest runtime. Without it, a job that started and
        # finished between two passes looks as though it took no time at all.
        'date +%s > "$NVIDB_JOB_DIR/started" 2>/dev/null || true',
    ]
    if manifest is not None:
        # Best effort and published atomically: a reader sees the whole
        # manifest or none, and a full disk must not stop the job itself.
        text = manifest_text(dict(manifest, gpu_ids=[]) if assigned_gpus else manifest)
        if assigned_gpus:
            head, _sep, tail = text.partition('"gpu_ids":[]')
            body = (f"printf '%s%s%s\\n' {shlex.quote(head)}"
                    f' "\\"gpu_ids\\":[$nvidb_gpus]" {shlex.quote(tail)}')
        else:
            body = f"printf '%s\\n' {shlex.quote(text)}"
        lines.append(
            body
            + f' > "$NVIDB_JOB_DIR/{MANIFEST_NAME}.tmp" 2>/dev/null'
            f' && mv -f "$NVIDB_JOB_DIR/{MANIFEST_NAME}.tmp" "$NVIDB_JOB_DIR/{MANIFEST_NAME}"'
            " 2>/dev/null || true"
        )
    lines += [
        "nvidb_finish() {",
        "  nvidb_rc=$?",
        # The wall-clock finish time is recorded here rather than inferred from
        # whenever a client next looks, so elapsed times stay honest even if
        # nobody polls for an hour.
        '  nvidb_status="$nvidb_rc $(date +%s 2>/dev/null)"',
        '  if printf "%s" "$nvidb_status" > "$NVIDB_JOB_DIR/exit_code.tmp" &&'
        ' [ -s "$NVIDB_JOB_DIR/exit_code.tmp" ]; then',
        '    mv "$NVIDB_JOB_DIR/exit_code.tmp" "$NVIDB_JOB_DIR/exit_code"'
        " 2>/dev/null && return",
        "  fi",
        # The two-step publish produced nothing worth moving into place.
        # Dropping the temporary usually frees the block the direct write then
        # needs, and a status a probe could catch half-written still beats the
        # job looking as though it disappeared.
        '  rm -f "$NVIDB_JOB_DIR/exit_code.tmp" 2>/dev/null',
        '  printf "%s" "$nvidb_status" > "$NVIDB_JOB_DIR/exit_code" 2>/dev/null',
        "}",
        # A job its node's agent started wakes the agent as it ends, in case
        # the agent died meanwhile: where there is no cron, nothing else would.
        "nvidb_wake() {",
        '  [ -n "${NVIDB_SPOOL_DIR:-}" ] && [ -f "$NVIDB_SPOOL_DIR/ensure.sh" ] &&'
        ' /bin/sh "$NVIDB_SPOOL_DIR/ensure.sh" >/dev/null 2>&1 < /dev/null',
        "  return 0",
        "}",
        "trap 'nvidb_finish; nvidb_wake' EXIT",
        # A signal sent to the job reaches the command as well, and how the
        # command ends is the job's status. So the wrapper only notes it, and
        # bash does not run these before the command's shell has ended.
        "trap 'nvidb_stop=143' TERM",
        "trap 'nvidb_stop=130' INT",
        # A cancel can seal an attempt before a delayed child publishes its
        # pid. Such a child must never reach the user command.
        '[ ! -f "$NVIDB_JOB_DIR/cancelled" ] || exit 125',
        '[ -z "${nvidb_stop:-}" ] || exit "$nvidb_stop"',
        # A shell of its own, not a subshell: bash parses `( ... )` whole, so
        # an option like extglob, set on one line of the command, would come
        # too late for the next.
        f'"$BASH" "$0" {_COMMAND_PASS}',
        "exit $?",
        "fi",
        # The command's half. It sees no arguments, and it ends on a signal
        # only once what it is running in the foreground has.
        "set --",
        "trap 'exit 143' TERM",
        "trap 'exit 130' INT",
        f"export NVIDB_JOB_ID={shlex.quote(str(job_id))}",
        f"export NVIDB_JOB_NAME={shlex.quote(job_name or '')}",
        'export NVIDB_JOB_DIR="$NVIDB_JOB_DIR"',
        f"export NVIDB_NODE={shlex.quote(node_name or '')}",
        # A job reports its own progress by writing this file; the queue picks
        # up the last line on every probe.
        'export NVIDB_STATUS_FILE="$NVIDB_JOB_DIR/status"',
    ]

    if assigned_gpus:
        lines.append('export CUDA_VISIBLE_DEVICES="$nvidb_gpus"')
    else:
        visible = ",".join(str(index) for index in (gpu_ids or []))
        lines.append(f"export CUDA_VISIBLE_DEVICES={shlex.quote(visible)}")

    for key, value in (env or {}).items():
        # Anything a shell would refuse is dropped rather than emitted as a line
        # that fails at runtime where nobody would see it. `nvidb job submit`
        # rejects these up front, so reaching here means a hand-written record.
        if not VALID_ENV_KEY.match(str(key or "")):
            continue
        lines.append(f"export {key}={shlex.quote(str(value))}")

    if workdir:
        # Expand only the home prefix, on the node. The rest is a literal
        # path, not shell code; the submitting machine's home is irrelevant.
        directory = (
            '"$HOME"' + shlex.quote(workdir[1:])
            if workdir == "~" or workdir.startswith("~/")
            else shlex.quote(workdir)
        )
        lines.append(f"cd -- {directory} || exit 127")

    lines.extend(
        [
            "",
            "# --- job command ---",
            command.rstrip("\n"),
            "# --- end job command ---",
        ]
    )
    return "\n".join(lines) + "\n"


def _with_launch_lock(run_dir: str, command: str) -> str:
    """Serialize launch replay and cancellation on the node, including fork.

    The node already requires python3 for its probe and lane runner. An OS
    lock is released if the bootstrap dies; the durable claim below separately
    prevents that death from authorizing another execution of the attempt.
    """
    program = "\n".join([
        "import base64, fcntl, os, subprocess, sys",
        "os.makedirs(sys.argv[1], exist_ok=True)",
        "lock = open(os.path.join(sys.argv[1], 'launch.lock'), 'a')",
        "with lock:",
        "    fcntl.flock(lock, fcntl.LOCK_EX)",
        "    body = base64.b64decode(sys.stdin.buffer.read())",
        "    env = dict(os.environ, NVIDB_LAUNCH_LOCK_FD=str(lock.fileno()))",
        "    raise SystemExit(subprocess.run(['/bin/sh'], input=body, env=env, pass_fds=(lock.fileno(),)).returncode)",
    ])
    encoded = base64.b64encode(command.encode("utf-8")).decode("ascii")
    return (f"printf '%s' {shlex.quote(encoded)} | python3 -c "
            f"{shlex.quote(program)} {shlex.quote(run_dir)}")


# The manifest's `gpu_ids`, as `0,1`. The manifest is one line of compact
# JSON, and no other value in it can hold that key unescaped.
_GPU_IDS_SED = r's/.*"gpu_ids":\[\([0-9,]*\)\].*/\1/p'


def _quoted_manifest(directory_var: str) -> str:
    """The manifest inside the directory a node-side snippet holds in a variable."""
    return f'"{directory_var}/{MANIFEST_NAME}"'


def _build_launch_command(run_dir: str, script: str, owner: Optional[str] = None,
                          claim: Optional[str] = None) -> str:
    """Build the remote bootstrap that installs, starts, or adopts ``run.sh``."""
    encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
    quoted_dir = shlex.quote(run_dir)
    foreign = []
    if owner:
        # Job ids are only unique within a queue. A directory whose manifest
        # names another owner holds someone else's job: nothing in it may be
        # adopted, replaced or reported as this one's.
        foreign = [
            f"o=$({owner_command(_quoted_manifest('$d'))})",
            f'if [ -n "$o" ] && [ "$o" != {shlex.quote(owner)} ]; then'
            ' echo NVIDB_FOREIGN=1; exit 0; fi',
        ]
    command = "\n".join(
        [
            f"d={quoted_dir}",
            *foreign,
            'if [ -f "$d/cancelled" ]; then echo NVIDB_CANCELLED=1; exit 0; fi',
            # A finished attempt is just as non-repeatable as a live one.
            # Claim before fork: even a bootstrap killed between fork and the
            # pid write must never launch this attempt a second time.
            'if [ -f "$d/launch.claimed" ] || [ -f "$d/pid" ] || [ -f "$d/started" ] || [ -f "$d/exit_code" ]; then',
            '  echo "NVIDB_ADOPTED=1"',
            "else",
            *([
                # Checked and recorded under the node's ledger lock, before
                # anything is started, so two queues cannot both take a card.
                f"  r=$({claim})",
                '  case "$r" in *NVIDB_BUSY=1*) echo NVIDB_BUSY=1; exit 0;; esac',
            ] if claim else []),
            '  nvidb_reject() { echo NVIDB_REJECTED=1; exit 1; }',
            f"  printf '%s' {shlex.quote(encoded)} | base64 -d > \"$d/run.sh\" || nvidb_reject",
            '  chmod +x "$d/run.sh" || nvidb_reject',
            '  : > "$d/stdout.log" || nvidb_reject',
            '  : > "$d/stderr.log" || nvidb_reject',
            '  : > "$d/launch.claimed" || nvidb_reject',
            # setsid creates a private process group. macOS has no setsid, so
            # nohup detaches there and the missing isolation is recorded; the
            # caller will then avoid signalling the login shell's group.
            '  if command -v setsid >/dev/null 2>&1; then',
            '    echo 1 > "$d/session"',
            '    ( eval "exec ${NVIDB_LAUNCH_LOCK_FD}>&-"; setsid bash "$d/run.sh" >> "$d/stdout.log" 2>> "$d/stderr.log"'
            " < /dev/null & )",
            "  else",
            '    echo 0 > "$d/session"',
            '    ( eval "exec ${NVIDB_LAUNCH_LOCK_FD}>&-"; nohup bash "$d/run.sh" >> "$d/stdout.log" 2>> "$d/stderr.log"'
            " < /dev/null & )",
            "  fi",
            "  i=0",
            '  while [ "$i" -lt 60 ]; do',
            '    [ -s "$d/pid" ] && break',
            "    sleep 0.05",
            "    i=$((i+1))",
            "  done",
            "fi",
            'echo "NVIDB_SETSID=$(cat "$d/session" 2>/dev/null | tr -d " \\n\\r")"',
            'echo "NVIDB_PID=$(cat "$d/pid" 2>/dev/null | tr -d " \\n\\r")"',
            'echo "NVIDB_PGID=$(cat "$d/pgid" 2>/dev/null | tr -d " \\n\\r")"',
            'echo "NVIDB_ACKNOWLEDGED=1"',
        ]
    )
    return _with_launch_lock(run_dir, command)


class JobExecutor:
    """Drives job processes on one node through a `Transport`."""

    def __init__(self, transport: Transport, *, job_root: str = DEFAULT_JOB_ROOT):
        self.transport = transport
        self.job_root = job_root
        self._home: Optional[str] = None

    # --- paths ------------------------------------------------------------

    def home(self) -> str:
        """Resolve and cache the remote home directory.

        Every stored path is absolute; a `~` would not survive the quoting that
        keeps arbitrary job commands safe.
        """
        if self._home is None:
            result = self.transport.run('printf "%s" "$HOME"', timeout=15)
            home = (result.stdout or "").strip()
            if not home:
                raise TransportError(f"{self.transport.name}: could not resolve $HOME")
            self._home = home.rstrip("/")
        return self._home

    def job_root_expr(self) -> str:
        """Shell for the job root, without spending a round trip to resolve it.

        `$HOME` is left outside the quoting or it travels as five literal
        characters and the node grows a directory actually named `$HOME`.
        """
        root = self.job_root.rstrip("/")
        if root.startswith("/"):
            return shlex.quote(root)
        return '"$HOME"/' + shlex.quote(root.strip("/") or ".")

    def run_dir(self, job_id: int, attempt: int = 1) -> str:
        root = self.job_root
        if not root.startswith("/"):
            root = f"{self.home()}/{root}"
        suffix = str(int(job_id))
        if int(attempt) > 1:
            suffix += f"-attempt-{int(attempt)}"
        return f"{root.rstrip('/')}/{suffix}"

    # --- lifecycle --------------------------------------------------------

    def launch(
        self,
        *,
        job_id: int,
        job_name: str,
        command: str,
        workdir: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        gpu_ids: Optional[Sequence[int]] = None,
        node_name: Optional[str] = None,
        attempt: int = 1,
        timeout: float = 60.0,
        run_dir: Optional[str] = None,
        manifest: Optional[Dict] = None,
        reservation: Optional[Dict] = None,
        seen: Sequence[str] = (),
    ) -> LaunchResult:
        """Start or recover one attempt; an unconfirmed claim has no pid yet.

        `reservation` is recorded in the node's ledger as the attempt starts,
        unless another queue reserved one of its cards that is not in `seen`,
        the other queues' reservations the placement was planned around.
        """
        try:
            run_dir = run_dir or self.run_dir(job_id, attempt)
        except TransportError as error:
            # Resolving the path happens before the launch command is sent, so
            # another node may be tried without risking a duplicate process.
            raise LaunchRejected(str(error)) from error
        script = build_run_script(
            job_id=job_id,
            job_name=job_name,
            command=command,
            run_dir=run_dir,
            workdir=workdir,
            env=env,
            gpu_ids=gpu_ids,
            node_name=node_name,
            manifest=manifest,
        )
        owner = (manifest or {}).get("owner")
        claim = (
            ledger_mod.claim_command(dict(reservation, run_dir=run_dir), seen)
            if reservation else None
        )
        result = self.transport.run(
            _build_launch_command(run_dir, script, owner, claim), timeout=timeout
        )
        markers = _parse_markers(result.stdout)
        if markers.get("NVIDB_FOREIGN") == 1:
            raise LaunchRejected(
                f"{self.transport.name}: {run_dir} holds another queue's job"
            )
        if markers.get("NVIDB_BUSY") == 1:
            raise LaunchBusy(
                f"{self.transport.name}: GPU {','.join(map(str, reservation['gpu_ids']))} "
                "was just reserved by another queue's job"
            )
        if markers.get("NVIDB_REJECTED") == 1:
            raise LaunchRejected(
                f"{self.transport.name}: job {job_id} launch rejected: "
                f"{(result.stderr or result.stdout).strip()[:400]}"
            )
        acknowledged = 1 in (markers.get("NVIDB_ACKNOWLEDGED"), markers.get("NVIDB_CANCELLED"))
        if result.exit_status != 0 or not acknowledged:
            raise TransportError(
                f"{self.transport.name}: job {job_id} did not report a pid: "
                f"{(result.stderr or result.stdout).strip()[:400]}"
            )
        return LaunchResult(
            pid=markers.get("NVIDB_PID"),
            # Without a private session the group belongs to someone else's
            # shell, so the caller only ever gets a pgid it is safe to kill.
            pgid=markers.get("NVIDB_PGID") if markers.get("NVIDB_SETSID") == 1 else None,
            run_dir=run_dir,
            adopted=markers.get("NVIDB_ADOPTED") == 1,
        )

    def probe(self, specs: Iterable, *, timeout: float = 30.0, ledger: bool = False) -> NodeProbe:
        """Check many jobs, plus the pid→pgid table, in one round trip.

        `specs` is an iterable of `(job_id, run_dir)`. The process table lets the
        caller decide which GPU processes belong to this queue and which are
        someone else's work; with `ledger`, so do the reservations every
        queue recorded on the node.
        """
        specs = [(int(job_id), run_dir) for job_id, run_dir in specs if run_dir]

        lines = [
            "nvidb_probe() {",
            '  _id="$1"; _d="$2"',
            '  _pid=$(cat "$_d/pid" 2>/dev/null | tr -d " \\n\\r")',
            '  _pgid=$(cat "$_d/pgid" 2>/dev/null | tr -d " \\n\\r")',
            # A nohup launch on macOS shares its caller's group. Preserve the
            # launcher's explicit decision not to signal that group on refresh.
            '  if [ -f "$_d/session" ] && [ "$(cat "$_d/session")" != 1 ]; then _pgid=""; fi',
            # Liveness is checked *before* the exit code is read. A job publishes
            # its code from an EXIT trap and is gone a moment later, so reading
            # the file first and then finding no process reports "vanished" for
            # a job that finished normally in between. In this order a process
            # seen dead has already written whatever it was going to write.
            "  _alive=0",
            f'  if {_process_guard("$_pid", "$_d/run.sh")}; then _alive=1; fi',
            '  _ec=$(cat "$_d/exit_code" 2>/dev/null | tr -d "\\n\\r")',
            '  _st=$(cat "$_d/started" 2>/dev/null | tr -d " \\n\\r")',
            '  _timeout=0; [ ! -f "$_d/timeout" ] || _timeout=1',
            f"  _own=$({owner_command(_quoted_manifest('$_d'))})",
            # The owner goes last: it is the only field that is not a number.
            '  echo "JOB|$_id|$_pid|$_pgid|$_ec|$_alive|$_st|$_timeout|$_own"',
            # The status line is free-form text, so it travels on its own line
            # where only the first two fields need splitting.
            '  _line=$(tail -n 1 "$_d/status" 2>/dev/null | tr -d "\\n\\r")',
            '  if [ -n "$_line" ]; then echo "STAT|$_id|$_line"; fi',
            f"  _gpus=$(sed -n {shlex.quote(_GPU_IDS_SED)} {_quoted_manifest('$_d')} 2>/dev/null)",
            '  if [ -n "$_gpus" ]; then echo "GPUS|$_id|$_gpus"; fi',
            "}",
            f"echo {PROBE_MARKER}",
        ]
        for job_id, run_dir in specs:
            lines.append(f"nvidb_probe {job_id} {shlex.quote(run_dir)}")
        lines.append(f"echo {PS_MARKER}")
        lines.append("ps -eo pid=,pgid= 2>/dev/null || true")
        lines.append(f"echo {DISK_MARKER}")
        # The job root may not exist yet on a node that has never run anything,
        # and $HOME is on the same filesystem in every layout that matters.
        lines.append(
            f"df -Pk {self.job_root_expr()} 2>/dev/null || "
            'df -Pk "$HOME" 2>/dev/null || true'
        )
        if ledger:
            lines.append(ledger_mod.read_command())

        result = self.transport.run("\n".join(lines), timeout=timeout)
        return parse_probe_output(result.stdout)

    def reap(
        self,
        *,
        run_dir: str,
        pid: Optional[int],
        pgid: Optional[int] = None,
        grace: int = 5,
        timed_out: bool = False,
        mark_cancelled: bool = False,
    ) -> bool:
        """Kill a process left behind by a job whose record is already final.

        Returns True when something was found and signalled. The pid must still
        be running *this* job's run.sh: a job cancelled hours ago on a machine
        that was offline has a pid the node has long since handed to someone
        else, and killing that would be far worse than leaking a process.
        """
        if not run_dir:
            return False
        if pid:
            command = build_termination_command(
                run_dir, pid=pid, pgid=pgid, grace=grace, timed_out=timed_out,
            )
            if mark_cancelled:
                # Left for the node's own records, which otherwise see only
                # the exit status a TERM produces and call it a failure. A
                # job that already published its status keeps it.
                command = (
                    f"d={shlex.quote(run_dir)}; "
                    '[ -f "$d/exit_code" ] || { : > "$d/cancelled"; } 2>/dev/null; '
                    + command
                )
            failure = "could not stop job"
        else:
            # Resolve and stop an unconfirmed attempt under its launch lock.
            command = _with_launch_lock(run_dir, build_termination_command(
                run_dir, pid=None, pgid=None, grace=grace, timed_out=timed_out, seal=not timed_out,
            ))
            failure = "could not cancel launch"
        result = self.transport.run(command, timeout=20)
        if result.exit_status != 0:
            raise TransportError(f"{self.transport.name}: {failure}: {result.stderr.strip()}")
        return _parse_markers(result.stdout).get("NVIDB_REAPED") == 1

    def request_timeout(self, *, run_dir: str, pid: Optional[int],
                        pgid: Optional[int] = None) -> bool:
        """Request termination; a later probe, not this reply, proves its outcome."""
        return self.reap(run_dir=run_dir, pid=pid, pgid=pgid, timed_out=True)

    def terminate(
        self,
        *,
        run_dir: str,
        pid: Optional[int],
        pgid: Optional[int] = None,
        grace: int = 5,
    ) -> bool:
        """Cancel a live job after verifying that the pid still belongs to it."""
        return self.reap(run_dir=run_dir, pid=pid, pgid=pgid, grace=grace, mark_cancelled=True)

    def read_log(
        self, run_dir: str, *, stream: str = "stdout", lines: int = 200
    ) -> str:
        name = "stderr.log" if stream == "stderr" else "stdout.log"
        return self.transport.read_file(f"{run_dir}/{name}", tail_lines=lines)

    def read_result(self, run_dir: str):
        """Read the optional `result.json` a job may leave for its consumers."""
        raw = self.transport.read_file(f"{run_dir}/result.json").strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return {"raw": raw[:4000]}


def _parse_markers(text: str) -> Dict[str, Optional[int]]:
    """Map each `NAME=value` line to its value as an int; the first line wins."""
    markers: Dict[str, Optional[int]] = {}
    for line in (text or "").splitlines():
        name, sep, value = line.strip().partition("=")
        if sep:
            markers.setdefault(name, _maybe_int(value))
    return markers


def parse_probe_output(text: str) -> NodeProbe:
    """Parse the two-section probe payload into structured state."""
    sections = {PROBE_MARKER: "jobs", PS_MARKER: "ps", DISK_MARKER: "disk",
                ledger_mod.LEDGER_MARKER: "ledger"}
    probe = NodeProbe()
    section = None
    reservations: List[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line in sections:
            section = sections[line]
            continue
        if section == "jobs" and line.startswith("GPUS|"):
            parts = line.split("|", 2)
            job = probe.jobs.get(_maybe_int(parts[1])) if len(parts) == 3 else None
            if job is not None:
                job.gpu_ids = [int(index) for index in parts[2].strip().split(",")
                               if index.isdigit()]
        elif section == "jobs" and line.startswith("STAT|"):
            # Only the id is delimited; the rest is the status text verbatim.
            parts = line.split("|", 2)
            if len(parts) < 3:
                continue
            job = probe.jobs.get(_maybe_int(parts[1]))
            if job is not None:
                job.progress = parts[2].strip() or None
        elif section == "jobs" and line.startswith("JOB|"):
            parts = line.split("|", 8)
            if len(parts) < 6:
                continue
            job_id = _maybe_int(parts[1])
            if job_id is None:
                continue
            # The exit-code field is "<status> <epoch seconds>"; older jobs and
            # partially written files may carry only the status.
            status_parts = parts[4].split()
            probe.jobs[job_id] = JobProbe(
                job_id=job_id,
                pid=_maybe_int(parts[2]),
                pgid=_maybe_int(parts[3]),
                exit_code=_maybe_int(status_parts[0]) if status_parts else None,
                alive=parts[5] == "1",
                # Written by run.sh, and absent from jobs started before it was.
                started_epoch=_maybe_int(parts[6]) if len(parts) > 6 else None,
                finished_epoch=_maybe_int(status_parts[1]) if len(status_parts) > 1 else None,
                timed_out=len(parts) > 7 and parts[7] == "1",
                owner=(parts[8].strip() or None) if len(parts) > 8 else None,
            )
        elif section == "ps":
            parts = line.split()
            if len(parts) < 2:
                continue
            pid = _maybe_int(parts[0])
            pgid = _maybe_int(parts[1])
            if pid is not None and pgid is not None:
                probe.process_groups[pid] = pgid
        elif section == "ledger":
            reservations.append(line)
        elif section == "disk" and probe.disk_free_mb is None:
            # `df -P` guarantees one line per filesystem, with blocks, used and
            # available as fields 2 to 4. Requiring all three to be numbers is
            # what skips the header without having to recognise its wording.
            parts = line.split()
            if len(parts) < 5:
                continue
            blocks, used, available = (_maybe_int(part) for part in parts[1:4])
            if None in (blocks, used, available):
                continue
            probe.disk_free_mb = available // 1024
    probe.ledger = ledger_mod.parse_entries(reservations)
    return probe


def _maybe_int(value: str) -> Optional[int]:
    try:
        return int((value or "").strip())
    except ValueError:
        return None
