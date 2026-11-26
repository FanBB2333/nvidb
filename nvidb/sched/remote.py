"""Forwarding queue commands to the machine that holds the queue.

When the scheduler lives on a always-on node rather than on the laptop, the
laptop should not open a second, private queue database: there is one queue, and
it is over there. So a client with `remote:` configured stops opening a database
at all and hands the whole command line to the same `nvidb` on the far side.

Running the real CLI remotely, rather than reimplementing it over some protocol,
is what keeps `job submit`, `job wait`, `logs -f`, the TUI and the exit codes
behaving identically whether or not the queue happens to be local.
"""
from __future__ import annotations

import base64
import os
import shlex
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import config as nvidb_config
from ..ssh_proxy import normalize_proxyjump
from . import keeper as keeper_mod
from .identity import default_submitter
from .transport import MAX_INLINE_COMMAND_BYTES

# Set on the far side so a misconfigured remote pointing at itself fails as a
# plain command instead of looping forever.
NO_REMOTE_ENV = "NVIDB_QUEUE_NO_REMOTE"

# Flags that mean something here and nothing there; the ones in
# _LOCAL_VALUE_FLAGS take the next token with them.
_LOCAL_ONLY_FLAGS = ("--db-path", "--local", "--remote")
_LOCAL_VALUE_FLAGS = ("--db-path", "--remote")

# Stands in for the remote path of a locally-read `--script` file until the
# command line is assembled, since that one argument must reach the far side as
# a shell expansion rather than as a quoted literal.
_SCRIPT_SENTINEL = "\x00nvidb-script\x00"


def load_target(cfg: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """The configured queue host, or None when this machine owns the queue."""
    if os.environ.get(NO_REMOTE_ENV):
        return None
    if cfg is None:
        cfg = nvidb_config.load_queue_config()
    return _configured_target(cfg)


def _configured_target(cfg: dict) -> Optional[Dict[str, Any]]:
    raw = cfg.get("remote")
    if raw is None:
        raw = (cfg.get("queue") or {}).get("remote")
    if not isinstance(raw, dict):
        return None
    host = raw.get("host") or raw.get("hostname")
    if not host:
        return None
    port = raw.get("port")
    return {
        "host": str(host),
        "port": int(port) if port else None,
        "username": raw.get("username") or raw.get("user"),
        "nvidb": str(raw.get("nvidb") or "nvidb"),
        # "ensure" starts the keeper as a side effect of any command, which is
        # how a queue host that rebooted comes back without a cron entry.
        "keeper": str(raw.get("keeper") or "ensure"),
        "nvidb_home": raw.get("nvidb_home"),
        "ssh_options": [str(option) for option in (raw.get("ssh_options") or [])],
    }


def adhoc_target(name: str) -> Dict[str, Any]:
    """The machine `--remote NAME` runs one command on, and how to reach it.

    NAME is a server of this machine's nvidb configuration - its nickname or
    hostname, reached with that entry's port, user, key and proxyjump - or
    else anything ssh accepts, such as an alias from ~/.ssh/config. The
    command runs against that machine's own queue. Its nvidb is the entry's
    `nvidb:` when given, else the one on its PATH, else the one its queue
    keeper runs: a non-interactive shell rarely has a conda environment on
    its PATH, and a queue host's keeper always names its nvidb.
    """
    name = str(name or "").strip()
    if not name:
        raise ValueError("--remote needs a machine: a server nickname or an ssh host")
    configured = _configured_target(nvidb_config.load_queue_config())
    if configured is not None and configured["host"] == name:
        return configured
    entry = _server_entry(name)
    if entry is None:
        return {"host": name, "port": None, "username": None, "nvidb": None,
                "keeper": "off", "nvidb_home": None, "ssh_options": []}
    options = []
    jump = normalize_proxyjump(entry.get("proxyjump"))
    if jump:
        options.append(f"ProxyJump={jump}")
    if entry.get("identityfile"):
        options.append(f"IdentityFile={os.path.expanduser(str(entry['identityfile']))}")
    port = entry.get("port")
    return {
        "host": str(entry.get("hostname") or name),
        "port": int(port) if port else None,
        "username": entry.get("username") or None,
        "nvidb": entry.get("nvidb") or None,
        "keeper": "off",
        "nvidb_home": entry.get("nvidb_home"),
        "ssh_options": options,
    }


def _server_entry(name: str) -> Optional[dict]:
    """The configured server called `name`, from the queue's list first."""
    for cfg in (nvidb_config.load_queue_config(), nvidb_config.load_config()):
        for server in (cfg or {}).get("servers") or []:
            if isinstance(server, dict) and name in (
                    str(server.get("nickname") or ""), str(server.get("hostname") or "")):
                return server
    return None


def split_command(argv: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split at the first `--`, which separates our flags from the job's command.

    Everything after it belongs to the user's command and is passed through
    untouched - a job that itself takes `--db-path` must arrive intact.
    """
    argv = list(argv)
    for index, token in enumerate(argv):
        if token == "--":
            return argv[:index], argv[index:]
    return argv, []


def _strip_local_flags(head: Sequence[str]) -> List[str]:
    out: List[str] = []
    skip = False
    # Before `queue`/`job`, `--remote` is the monitor's own switch, which
    # takes no value and means nothing to the queue: it is left alone.
    command_seen = False
    for token in head:
        if skip:
            skip = False
            continue
        local = _LOCAL_ONLY_FLAGS if command_seen else ("--db-path", "--local")
        if token in local:
            skip = token in _LOCAL_VALUE_FLAGS
            continue
        if any(token.startswith(f"{flag}=") for flag in local):
            continue
        if token in ("queue", "q", "job"):
            command_seen = True
        out.append(token)
    return out


def _queue_subcommand(head: Sequence[str]) -> Optional[str]:
    """The queue subcommand in `head`, past any root flags given before it."""
    if head[:1] not in (["queue"], ["q"]):
        return None
    tokens = iter(head[1:])
    for token in tokens:
        if token == "--refresh":
            next(tokens, None)
        elif not token.startswith("-"):
            return token
    return None


def _point_script_at_temp_file(head: List[str]) -> List[str]:
    """Rewrite `--script FILE` so it names the file we are about to write there."""
    out: List[str] = []
    replace_next = False
    for token in head:
        if replace_next:
            out.append(_SCRIPT_SENTINEL)
            replace_next = False
            continue
        if token == "--script":
            out.append(token)
            replace_next = True
            continue
        if token.startswith("--script="):
            out.append(f"--script={_SCRIPT_SENTINEL}")
            continue
        out.append(token)
    return out


def _quote(token: str) -> str:
    if token == _SCRIPT_SENTINEL:
        return '"$nvidb_script"'
    if token == f"--script={_SCRIPT_SENTINEL}":
        return '--script="$nvidb_script"'
    return shlex.quote(token)


def build_command(
    target: Dict[str, Any],
    argv: Sequence[str],
    *,
    script_text: Optional[str] = None,
) -> str:
    """The shell command to run on the queue host for this invocation."""
    head, tail = split_command(argv)
    head = _strip_local_flags(head)
    # The short alias is a client-side convenience. Forward the canonical
    # spelling so queue hosts running an older nvidb still understand it, and
    # so keeper lifecycle detection below has one command form to recognise.
    if head and head[0] == "q":
        head[0] = "queue"
    if script_text is not None:
        head = _point_script_at_temp_file(head)

    lines: List[str] = []
    # Keeper lifecycle commands must observe state without auto-starting it.
    if (target.get("keeper") == "ensure"
            and _queue_subcommand(head) not in ("keeper", "daemon")
            and "--no-tick" not in head):
        # Folded into the same command, so keeping the queue alive costs no
        # extra round trip. Warnings stay on stderr so JSON stdout remains
        # machine-readable, while a missing or broken keeper is no longer
        # mistaken for a queue that will keep scheduling after disconnect.
        home = target.get("nvidb_home")
        keeper = (
            shlex.quote(f"{str(home).rstrip('/')}/{keeper_mod.SCRIPT_NAME}")
            if home else f'"$HOME/.nvidb/{keeper_mod.SCRIPT_NAME}"'
        )
        lines.append(f"nvidb_keeper={keeper}")
        lines.extend(
            [
                'if [ ! -f "$nvidb_keeper" ]; then',
                '  printf \'%s\\n\' "warning: queue keeper is not installed at '
                '$nvidb_keeper; run nvidb queue keeper install --start" >&2',
                f'elif [ -f "$(dirname "$nvidb_keeper")/{keeper_mod.STOPPED_NAME}" ]; then :',
                'elif ! nvidb_keeper_error=$(sh "$nvidb_keeper" ensure 2>&1); then',
                '  printf \'%s\\n\' "warning: queue keeper could not be started: '
                '$nvidb_keeper" >&2',
                '  [ -z "$nvidb_keeper_error" ] || printf \'  %s\\n\' '
                '"$nvidb_keeper_error" >&2',
                "fi",
            ]
        )

    if script_text is not None:
        # The same base64 hop the executor uses to put a run script on a node:
        # a job body may contain quotes, newlines and non-ASCII.
        encoded = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
        lines.append("nvidb_script=$(mktemp)")
        lines.append(
            f"printf '%s' {shlex.quote(encoded)} | base64 -d > \"$nvidb_script\""
        )

    if target.get("nvidb"):
        nvidb = shlex.quote(str(target["nvidb"]))
    else:
        lines.extend(_find_nvidb(target.get("nvidb_home")))
        nvidb = '"$nvidb_bin"'

    env = [f"{NO_REMOTE_ENV}=1"]
    if head[:2] == ["job", "submit"]:
        env.append(f"NVIDB_SUBMITTER={shlex.quote(default_submitter())}")
    if target.get("nvidb_home"):
        env.append(f"NVIDB_HOME={shlex.quote(str(target['nvidb_home']))}")
    command = " ".join([*env, nvidb, *[_quote(token) for token in [*head, *tail]]])

    if script_text is None:
        lines.append(command)
    else:
        # The temporary file has to go whatever the command did, and the
        # command's status is what the caller is waiting for.
        lines.append("nvidb_rc=0")
        lines.append(f"{command} || nvidb_rc=$?")
        lines.append('rm -f "$nvidb_script"')
        lines.append("exit $nvidb_rc")
    return "\n".join(lines)


def _find_nvidb(nvidb_home: Optional[str]) -> List[str]:
    """Shell lines leaving the far side's nvidb in $nvidb_bin, or failing."""
    keeper = (
        shlex.quote(f"{str(nvidb_home).rstrip('/')}/{keeper_mod.SCRIPT_NAME}")
        if nvidb_home else f'"$HOME/.nvidb/{keeper_mod.SCRIPT_NAME}"'
    )
    return [
        "nvidb_bin=$(command -v nvidb 2>/dev/null) || nvidb_bin=",
        f"nvidb_keeper_script={keeper}",
        'if [ -z "$nvidb_bin" ] && [ -f "$nvidb_keeper_script" ]; then',
        # The keeper script records the nvidb it runs, shell-quoted.
        '  nvidb_bin=$(sed -n "s/^DEFAULT_NVIDB=//p" "$nvidb_keeper_script" | head -n 1)',
        "  case \"$nvidb_bin\" in \\'*\\') nvidb_bin=${nvidb_bin#\\'}; nvidb_bin=${nvidb_bin%\\'} ;; esac",
        "fi",
        'if [ -z "$nvidb_bin" ] || [ ! -x "$nvidb_bin" ]; then',
        "  printf '%s\\n' \"error: no nvidb found on $(hostname): none on PATH and no queue"
        " keeper here names one; give its path as nvidb: on the server's entry\" >&2",
        "  exit 127",
        "fi",
    ]


def ssh_argv(target: Dict[str, Any], command: str, *, tty: bool = False) -> List[str]:
    argv = ["ssh"]
    if tty:
        argv.append("-t")
    if target.get("port"):
        argv += ["-p", str(target["port"])]
    for option in target.get("ssh_options") or []:
        argv += ["-o", option]
    host = str(target["host"])
    username = target.get("username")
    argv.append(f"{username}@{host}" if username else host)
    argv.append(command)
    return argv


def forward(
    target: Dict[str, Any],
    argv: Sequence[str],
    *,
    tty: bool = False,
    script_text: Optional[str] = None,
) -> int:
    """Run this invocation on the queue host, inheriting our streams.

    stdin, stdout and stderr are passed straight through, so `logs --follow`,
    `job wait` and the TUI behave as if they were running here, and the remote
    exit status - which `queue alerts` and `job wait` use to say what happened -
    is what this process returns.
    """
    command = build_command(target, argv, script_text=script_text)
    script = command.encode("utf-8")
    try:
        if len(script) > MAX_INLINE_COMMAND_BYTES:
            return subprocess.run(ssh_argv(target, "sh -s", tty=tty), input=script).returncode
        return subprocess.call(ssh_argv(target, command, tty=tty))
    except FileNotFoundError:
        print("error: ssh not found on this machine", file=sys.stderr)
        return 1
