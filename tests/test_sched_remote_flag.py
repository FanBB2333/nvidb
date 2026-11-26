"""`--remote HOST`: one command, on another machine, against its own queue."""
import os
import shutil
import subprocess
import sys

import pytest

from nvidb import config as nvidb_config
from nvidb.sched import cli as sched_cli
from nvidb.sched import remote as remote_mod


@pytest.fixture
def home(isolated_nvidb_config, tmp_path, monkeypatch):
    """This machine's nvidb directory, with config discovery left real.

    The suite-wide guard against forwarding (NVIDB_QUEUE_NO_REMOTE) stays on:
    an explicit --remote must not need it lifted.
    """
    directory = tmp_path / "nvidb"
    directory.mkdir()
    monkeypatch.setattr(nvidb_config, "WORKING_DIR", directory)
    monkeypatch.setenv("NVIDB_HOME", str(directory))
    monkeypatch.delenv("NVIDB_QUEUE_CONFIG", raising=False)
    return directory


@pytest.fixture
def parser():
    root = sched_cli.ArgumentParser(prog="nvidb")
    sched_cli.register_parsers(root.add_subparsers(dest="command"))
    return root


@pytest.fixture
def forwarded(monkeypatch):
    """What would have been run over ssh, instead of running it."""
    calls = []

    def fake_forward(target, argv, *, tty=False, script_text=None):
        calls.append({"target": target, "argv": list(argv), "tty": tty,
                      "command": remote_mod.build_command(target, argv, script_text=script_text)})
        return 0

    monkeypatch.setattr(remote_mod, "forward", fake_forward)
    return calls


SERVERS = """servers:
  - hostname: "100.64.0.7"
    port: 2222
    username: "alice"
    nickname: "lab7"
    proxyjump: "bastion"
    identityfile: "~/.ssh/lab7"
  - hostname: "lab8.example.com"
    nickname: "lab8"
    nvidb: "/opt/nvidb/bin/nvidb"
"""


def test_a_configured_server_is_reached_the_way_its_entry_says(home):
    (home / "config.yml").write_text(SERVERS)
    target = remote_mod.adhoc_target("lab7")
    assert target == {
        "host": "100.64.0.7", "port": 2222, "username": "alice", "nvidb": None,
        "keeper": "off", "nvidb_home": None,
        "ssh_options": ["ProxyJump=bastion",
                        f"IdentityFile={os.path.expanduser('~/.ssh/lab7')}"],
    }
    assert remote_mod.ssh_argv(target, "true") == [
        "ssh", "-p", "2222", "-o", "ProxyJump=bastion",
        "-o", f"IdentityFile={os.path.expanduser('~/.ssh/lab7')}", "alice@100.64.0.7", "true",
    ]
    assert remote_mod.adhoc_target("lab8.example.com")["nvidb"] == "/opt/nvidb/bin/nvidb"


def test_anything_else_is_an_ssh_host(home):
    assert remote_mod.adhoc_target("gpu-box") == {
        "host": "gpu-box", "port": None, "username": None, "nvidb": None,
        "keeper": "off", "nvidb_home": None, "ssh_options": [],
    }
    with pytest.raises(ValueError):
        remote_mod.adhoc_target("  ")


def test_the_configured_queue_host_keeps_its_settings(home):
    (home / "queue.yml").write_text("remote:\n  host: qh\n  nvidb: /usr/local/bin/nvidb\n")
    target = remote_mod.adhoc_target("qh")
    assert target["nvidb"] == "/usr/local/bin/nvidb" and target["keeper"] == "ensure"


@pytest.mark.parametrize("argv", [
    ["queue", "status", "--remote", "lab7", "--no-tick"],
    ["queue", "status", "--remote=lab7", "--no-tick"],
])
def test_the_flag_itself_stays_here(argv):
    target = {"host": "h", "nvidb": "/x/nvidb", "keeper": "off"}
    assert remote_mod.build_command(target, argv).splitlines()[-1] == (
        "NVIDB_QUEUE_NO_REMOTE=1 /x/nvidb queue status --no-tick")


def test_the_monitors_own_remote_switch_is_forwarded_untouched():
    target = {"host": "h", "nvidb": "/x/nvidb", "keeper": "off"}
    assert remote_mod.build_command(target, ["--remote", "queue", "status"]).splitlines()[-1] == (
        "NVIDB_QUEUE_NO_REMOTE=1 /x/nvidb --remote queue status")


def test_every_command_goes_to_the_named_machine(parser, home, forwarded, monkeypatch):
    for argv in (["job", "ls", "--here", "--remote", "lab7"],
                 ["queue", "role", "--remote", "lab7", "--json"],
                 ["queue", "--remote", "lab7", "status"]):
        monkeypatch.setattr(sys, "argv", ["nvidb", *argv])
        assert sched_cli.dispatch(parser.parse_args(argv)) == 0
    assert [call["argv"] for call in forwarded] == [
        ["job", "ls", "--here", "--remote", "lab7"],
        ["queue", "role", "--remote", "lab7", "--json"],
        ["queue", "--remote", "lab7", "status"],
    ]
    assert all("--remote" not in call["command"] for call in forwarded)
    # Looking at another machine starts nothing there besides the command.
    assert all("nvidb_keeper=" not in call["command"] for call in forwarded)


def test_the_monitors_remote_switch_is_not_a_host(parser, home, forwarded, monkeypatch):
    args = parser.parse_args(["queue", "role", "--json"])
    args.remote = True  # what `nvidb --remote queue role` can leave behind
    monkeypatch.setattr(sched_cli, "cmd_role", lambda args: 0)
    args.func = sched_cli.cmd_role
    assert sched_cli.dispatch(args) == 0 and not forwarded


def test_remote_cannot_be_combined_with_local(parser, home, forwarded, capsys):
    argv = ["queue", "status", "--remote", "lab7", "--local", "--json"]
    assert sched_cli.dispatch(parser.parse_args(argv)) == 1
    assert "--remote" in capsys.readouterr().out and not forwarded


# --- finding nvidb over there -----------------------------------------------------

def _shells():
    return [shell for shell in ("/bin/sh", shutil.which("zsh"), shutil.which("bash")) if shell]


def _fake_nvidb(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\necho "ran $0 $*"\n')
    path.chmod(0o755)
    return path


def _run_far_side(shell, command, far_home, path):
    env = {"HOME": str(far_home), "PATH": path}
    return subprocess.run([shell, "-c", command], capture_output=True, text=True, env=env,
                          timeout=30)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
@pytest.mark.parametrize("shell", _shells())
def test_the_far_side_finds_the_nvidb_its_keeper_runs(shell, tmp_path):
    far_home = tmp_path / "far home"
    nvidb = _fake_nvidb(far_home / "conda envs" / "lab" / "bin" / "nvidb")
    keeper = far_home / ".nvidb" / "queue-keeper.sh"
    keeper.parent.mkdir(parents=True)
    # As keeper.render writes it: shell-quoted, here because of the spaces.
    keeper.write_text(f"#!/bin/sh\nDEFAULT_NVIDB_HOME=x\nDEFAULT_NVIDB='{nvidb}'\n")
    target = {"host": "h", "nvidb": None, "keeper": "off"}
    command = remote_mod.build_command(target, ["job", "ls", "--here", "--remote", "h"])
    result = _run_far_side(shell, command, far_home, "/usr/bin:/bin")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"ran {nvidb} job ls --here"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
@pytest.mark.parametrize("shell", _shells())
def test_nvidb_on_the_path_comes_first_and_none_at_all_is_an_error(shell, tmp_path):
    far_home = tmp_path / "home"
    far_home.mkdir()
    on_path = _fake_nvidb(tmp_path / "bin" / "nvidb")
    command = remote_mod.build_command({"host": "h", "nvidb": None, "keeper": "off"},
                                       ["queue", "status"])
    found = _run_far_side(shell, command, far_home, f"{on_path.parent}:/usr/bin:/bin")
    assert found.stdout.strip() == f"ran {on_path} queue status"
    missing = _run_far_side(shell, command, far_home, "/usr/bin:/bin")
    assert missing.returncode == 127 and "no nvidb found" in missing.stderr
