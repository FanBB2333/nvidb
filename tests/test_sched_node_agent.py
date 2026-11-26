"""The node agent, executed for real against a temporary home.

It runs on machines nobody administers, with nobody watching, so "it parses"
is not enough: every test here drives the shipped sync command, supervisor
and agent through a POSIX shell, the way a node runs them.
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from nvidb.sched import ledger as ledger_mod
from nvidb.sched import node_agent, records, runner_agent
from nvidb.sched.executor import build_run_script
from nvidb.sched.model import Job

pytestmark = pytest.mark.skipif(os.name == "nt", reason="nodes are POSIX machines")

QID = "fedcba987654"
LANE = "test:0"


class Node:
    """One machine's home directory, with the agent's spool inside it."""

    def __init__(self, tmp_path):
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.jobs = tmp_path / "jobs"
        self.spool_root = tmp_path / "spool"
        self.spool = self.spool_root / node_agent.node_slug("test")
        self.env = dict(os.environ, HOME=str(self.home))
        self.config = {
            "queue_id": QID, "queue_host": "laptop", "gpu_mode": "shared",
            "headroom_mb": 512, "max_jobs_per_gpu": 4, "paused": False,
            "lanes": {LANE: {"gpu_ids": [0], "concurrency": 1, "paused": False}},
            "interval": 0.05, "idle_exit": 1.0,
            # Never the developer's own crontab: watchdog tests bring their own.
            "watchdog": "none",
        }

    def spec(self, job_id, command, *, seq=None, lane=LANE, attempt=1, depends_on=(),
             depends_any=(), max_runtime_s=None, held=None, gpus=0, gpu_ids=(), vram_mb=0,
             gpu_mode=None, reservation=None, priority=0, gpu_choices=()):
        suffix = str(job_id) if attempt == 1 else f"{job_id}-attempt-{attempt}"
        run_dir = str(self.jobs / suffix)
        job = Job(id=job_id, name=f"job{job_id}", command=command, state="pending",
                  created_at="2026-11-26T00:00:00+00:00", gpus=gpus, lane=lane)
        manifest = records.build_manifest(job, queue_id=QID, node="test", gpu_ids=list(gpu_ids),
                                          attempt=attempt, allocation_mode=gpu_mode)
        script = build_run_script(job_id=job_id, job_name=f"job{job_id}", command=command,
                                  run_dir=run_dir, workdir=None, gpu_ids=list(gpu_ids),
                                  node_name="test", manifest=manifest,
                                  assigned_gpus=gpus > 0 and not gpu_ids)
        spec = {
            "job_id": job_id, "attempt": attempt, "run_dir": run_dir,
            "owner": manifest["owner"], "queue_id": QID, "lane": lane,
            "seq": seq if seq is not None else job_id * 1000, "priority": priority,
            "gpus": gpus, "gpu_ids": list(gpu_ids), "gpu_choices": list(gpu_choices),
            "vram_mb": vram_mb, "gpu_mode": gpu_mode,
            "max_runtime_s": max_runtime_s, "depends_on": list(depends_on),
            "depends_any": list(depends_any), "held": held, "reservation": reservation,
            "script_sha256": node_agent.script_digest(script),
        }
        return spec, script

    def sync(self, items, *, deps=None, config=None, want_agent=True, send_scripts=True,
             legacy=()):
        specs = [spec for spec, _ in items]
        scripts = ({f"{spec['job_id']}-{spec['attempt']}": script for spec, script in items}
                   if send_scripts else {})
        command = node_agent.build_sync_command(
            node_name="test", spool_root=str(self.spool_root), queue_id=QID, specs=specs,
            deps=deps or {}, scripts=scripts, config=dict(self.config, **(config or {})),
            want_agent=want_agent, legacy=legacy, python_exe=sys.executable,
            quiesce_timeout=15,
        )
        return self.shell(command)

    def fake_driver(self, tmp_path, cards, calls=None):
        """Put an `nvidia-smi` on the agent's PATH that reports `cards`:
        {index: (total MiB, used MiB)}, with no compute processes. Each call
        adds a line to `calls`, when given."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        rows = "\n".join(f"{index}, GPU-{index}, {total}, {used}, {total - used}"
                         for index, (total, used) in sorted(cards.items()))
        smi = bin_dir / "nvidia-smi"
        smi.write_text("#!/bin/sh\n" + (f"echo called >> '{calls}'\n" if calls else "")
                       + "case \"$*\" in *query-gpu*) cat <<'EOF'\n"
                       + rows + "\nEOF\n;; esac\n")
        smi.chmod(0o755)
        self.env["PATH"] = f"{bin_dir}{os.pathsep}{self.env.get('PATH', '')}"

    def fake_cron(self, tmp_path, existing=None):
        """Put a `crontab` on the agent's PATH that keeps the table in a file;
        returns that file. `existing` lines are already in it."""
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir(exist_ok=True)
        table = tmp_path / "crontab.txt"
        if existing is not None:
            table.write_text("".join(line + "\n" for line in existing))
        cron = bin_dir / "crontab"
        cron.write_text(
            "#!/bin/sh\n"
            f"f={table}\n"
            'case "$1" in\n'
            '  -l) [ -f "$f" ] && { cat "$f"; exit 0; }; echo "no crontab for tester" >&2; exit 1 ;;\n'
            '  -r) rm -f "$f"; exit 0 ;;\n'
            '  -) cat > "$f"; exit 0 ;;\n'
            "esac\nexit 2\n")
        cron.chmod(0o755)
        self.env["PATH"] = f"{bin_dir}{os.pathsep}{self.env.get('PATH', '')}"
        self.config["watchdog"] = "auto"
        return table

    def agent_running(self):
        pid = (self.spool / "agent.pid").read_text().strip() if (self.spool / "agent.pid").exists() else ""
        if not pid.isdigit():
            return False
        try:
            os.kill(int(pid), 0)
        except OSError:
            return False
        return True

    def kill_agent(self):
        """Kill this spool's supervisor and agent, as a logout sweep would,
        leaving the jobs - each in a session of its own - alone."""
        listing = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True,
                                 text=True).stdout
        for line in listing.splitlines():
            pid, _, command = line.strip().partition(" ")
            if str(self.spool) in command and ("supervisor.sh" in command or "agent.py" in command):
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except OSError:
                    pass

    def shell(self, command, timeout=60):
        result = subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True,
                                env=self.env, timeout=timeout)
        result.report = node_agent.parse_sync(result.stdout)
        result.state = node_agent.parse_state(result.stdout)
        return result

    def state(self):
        try:
            return json.loads((self.spool / "state.json").read_text())
        except (OSError, ValueError):
            return {}

    def log(self):
        try:
            return (self.spool / "agent.log").read_text()
        except OSError:
            return ""

    def processes(self):
        """Pids of this spool's supervisor and agent."""
        out = subprocess.run(["ps", "-ww", "-eo", "pid=,args="], capture_output=True,
                             text=True).stdout
        return [int(line.split(None, 1)[0]) for line in out.splitlines()
                if str(self.spool) in line and ("agent.py" in line or "supervisor.sh" in line)]

    def run_dir(self, job_id):
        return self.jobs / str(job_id)

    def exit_code(self, job_id):
        try:
            return int((self.run_dir(job_id) / "exit_code").read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return None


def wait_for(predicate, timeout=20, message="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {message}")


@pytest.fixture
def node(tmp_path):
    machine = Node(tmp_path)
    yield machine
    if machine.spool.exists():
        (machine.spool / "stop").touch()
    for pid in machine.processes():
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


# --- lanes ---------------------------------------------------------------------

def test_a_lane_runs_strictly_in_order_and_the_agent_leaves_nothing_behind(node, tmp_path):
    """Sequence numbers are the order, not the order the specs arrive in."""
    order = tmp_path / "order.txt"
    items = [node.spec(job_id, f"echo {job_id} >> {order}", seq=seq)
             for job_id, seq in ((7, 3000), (8, 1000), (9, 2000))]
    result = node.sync(items)
    assert result.returncode == 0, result.stderr
    assert result.report["kept"] == ["7-1", "8-1", "9-1"]
    wait_for(lambda: all(node.exit_code(job) == 0 for job in (7, 8, 9)), message="three jobs")
    assert order.read_text().split() == ["8", "9", "7"]
    # Nothing it could start: it exits, and so does its supervisor.
    wait_for(lambda: not node.processes(), message="the agent to exit when idle")
    assert not (node.spool / "agent.pid").exists()
    assert [entry["job_id"] for entry in node.state()["finished"]] == [8, 9, 7]


def test_a_failing_job_does_not_stop_the_lane(node):
    result = node.sync([node.spec(1, "exit 3"), node.spec(2, "echo fine")])
    assert result.returncode == 0, result.stderr
    wait_for(lambda: node.exit_code(2) == 0)
    assert node.exit_code(1) == 3


def test_a_replayed_sync_never_runs_a_claimed_attempt_again(node, tmp_path):
    counter = tmp_path / "count"
    item = node.spec(1, f"echo run >> {counter}")
    node.sync([item])
    wait_for(lambda: node.exit_code(1) == 0)
    again = node.sync([item])
    assert again.report["claimed"] == [{"job_id": 1, "attempt": 1,
                                        "run_dir": str(node.run_dir(1))}]
    assert again.report["kept"] == []
    time.sleep(0.5)
    assert counter.read_text().split() == ["run"]


def test_a_withdrawn_spec_never_runs(node):
    paused = {"lanes": {LANE: {"gpu_ids": [0], "concurrency": 1, "paused": True}}}
    node.sync([node.spec(1, "echo ran")], config=paused)
    wait_for(lambda: node.state().get("queued") == [1], message="the agent to see the spec")
    node.sync([node.spec(2, "echo second")])  # job 1 withdrawn, lane resumed
    wait_for(lambda: node.exit_code(2) == 0)
    assert not node.run_dir(1).exists()


def test_scripts_travel_once_and_a_missing_one_is_asked_for(node):
    item = node.spec(1, "echo ran")
    paused = {"lanes": {LANE: {"gpu_ids": [0], "concurrency": 1, "paused": True}}}
    first = node.sync([item], config=paused, want_agent=False)
    assert first.report["missing"] == []
    # The node already holds the script: the spec alone is enough.
    second = node.sync([item], config=paused, want_agent=False, send_scripts=False)
    assert second.report == {"claimed": [], "kept": ["1-1"], "missing": [], "migrated": [],
                             "taken": [], "idle": False}
    # A changed command means a changed digest, and that script is not there yet.
    changed = node.spec(1, "echo changed")
    third = node.sync([changed], config=paused, want_agent=False, send_scripts=False)
    assert third.report["missing"] == ["1-1"]


def test_the_agent_waits_for_a_script_it_does_not_have(node):
    item = node.spec(1, "echo ran")
    node.sync([item], want_agent=False)
    (node.spool / "scripts" / "1-1.sh").write_text("echo tampered\n")
    node.sync([item], send_scripts=False)
    wait_for(lambda: node.state().get("waiting", {}).get("1") ==
             "waits for its script from the queue host")
    assert not node.run_dir(1).exists()
    node.sync([item])
    wait_for(lambda: node.exit_code(1) == 0)


def test_a_spool_stays_with_the_queue_that_synced_into_it(node):
    node.sync([], want_agent=False)
    config = json.loads((node.spool / "config.json").read_text())
    config["queue_id"] = "aaaaaaaaaaaa"
    (node.spool / "config.json").write_text(json.dumps(config))
    refused = node.sync([node.spec(1, "echo ran")])
    assert refused.returncode != 0
    assert "belongs to queue aaaaaaaaaaaa" in refused.stderr


def test_another_queues_run_directory_is_never_used_or_adopted(node, tmp_path):
    """Two flat queues can name the same directory; the one already in it wins."""
    foreign = node.run_dir(1)
    foreign.mkdir(parents=True)
    (foreign / "run.sh").write_text("sleep 30\n")
    theirs = subprocess.Popen(["bash", str(foreign / "run.sh")])
    try:
        (foreign / "pid").write_text(str(theirs.pid))
        (foreign / "job.json").write_text(records.manifest_text(
            {"format": 1, "owner": "0123456789ab/1/1/-"}) + "\n")
        result = node.sync([node.spec(1, "echo mine"), node.spec(2, "echo next")])
        # Taken already, so never staged; the controller fails job 1 when its
        # probe reads the manifest.
        assert [entry["job_id"] for entry in result.report["claimed"]] == [1]
        wait_for(lambda: node.exit_code(2) == 0)
        wait_for(lambda: node.state()["current"] == [], message="job 2 to be reaped")
        assert (foreign / "run.sh").read_text() == "sleep 30\n"
    finally:
        theirs.kill()
        theirs.wait()
    # A directory with nothing but another queue's manifest is skipped too.
    other = node.run_dir(3)
    other.mkdir()
    (other / "job.json").write_text(records.manifest_text(
        {"format": 1, "owner": "0123456789ab/3/1/-"}) + "\n")
    node.sync([node.spec(3, "echo mine"), node.spec(4, "echo next")])
    wait_for(lambda: node.exit_code(4) == 0)
    assert "job 3 not started" in node.log()
    assert sorted(os.listdir(other)) == ["job.json"]


# --- dependencies on the same node ------------------------------------------------

def _start_outside_the_agent(node, job_id, command):
    """A job the controller launched itself on this node, e.g. a CPU job."""
    spec, script = node.spec(job_id, command, lane=None)
    run_dir = node.run_dir(job_id)
    run_dir.mkdir(parents=True)
    (run_dir / "run.sh").write_text(script)
    process = subprocess.Popen(["bash", str(run_dir / "run.sh")], start_new_session=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_for(lambda: (run_dir / "pid").exists())
    return spec, process


def _local(spec):
    return {"local": True, "run_dir": spec["run_dir"], "owner": spec["owner"]}


@pytest.mark.parametrize("upstream_exit,ran", [(0, True), (1, False)])
def test_a_job_waits_for_a_job_on_the_same_node_without_the_controller(
        node, tmp_path, upstream_exit, ran):
    """The case that kept a laptop awake: C copies a checkpoint on node A and
    Y waits `--after` C on A's lane. Y starts as soon as C has finished well;
    if C failed, Y is held where it stands and the lane does not move past it."""
    gate = tmp_path / "gate"
    c_spec, process = _start_outside_the_agent(
        node, 50, f"while [ ! -f {gate} ]; do sleep 0.05; done; exit {upstream_exit}")
    y = node.spec(51, "echo Y", depends_on=[50])
    z = node.spec(52, "echo Z")
    result = node.sync([y, z], deps={"50": _local(c_spec)})
    assert result.returncode == 0, result.stderr
    wait_for(lambda: node.state().get("waiting", {}).get("51") == "waits for job 50")
    assert not node.run_dir(51).exists() and not node.run_dir(52).exists()

    gate.touch()
    process.wait(timeout=10)
    if ran:
        wait_for(lambda: node.exit_code(52) == 0)
        assert node.exit_code(51) == 0
    else:
        wait_for(lambda: node.state().get("held", {}).get("51") ==
                 "dependency 50 ended as failed")
        time.sleep(0.3)
        assert not node.run_dir(51).exists() and not node.run_dir(52).exists()


def test_after_any_advances_on_any_outcome(node):
    c_spec, process = _start_outside_the_agent(node, 50, "exit 4")
    process.wait(timeout=10)
    node.sync([node.spec(51, "echo Y", depends_any=[50])], deps={"50": _local(c_spec)})
    wait_for(lambda: node.exit_code(51) == 0)


def test_a_chain_inside_one_lane_runs_end_to_end(node):
    a = node.spec(1, "echo a")
    b = node.spec(2, "echo b", depends_on=[1])
    c = node.spec(3, "echo c", depends_on=[2])
    node.sync([a, b, c], deps={"1": _local(a[0]), "2": _local(b[0])})
    wait_for(lambda: node.exit_code(3) == 0)


def test_a_dependency_elsewhere_waits_for_the_controller(node):
    node.sync([node.spec(1, "echo ran", depends_on=[9])],
              deps={"9": {"local": False, "terminal": False, "state": "running"}})
    wait_for(lambda: node.state().get("waiting", {}).get("1") ==
             "waits for job 9, which this node cannot see")
    # Nothing it can do without the queue host: it exits instead of polling.
    wait_for(lambda: not node.processes(), message="the agent to exit")
    assert not node.run_dir(1).exists()
    node.sync([node.spec(1, "echo ran", depends_on=[9])],
              deps={"9": {"local": False, "terminal": True, "state": "completed"}})
    wait_for(lambda: node.exit_code(1) == 0)


def test_a_held_head_blocks_its_lane(node):
    node.sync([node.spec(1, "echo one", held="dependency 9 ended as failed"),
               node.spec(2, "echo two")])
    wait_for(lambda: node.state().get("held", {}).get("1") == "dependency 9 ended as failed")
    time.sleep(0.3)
    assert not node.run_dir(2).exists()
    assert node.log().count("job 1 held: dependency 9 ended as failed") == 1


def test_an_attempt_sealed_by_a_cancel_is_never_started(node, tmp_path):
    """A cancel that reached the node before the withdrawal did."""
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done"),
               node.spec(2, "echo two"), node.spec(3, "echo three")])
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    node.run_dir(2).mkdir(parents=True)
    (node.run_dir(2) / "cancelled").touch()
    gate.touch()
    wait_for(lambda: node.exit_code(3) == 0)
    assert not (node.run_dir(2) / "run.sh").exists()
    assert "job 2 not started: it was cancelled" in node.log()


# --- jobs outside any lane -------------------------------------------------------------

@pytest.mark.parametrize("placement, card", [("spread", 1), ("pack", 0)])
def test_the_agent_chooses_the_cards_of_a_job_that_names_none(node, tmp_path, placement, card):
    node.fake_driver(tmp_path, {0: (24000, 4000), 1: (80000, 10000), 2: (24000, 23000)})
    reservation = ledger_mod.build_entry(
        queue_id=QID, queue_host="laptop", owner="o", job_id=1, attempt=1, run_dir="",
        gpu_ids=[], vram_mb=16000, mode="shared", kind="node")
    node.sync([node.spec(1, 'echo "$CUDA_VISIBLE_DEVICES"', lane=None, gpus=1, vram_mb=16000,
                         gpu_mode="shared", gpu_choices=[0, 1, 2], reservation=reservation)],
              config={"placement": placement})
    wait_for(lambda: node.exit_code(1) == 0)
    assert (node.run_dir(1) / "stdout.log").read_text().strip() == str(card)
    assert json.loads((node.run_dir(1) / "job.json").read_text())["gpu_ids"] == [card]
    wait_for(lambda: [(entry["job_id"], entry["gpu_ids"])
                      for entry in node.state().get("finished", [])] == [(1, [card])])


def test_no_card_that_fits_keeps_the_job_waiting(node, tmp_path):
    node.fake_driver(tmp_path, {0: (24000, 20000)})
    node.sync([node.spec(1, "true", lane=None, gpus=1, vram_mb=8000, gpu_mode="shared",
                         gpu_choices=[0])])
    wait_for(lambda: "1" in node.state().get("waiting", {}))
    assert "0 of the 1 GPUs it may use can take it" in node.state()["waiting"]["1"]
    assert not node.run_dir(1).exists()


def test_cpu_jobs_wait_for_a_slot_highest_priority_first(node, tmp_path):
    """One slot here: the queue host runs a CPU job of its own on the node."""
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done", lane=None),
               node.spec(2, "echo newer", lane=None),
               node.spec(3, "echo urgent", lane=None, priority=5)],
              config={"max_cpu_jobs_per_node": 2, "cpu_runs": ["/elsewhere/launched/by/the/host"]})
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    assert "all 2 CPU slots of this node are taken" in node.state()["waiting"]["2"]
    gate.touch()
    wait_for(lambda: node.exit_code(2) == 0)
    started = [line.split()[2] for line in node.log().splitlines() if " started as pid " in line]
    assert started == ["3", "1", "2"]


def test_a_cpu_job_the_agent_runs_itself_is_counted_once(node, tmp_path):
    """The queue host lists every CPU job of its queue running here; the
    agent's own among them are not counted a second time."""
    gate = tmp_path / "gate"
    first = node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done", lane=None)
    node.sync([first], config={"max_cpu_jobs_per_node": 2})
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    node.sync([node.spec(2, "echo two", lane=None)],
              config={"max_cpu_jobs_per_node": 2, "cpu_runs": [first[0]["run_dir"]]})
    wait_for(lambda: node.exit_code(2) == 0, message="the second slot to be used")
    gate.touch()


def test_a_poll_asks_the_driver_once_however_many_jobs_wait(node, tmp_path):
    calls = tmp_path / "nvidia-smi-calls"
    node.fake_driver(tmp_path, {0: (24000, 0)}, calls=calls)
    node.sync([node.spec(n, "true", lane=None, gpus=1, gpu_ids=[0], vram_mb=30000,
                         gpu_mode="shared") for n in range(1, 11)],
              config={"interval": 0.3})
    wait_for(lambda: len(node.state().get("waiting", {})) == 10)

    def count():
        return len(calls.read_text().splitlines()) if calls.exists() else 0

    seen, start = [], None
    deadline = time.time() + 30
    while len(seen) < 4 and time.time() < deadline:
        at = node.state().get("at")
        if at not in seen:
            seen.append(at)
            if start is None:
                start = count()
        time.sleep(0.02)
    assert len(seen) == 4
    # Three polls, ten waiting jobs: one snapshot (two calls) each, not twenty.
    assert count() - start <= 2 * 4


def test_a_card_is_not_given_twice_when_the_node_ledger_cannot_be_used(node, tmp_path):
    node.fake_driver(tmp_path, {0: (24000, 0)})
    (node.home / ".nvidb").mkdir()
    (node.home / ".nvidb" / "ledger").write_text("a file where the ledger would be\n")
    gate = tmp_path / "gate"
    hold = f"while [ ! -f {gate} ]; do sleep 0.05; done"
    node.sync([node.spec(n, hold, lane=None, gpus=1, gpu_ids=[0], vram_mb=15000,
                         gpu_mode="shared") for n in (1, 2)])
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    wait_for(lambda: "GPU 0 has" in node.state().get("waiting", {}).get("2", ""))
    assert not node.run_dir(2).exists()
    gate.touch()
    wait_for(lambda: node.exit_code(2) == 0)


def test_a_command_with_carriage_returns_runs(node):
    """Pasted from a Windows editor: the script reaches the node byte for byte."""
    node.sync([node.spec(1, "echo pasted\r # from windows\r")])
    wait_for(lambda: node.exit_code(1) == 0, message="the job to run")
    assert "waits for its script" not in json.dumps(node.state().get("waiting", {}))


def test_an_agent_that_left_idle_is_started_again_only_for_something_new(node):
    """A held job is all it has: the queue host's every pass must not start
    an agent just to find that again."""
    held = node.spec(1, "echo one", held="dependency 9 ended as failed")
    node.sync([held])
    wait_for(lambda: "exiting" in node.log(), message="the agent to exit when idle")
    wait_for(lambda: not node.agent_running(), message="the agent to be gone")
    ups = node.log().count("node agent up")
    again = node.sync([node.spec(1, "echo one", held="dependency 9 ended as failed")])
    assert again.report["idle"] is True
    time.sleep(0.5)
    assert node.log().count("node agent up") == ups and not node.agent_running()
    released = node.sync([node.spec(1, "echo one")])
    assert released.report["idle"] is False
    wait_for(lambda: node.exit_code(1) == 0, message="the released job to run")


# --- staying alive, and handing over -------------------------------------------------

def test_cron_watches_over_the_agent_while_there_is_work(node, tmp_path):
    table = node.fake_cron(tmp_path, existing=["0 3 * * * backup.sh"])
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done")])
    wait_for(lambda: node.state().get("watchdog") == "installed")
    lines = table.read_text().splitlines()
    assert lines[0] == "0 3 * * * backup.sh"
    assert len(lines) == 2 and f"{node.spool}/ensure.sh" in lines[1]
    assert lines[1].endswith(f"# nvidb-watchdog:{QID}:{node.spool.name}")
    gate.touch()
    wait_for(lambda: "exiting" in node.log(), message="the agent to exit when idle")
    assert table.read_text().splitlines() == ["0 3 * * * backup.sh"]


def test_a_user_without_a_crontab_is_left_without_one(node, tmp_path):
    table = node.fake_cron(tmp_path)
    node.sync([node.spec(1, "true")])
    wait_for(lambda: table.exists(), message="the watchdog to be installed")
    wait_for(lambda: "exiting" in node.log(), message="the agent to exit when idle")
    assert not table.exists()


def test_no_watchdog_when_switched_off(node, tmp_path):
    table = node.fake_cron(tmp_path)
    node.config["watchdog"] = "none"
    node.sync([node.spec(1, "true")])
    wait_for(lambda: node.exit_code(1) == 0)
    assert node.state().get("watchdog") == "off" and not table.exists()


def test_a_stop_takes_the_watchdog_off_cron(node, tmp_path):
    table = node.fake_cron(tmp_path, existing=["0 3 * * * backup.sh"])
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done")])
    wait_for(lambda: node.state().get("watchdog") == "installed")
    node.kill_agent()  # no agent left to clean up after itself
    stop = node.shell(node_agent.build_stop_command(
        node_name="test", spool_root=str(node.spool_root), queue_id=QID))
    assert stop.returncode == 0, stop.stderr
    assert table.read_text().splitlines() == ["0 3 * * * backup.sh"]
    gate.touch()


def test_the_watchdog_starts_an_agent_a_logout_swept_away(node, tmp_path):
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done"),
               node.spec(2, "echo after")])
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    first = node.state()["pid"]
    node.kill_agent()
    # What cron runs every minute.
    assert node.shell(f"/bin/sh {node.spool}/ensure.sh").returncode == 0
    wait_for(lambda: node.state().get("pid") not in (None, first), timeout=30)
    gate.touch()
    wait_for(lambda: node.exit_code(2) == 0)


def test_a_job_ending_wakes_an_agent_that_died_while_it_ran(node, tmp_path):
    """No cron: the job's own EXIT trap starts the agent again."""
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done"),
               node.spec(2, "echo after")])
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    node.kill_agent()
    time.sleep(0.3)
    assert node.exit_code(2) is None
    gate.touch()
    wait_for(lambda: node.exit_code(2) == 0, timeout=30,
             message="the woken agent to start the next job")
    assert node.log().count("adopted job 1") + node.log().count("job 1 finished") >= 1


def test_a_killed_agent_is_restarted_and_adopts_the_running_job(node, tmp_path):
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done"),
               node.spec(2, "echo after")])
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    assert node.state()["queued"] == [2]  # what it holds and has not started
    first = node.state()["pid"]
    os.kill(first, signal.SIGKILL)
    wait_for(lambda: node.state().get("pid") not in (None, first), timeout=30,
             message="the supervisor to restart the agent")
    assert "adopted job 1" in node.log()
    assert [entry["job_id"] for entry in node.state()["current"]] == [1]
    assert not node.run_dir(2).exists()  # still behind job 1 in the lane
    gate.touch()
    wait_for(lambda: node.exit_code(2) == 0)


def test_a_new_version_takes_over_without_touching_the_running_job(node, tmp_path):
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done")])
    wait_for(lambda: node.state().get("current"))
    first = node.state()["pid"]
    job_pid = node.state()["current"][0]["pid"]
    (node.spool / "agent.version").write_text("newer\n")
    wait_for(lambda: node.state().get("pid") not in (None, first) and
             node.state().get("version") == "newer", message="the handover")
    assert node.state()["current"][0]["pid"] == job_pid
    gate.touch()
    wait_for(lambda: node.exit_code(1) == 0)


def test_the_agent_enforces_a_time_limit_on_its_own(node):
    node.sync([node.spec(1, "sleep 30", max_runtime_s=1), node.spec(2, "echo next")])
    wait_for(lambda: node.exit_code(2) == 0, timeout=30)
    assert (node.run_dir(1) / "timeout").exists()
    assert node.exit_code(1) == 143


def test_ensure_starts_an_agent_only_when_there_is_work(node):
    node.sync([], want_agent=False)
    ensure = f"/bin/sh {node.spool}/ensure.sh"
    assert node.shell(ensure).returncode == 0
    time.sleep(0.3)
    assert node.processes() == []
    node.sync([node.spec(1, "sleep 1")], want_agent=False)
    node.shell(ensure)
    node.shell(ensure)
    wait_for(lambda: node.state().get("current"))

    def agents():
        return [pid for pid in node.processes()
                if "agent.py" in subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)],
                                                capture_output=True, text=True).stdout]

    # Two ensures may both start one; the second finds the spool taken and leaves.
    wait_for(lambda: len(agents()) == 1, message="a single agent")
    time.sleep(0.3)
    assert len(agents()) == 1


def test_stop_soft_and_hard(node, tmp_path):
    gate = tmp_path / "gate"
    node.sync([node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done"),
               node.spec(2, "echo two")])
    wait_for(lambda: node.state().get("current"))
    stop = node_agent.build_stop_command(node_name="test", spool_root=str(node.spool_root),
                                         hard=True)
    assert node_agent.STOP_MARKER in node.shell(stop).stdout
    wait_for(lambda: not node.processes(), message="a hard stop")
    job_pid = int((node.run_dir(1) / "pid").read_text())
    os.kill(job_pid, 0)  # the job itself keeps running
    gate.touch()
    wait_for(lambda: node.exit_code(1) == 0)
    time.sleep(0.3)
    assert not node.run_dir(2).exists()
    node.sync([node.spec(2, "echo two")])  # the next sync with work starts it again
    wait_for(lambda: node.exit_code(2) == 0)


# --- the ledger ------------------------------------------------------------------------

def test_a_gpu_job_waits_while_another_reservation_holds_its_card(node, tmp_path):
    theirs = tmp_path / "theirs"
    theirs.mkdir()
    (theirs / "run.sh").write_text("sleep 30\n")
    other = subprocess.Popen(["bash", str(theirs / "run.sh")])
    try:
        (theirs / "pid").write_text(str(other.pid))
        entry = ledger_mod.build_entry(
            queue_id="0123456789ab", queue_host="lab9", owner="x", job_id=4, attempt=1,
            run_dir=str(theirs), gpu_ids=[0], vram_mb=0, mode="exclusive", kind="pool")
        node.shell(ledger_mod.claim_command(entry, []))
        reservation = ledger_mod.build_entry(
            queue_id=QID, queue_host="laptop", owner="mine", job_id=1, attempt=1,
            run_dir="", gpu_ids=[], vram_mb=1024, mode="shared", kind="lane")
        node.sync([node.spec(1, "echo ran", gpus=1, gpu_ids=[0], vram_mb=1024,
                             gpu_mode="shared", reservation=reservation)])
        wait_for(lambda: node.state().get("waiting", {}).get("1") ==
                 "GPU 0 is reserved by lab9:4")
        assert not node.run_dir(1).exists()
    finally:
        other.kill()
        other.wait()
    (theirs / "exit_code").write_text("137 1")
    if node_has_nvidia_smi():
        wait_for(lambda: node.exit_code(1) == 0)
        recorded = json.loads((node.home / ".nvidb" / "ledger" / f"{QID}-1-1.json").read_text())
        assert recorded["gpu_ids"] == [0] and recorded["run_dir"] == str(node.run_dir(1))
    else:
        # Unknown is not free: with no driver to ask, a shared GPU job waits.
        wait_for(lambda: node.state().get("waiting", {}).get("1") == "GPU memory cannot be read")


def node_has_nvidia_smi():
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# --- taking over a lane runner from before node agents -----------------------------------

def _legacy_lane(node, tmp_path, specs):
    """A lane runner as an older controller left it: its spool, its runner."""
    import base64

    root = node.home / ".nvidb" / "lanes"
    lane_dir = root / runner_agent.lane_slug(LANE)
    (lane_dir / "queue").mkdir(parents=True)
    (lane_dir / "claimed").mkdir()
    (lane_dir / "lane.json").write_text(json.dumps({"queue_id": QID, "concurrency": 1}))
    for spec, script in specs:
        legacy = dict(spec, script_b64=base64.b64encode(script.encode()).decode())
        (lane_dir / "queue" / f"{spec['seq']:012d}-{spec['job_id']}.json").write_text(
            json.dumps(legacy))
    runner = lane_dir / "runner.py"
    runner.write_text(runner_agent.RUNNER_SCRIPT)
    process = subprocess.Popen(
        [sys.executable, "-u", str(runner), str(lane_dir), LANE, runner_agent.runner_marker(LANE),
         "old", "0.05", "60"], env=node.env, stdout=subprocess.DEVNULL,
        stderr=open(tmp_path / "runner.log", "w"))
    (lane_dir / "runner.pid").write_text(f"{process.pid}\n")
    return lane_dir, process


def test_a_sync_takes_over_a_lane_runner_without_interrupting_its_job(node, tmp_path):
    gate = tmp_path / "gate"
    first = node.spec(1, f"while [ ! -f {gate} ]; do sleep 0.05; done")
    lane_dir, runner = _legacy_lane(node, tmp_path, [first])
    wait_for(lambda: (node.run_dir(1) / "pid").exists(), message="the old runner's job")
    job_pid = int((node.run_dir(1) / "pid").read_text())

    second = node.spec(2, "echo two")
    legacy = node_agent.legacy_lanes([LANE], ".nvidb/lanes")
    result = node.sync([first, second], legacy=legacy)
    assert result.returncode == 0, result.stderr
    assert result.report["migrated"] == [LANE]
    assert result.report["claimed"][0]["job_id"] == 1  # never staged again
    assert runner.wait(timeout=10) is not None  # the old runner is gone
    os.kill(job_pid, 0)  # its job is not
    wait_for(lambda: [entry["job_id"] for entry in node.state().get("current", [])] == [1])
    time.sleep(0.3)
    assert not node.run_dir(2).exists()  # the lane still runs one job at a time
    gate.touch()
    wait_for(lambda: node.exit_code(2) == 0)

    # An older controller still running can no longer stage into that spool.
    old = runner_agent.build_sync_command(
        lane_name=LANE, spool_root=".nvidb/lanes", specs=[], want_runner=True,
        lane_config={"queue_id": QID})
    refused = node.shell(old)
    assert refused.returncode != 0
    old_withdraw = runner_agent.build_sync_command(
        lane_name=LANE, spool_root=".nvidb/lanes", specs=[], want_runner=True)
    assert node.shell(old_withdraw).returncode != 0
    assert not (lane_dir / "runner.version").exists()  # no runner was installed again
    # A second sync leaves the migrated spool alone.
    assert node.sync([], legacy=legacy).report["migrated"] == []


def test_another_queues_lane_runner_is_left_alone(node, tmp_path):
    lane_dir, runner = _legacy_lane(node, tmp_path, [])
    try:
        (lane_dir / "lane.json").write_text(json.dumps({"queue_id": "0123456789ab"}))
        result = node.sync([], legacy=node_agent.legacy_lanes([LANE], ".nvidb/lanes"))
        assert result.report["migrated"] == []
        assert runner.poll() is None
        assert (lane_dir / "queue").is_dir()
    finally:
        runner.kill()
        runner.wait()
