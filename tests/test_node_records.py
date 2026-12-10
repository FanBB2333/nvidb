"""The records a node keeps about its own jobs, and the view that reads them.

Every job a queue launches leaves a manifest beside its run.sh, so the node
can say what ran on it without any queue's database: `nvidb job ls --here`.
Jobs from before manifests are still listed, from what their files say.
"""
import json
import os
import subprocess
import sys
import time

import pytest

from fake_cluster import FakeCluster, FakeGpu, FakeNode, make_scheduler
from nvidb.sched import cli as sched_cli
from nvidb.sched import db as dbm
from nvidb.sched import records
from nvidb.sched.executor import JobExecutor, build_run_script
from nvidb.sched.model import Job
from nvidb.sched.transport import LocalTransport


def _job(**fields):
    base = dict(id=7, name="train", command="python train.py", state="pending",
                created_at="2026-11-16T01:02:03+00:00", notes="first try",
                submitter="me@laptop", gpus=1, vram_mb=2048)
    base.update(fields)
    return Job(**base)


def _manifest(queue_id="abc123def456", **job_fields):
    job = _job(**job_fields)
    return records.build_manifest(job, queue_id=queue_id, node="lab1", gpu_ids=[1],
                                  attempt=1, allocation_mode="exclusive")


def _wait_finished(run_dir, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(os.path.join(run_dir, "exit_code")):
            # The wrapper may still be inside its EXIT trap; give it a beat.
            time.sleep(0.2)
            return
        time.sleep(0.05)
    pytest.fail(f"{run_dir} never finished")


# --- writing ------------------------------------------------------------------

def test_the_manifest_names_the_queue_the_job_and_its_request():
    manifest = _manifest()
    assert manifest["queue_id"] == "abc123def456"
    assert manifest["queue_host"] == records.host_label()
    assert manifest["owner"] == "abc123def456/7/1/2026-11-16T01:02:03+00:00"
    assert manifest["job_id"] == 7 and manifest["attempt"] == 1
    assert manifest["notes"] == "first try" and manifest["submitter"] == "me@laptop"
    assert manifest["gpu_ids"] == [1] and manifest["vram_mb"] == 2048
    # The command lives in run.sh; storing it twice would double every launch.
    assert "command" not in manifest
    assert "\n" not in records.manifest_text(manifest)


def test_run_sh_writes_the_manifest_beside_itself(tmp_path):
    executor = JobExecutor(LocalTransport("here"), job_root=str(tmp_path / "jobs"))
    manifest = _manifest(notes="it's \"quoted\" and 中文")
    launched = executor.launch(job_id=7, job_name="train", command="echo hi",
                               node_name="here", manifest=manifest)
    _wait_finished(launched.run_dir)
    with open(os.path.join(launched.run_dir, "job.json")) as handle:
        assert json.load(handle) == manifest


def test_a_launch_without_a_manifest_writes_none(tmp_path):
    script = build_run_script(job_id=1, job_name="x", command="true", run_dir="/tmp/x",
                              workdir=None)
    assert "job.json" not in script


# --- reading ------------------------------------------------------------------

@pytest.fixture
def root(tmp_path):
    return str(tmp_path / "jobs")


def _finished_dir(root, name, *, exit_code=0, manifest=None, command="echo done",
                  job_name="old-job", node="lab1", gpus="0", markers=()):
    """A job directory as a wrapper leaves it, without running anything."""
    run_dir = os.path.join(root, name)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "run.sh"), "w") as handle:
        handle.write(build_run_script(
            job_id=int(name.split("-")[0]) if name[0].isdigit() else 0,
            job_name=job_name, command=command, run_dir=run_dir, workdir="~/project",
            gpu_ids=[int(g) for g in gpus.split(",") if g], node_name=node,
            manifest=manifest,
        ))
    if manifest is not None:
        with open(os.path.join(run_dir, "job.json"), "w") as handle:
            handle.write(records.manifest_text(manifest))
    with open(os.path.join(run_dir, "pid"), "w") as handle:
        handle.write("999999\n")
    with open(os.path.join(run_dir, "started"), "w") as handle:
        handle.write("1700000000\n")
    with open(os.path.join(run_dir, "exit_code"), "w") as handle:
        handle.write(f"{exit_code} 1700000100")
    for marker in markers:
        open(os.path.join(run_dir, marker), "w").close()
    return run_dir


def test_a_job_from_before_manifests_is_described_by_its_files(root):
    _finished_dir(root, "12", job_name="legacy run", node="lab3", gpus="0,1",
                  command="python a.py\npython b.py")
    [record] = records.scan(root)
    assert record.partial and record.queue_label == "?"
    assert (record.job_id, record.attempt, record.state, record.exit_code) == (12, 1, "completed", 0)
    assert record.name == "legacy run" and record.node == "lab3"
    assert record.gpu_ids == [0, 1] and record.workdir == "~/project"
    assert record.command == "python a.py\npython b.py"
    assert record.started_at == "2023-11-14T22:13:20+00:00"
    assert record.finished_at == "2023-11-14T22:15:00+00:00"


def test_outcome_markers_decide_the_state(root):
    _finished_dir(root, "1", exit_code=0)
    _finished_dir(root, "2", exit_code=3)
    _finished_dir(root, "3", exit_code=143, markers=("timeout",))
    _finished_dir(root, "4", exit_code=125, markers=("cancelled",))
    states = {record.job_id: record.state for record in records.scan(root)}
    assert states == {1: "completed", 2: "failed", 3: "timeout", 4: "cancelled"}


def test_attempts_and_queue_directories_are_all_found(root):
    _finished_dir(root, "5")
    _finished_dir(root, "5-attempt-2", exit_code=1)
    os.makedirs(os.path.join(root, "q-abc123def456"))
    _finished_dir(os.path.join(root, "q-abc123def456"), "5", manifest=_manifest(id=5))
    # Anything else under the root is somebody else's business.
    os.makedirs(os.path.join(root, "scratch"))
    found = sorted((record.job_id, record.attempt, record.queue_id or "")
                   for record in records.scan(root))
    assert found == [(5, 1, ""), (5, 1, "abc123def456"), (5, 2, "")]


def test_a_running_job_is_running_and_a_vanished_one_is_lost(root):
    executor = JobExecutor(LocalTransport("here"), job_root=root)
    launched = executor.launch(job_id=20, job_name="sleeper", command="sleep 30",
                               node_name="here", manifest=_manifest(id=20))
    try:
        vanished = os.path.join(root, "21")
        os.makedirs(vanished)
        with open(os.path.join(vanished, "pid"), "w") as handle:
            handle.write("999999\n")  # no such process, and no exit code
        states = {record.job_id: record.state for record in records.scan(root)}
        assert states == {20: "running", 21: "lost"}
    finally:
        executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)


def test_a_pid_that_now_runs_something_else_is_not_the_job(root):
    run_dir = os.path.join(root, "30")
    os.makedirs(run_dir)
    # This test's own process is alive, but it is not running that run.sh.
    with open(os.path.join(run_dir, "pid"), "w") as handle:
        handle.write(f"{os.getpid()}\n")
    [record] = records.scan(root)
    assert record.state == "lost"


def test_a_manifest_from_a_newer_format_is_still_read(root):
    manifest = dict(_manifest(), format=99, something_new={"x": 1})
    _finished_dir(root, "7", manifest=manifest)
    [record] = records.scan(root)
    assert record.queue_id == "abc123def456" and not record.partial


# --- the CLI ------------------------------------------------------------------

@pytest.fixture
def parser():
    root_parser = sched_cli.ArgumentParser(prog="nvidb")
    sched_cli.register_parsers(root_parser.add_subparsers(dest="command"))
    return root_parser


@pytest.fixture
def no_queue(monkeypatch):
    """`--here` must work with no queue at all: opening one is a failure."""
    def refuse(*args, **kwargs):
        raise AssertionError("the node-local view opened a queue database")
    monkeypatch.setattr(dbm, "open_db", refuse)


def _two_queues(root):
    _finished_dir(root, "3", job_name="from the laptop")
    os.makedirs(os.path.join(root, "q-aaaaaaaaaaaa"))
    _finished_dir(os.path.join(root, "q-aaaaaaaaaaaa"), "3",
                  manifest=_manifest(queue_id="aaaaaaaaaaaa", id=3, name="from the node"))


def test_job_ls_here_lists_every_queue_without_a_database(parser, root, no_queue, capsys):
    _two_queues(root)
    assert sched_cli.dispatch(parser.parse_args(["job", "ls", "--here", "--root", root, "--json"])) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["root"] == root
    assert sorted((job["id"], job["queue_id"] or "", job["partial"]) for job in payload["jobs"]) == [
        (3, "", True), (3, "aaaaaaaaaaaa", False),
    ]
    assert sched_cli.dispatch(parser.parse_args(["job", "ls", "--here", "--root", root])) == 0
    table = capsys.readouterr().out
    assert table.splitlines()[0].split()[:2] == ["ID", "QUEUE"]
    assert records.host_label() in table and "from the node" in table


def test_an_id_two_queues_used_needs_a_queue(parser, root, no_queue, capsys):
    _two_queues(root)
    assert sched_cli.dispatch(parser.parse_args(["job", "show", "3", "--here", "--root", root])) == 1
    assert "--queue" in capsys.readouterr().err
    argv = ["job", "show", "3", "--here", "--root", root, "--queue", "q-aaaa"]
    assert sched_cli.dispatch(parser.parse_args(argv)) == 0
    out = capsys.readouterr().out
    assert "from the node" in out and "q-aaaaaaaaaaaa" in out
    argv = ["job", "show", "3", "--here", "--root", root, "--queue", "?"]
    assert sched_cli.dispatch(parser.parse_args(argv)) == 0
    assert "started before job manifests" in capsys.readouterr().out


def test_job_logs_here_reads_the_node_files(parser, root, no_queue, capsys):
    run_dir = _finished_dir(root, "9")
    with open(os.path.join(run_dir, "stdout.log"), "w") as handle:
        handle.write("".join(f"line {n}\n" for n in range(10)))
    assert sched_cli.dispatch(parser.parse_args(
        ["job", "logs", "9", "--here", "--root", root, "-n", "3"])) == 0
    assert capsys.readouterr().out == "line 7\nline 8\nline 9\n"
    assert sched_cli.dispatch(parser.parse_args(
        ["job", "logs", "9", "--here", "--root", root, "--follow"])) == 0
    assert capsys.readouterr().out.endswith("line 9\n")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_here_shows_what_this_nodes_agent_holds_and_has_not_started(
        parser, tmp_path, no_queue, monkeypatch, capsys):
    from nvidb.sched import node_agent

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    run_dir = str(home / ".nvidb" / "jobs" / "q-abc123def456" / "7")
    manifest = _manifest(id=7, name="queued eval")
    script = build_run_script(job_id=7, job_name="queued eval", command="python eval.py",
                              run_dir=run_dir, workdir=None, gpu_ids=[0], manifest=manifest)
    spec = {"job_id": 7, "attempt": 1, "run_dir": run_dir, "owner": manifest["owner"],
            "name": "queued eval", "lane": "lab1:0", "seq": 1, "gpus": 1, "gpu_ids": [0],
            "script_sha256": node_agent.script_digest(script)}
    sync = node_agent.build_sync_command(
        node_name="lab1", spool_root=".nvidb/spool/q-abc123def456", queue_id="abc123def456",
        specs=[spec], deps={}, scripts={"7-1": script}, config={}, want_agent=False,
        python_exe=sys.executable)
    subprocess.run(["/bin/sh", "-c", sync], check=True, timeout=60,
                   env=dict(os.environ, HOME=str(home)))
    spool = home / ".nvidb" / "spool" / "q-abc123def456" / node_agent.node_slug("lab1")
    (spool / "state.json").write_text(json.dumps({"waiting": {"7": "waits for job 6"}}))

    assert sched_cli.dispatch(parser.parse_args(["job", "ls", "--here", "--json"])) == 0
    [job] = json.loads(capsys.readouterr().out)["jobs"]
    assert (job["id"], job["state"], job["name"], job["queue_id"]) == (
        7, "pending", "queued eval", "abc123def456")
    assert job["progress"] == "waits for job 6"
    assert sched_cli.dispatch(parser.parse_args(["job", "show", "7", "--here"])) == 0
    assert "python eval.py" in capsys.readouterr().out

    # Once started it is listed from its job directory, once.
    os.makedirs(run_dir)
    _finished_dir(os.path.dirname(run_dir), "7-attempt-2")  # an unrelated later attempt
    with open(os.path.join(run_dir, "pid"), "w") as handle:
        handle.write("1\n")
    assert sched_cli.dispatch(parser.parse_args(["job", "ls", "--here", "--json"])) == 0
    listed = json.loads(capsys.readouterr().out)["jobs"]
    assert [(entry["id"], entry["attempt"]) for entry in listed].count((7, 1)) == 1


def test_a_manifest_is_read_back_whatever_the_job_is_called():
    manifest = _manifest(id=7, name="a > b")
    script = build_run_script(job_id=7, job_name="a > b", command="true", run_dir="/r/7",
                              workdir=None, gpu_ids=[0], manifest=manifest)
    assert records.script_manifest(script)["name"] == "a > b"


def test_here_is_never_forwarded_to_a_queue_host(parser, root, monkeypatch, capsys):
    from nvidb.sched import remote as remote_mod
    monkeypatch.setattr(remote_mod, "load_target", lambda: pytest.fail("forwarded"))
    assert sched_cli.dispatch(parser.parse_args(["job", "ls", "--here", "--root", root])) == 0


def test_held_is_refused_for_node_records(parser, root, no_queue, capsys):
    assert sched_cli.dispatch(parser.parse_args(["job", "ls", "--here", "--held", "--root", root])) == 1


# --- the queue's side -----------------------------------------------------------

def test_every_database_has_one_stable_queue_id(tmp_path):
    first = dbm.open_db(tmp_path / "a.db")
    again = dbm.open_db(tmp_path / "a.db")
    other = dbm.open_db(tmp_path / "b.db")
    try:
        assert dbm.queue_id(first) == dbm.queue_id(again)
        assert dbm.queue_id(first) != dbm.queue_id(other)
        assert len(dbm.queue_id(first)) == 12
    finally:
        for conn in (first, again, other):
            conn.close()


@pytest.fixture
def cluster():
    return FakeCluster(FakeNode("box", [FakeGpu(0, "RTX 3090 Ti", 24564)]))


@pytest.fixture
def scheduler(tmp_path, cluster):
    conn = dbm.open_db(tmp_path / "queue.db")
    sched = make_scheduler(conn, cluster)
    yield sched
    sched.close()
    conn.close()


def test_a_pool_launch_hands_the_node_a_manifest(scheduler, cluster):
    job_id = scheduler.submit("python train.py", name="pool-job", vram="1G", notes="pool note")
    scheduler.tick(force=True)
    manifest = cluster["box"].jobs[job_id]["manifest"]
    job = dbm.get_job(scheduler.conn, job_id)
    assert manifest["queue_id"] == scheduler.queue_id
    assert manifest["owner"] == records.manifest_owner(scheduler.queue_id, job_id, 1, job.created_at)
    assert (manifest["name"], manifest["notes"], manifest["node"]) == ("pool-job", "pool note", "box")
    assert manifest["gpu_ids"] == job.gpu_ids


def test_a_lane_spec_script_carries_the_manifest(scheduler, cluster, monkeypatch):
    staged = []
    backend = cluster.backends["box"]
    original = backend.node_sync
    scripts = {}

    def record_specs(**kwargs):
        staged.extend(kwargs["specs"])
        scripts.update(kwargs["scripts"])
        return original(**kwargs)

    monkeypatch.setattr(backend, "node_sync", record_specs)
    job_id = scheduler.submit("python lane.py", name="lane-job", lane="box:0", vram="1G")
    scheduler.tick(force=True)
    spec = next(spec for spec in staged if spec["job_id"] == job_id)
    script = scripts[f"{job_id}-{spec['attempt']}"]
    owner = records.manifest_owner(scheduler.queue_id, job_id, spec["attempt"],
                                   dbm.get_job(scheduler.conn, job_id).created_at)
    assert "job.json" in script and owner in script


def _run_script(tmp_path, script, **kwargs):
    """Run a generated script from a file, the way a node does."""
    path = tmp_path / "run.sh"
    path.write_text(script, encoding="utf-8")
    return subprocess.run(["bash", str(path)], check=True, timeout=30, **kwargs)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
def test_the_manifest_line_survives_bash_with_awkward_text(tmp_path):
    manifest = _manifest(name="a'b\"c $(x) `y` \\ %s", notes="line1\nline2")
    script = build_run_script(job_id=7, job_name="t", command="true",
                              run_dir=str(tmp_path / "7"), workdir=None, manifest=manifest)
    _run_script(tmp_path, script)
    with open(tmp_path / "7" / "job.json") as handle:
        assert json.load(handle) == manifest


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell")
@pytest.mark.parametrize("assigned, expected", [("0,3", [0, 3]), ("2;rm -rf x", [2]), ("", [])])
def test_cards_chosen_on_the_node_reach_the_job_and_its_manifest(tmp_path, assigned, expected):
    manifest = _manifest(name="dynamic", notes='"gpu_ids":[9] in a note')
    script = build_run_script(job_id=8, job_name="t", command='echo "$CUDA_VISIBLE_DEVICES"',
                              run_dir=str(tmp_path / "8"), workdir=None, manifest=manifest,
                              assigned_gpus=True)
    run = _run_script(tmp_path, script, capture_output=True, text=True,
                      env=dict(os.environ, NVIDB_ASSIGNED_GPUS=assigned))
    with open(tmp_path / "8" / "job.json") as handle:
        assert json.load(handle) == dict(manifest, gpu_ids=expected)
    assert run.stdout.strip() == ",".join(str(index) for index in expected)


# --- the TUI --------------------------------------------------------------------

def test_the_tui_node_view_shows_the_newest_job_per_id(root, monkeypatch):
    from nvidb.sched.tui import QueueTUI, _HereWorker, here_snapshot

    monkeypatch.setenv("COLUMNS", "150")
    monkeypatch.setenv("LINES", "40")
    _two_queues(root)  # job 3 from a legacy queue, then job 3 from another queue
    run_dir = _finished_dir(root, "4", job_name="plain")
    with open(os.path.join(run_dir, "stdout.log"), "w") as handle:
        handle.write("hello from four\n")

    snapshot, run_dirs, hidden = here_snapshot(root)
    assert hidden == 1 and sorted(run_dirs) == [3, 4]
    assert snapshot["nodes"] == [] and snapshot["counts"] == {"completed": 2}

    worker = _HereWorker(root)
    worker._refresh()
    worker.set_log_request((4, "stdout"))
    worker._refresh()
    state = worker.read_state()
    assert state["log_text"] == "hello from four\n"
    assert "1 older job(s)" in state["notice"][0]

    tui = QueueTUI(here_root=root)
    tui.filter = "all"
    frame = tui.render(state)
    assert "plain" in frame


def test_the_tui_node_view_refuses_changes(root):
    from nvidb.sched.tui import _HereWorker

    worker = _HereWorker(root, refresh=60)
    worker.start()
    try:
        worker.post("cancel", 3)
        deadline = time.time() + 5
        while time.time() < deadline:
            if worker.read_state()["notice"][0].startswith("read-only node view"):
                break
            time.sleep(0.02)
        assert worker.read_state()["notice"][0].startswith("read-only node view")
    finally:
        worker.stop()
        worker.join(timeout=5)


def test_a_cancelled_running_job_reads_as_cancelled_on_its_node(root):
    executor = JobExecutor(LocalTransport("here"), job_root=root)
    launched = executor.launch(job_id=40, job_name="victim", command="sleep 30",
                               node_name="here", manifest=_manifest(id=40))
    deadline = time.time() + 10
    while not os.path.exists(os.path.join(launched.run_dir, "started")) and time.time() < deadline:
        time.sleep(0.05)
    assert executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)
    _wait_finished(launched.run_dir)
    [record] = records.scan(root)
    assert (record.state, record.exit_code) == ("cancelled", 143)


def test_reaping_a_closed_record_does_not_claim_a_cancellation(root):
    executor = JobExecutor(LocalTransport("here"), job_root=root)
    launched = executor.launch(job_id=41, job_name="leftover", command="sleep 30",
                               node_name="here")
    deadline = time.time() + 10
    while not os.path.exists(os.path.join(launched.run_dir, "started")) and time.time() < deadline:
        time.sleep(0.05)
    assert executor.reap(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)
    _wait_finished(launched.run_dir)
    assert not os.path.exists(os.path.join(launched.run_dir, "cancelled"))


def test_two_queues_on_one_host_are_told_apart_in_a_listing():
    def record(queue_id, host="laptop"):
        return records.NodeRecord(run_dir="/x", job_id=1, attempt=1, state="completed",
                                  manifest={"queue_id": queue_id, "queue_host": host})
    rows = [record("7c4b527b9281"), record("0ed9f74c2906"), record("aaaa00000000", "lab1"),
            records.NodeRecord(run_dir="/y", job_id=2, attempt=1, state="failed")]
    assert records.queue_labels(rows) == {
        "7c4b527b9281": "laptop:7c4b", "0ed9f74c2906": "laptop:0ed9",
        "aaaa00000000": "lab1", None: "?",
    }


# --- queue role ---------------------------------------------------------------

from nvidb.sched import ledger as ledger_mod  # noqa: E402
from nvidb.sched import remote as remote_role_mod  # noqa: E402
from nvidb.sched import role as role_mod  # noqa: E402


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A machine of its own: home, queue settings, and no keeper to ask about."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    queue_yml = tmp_path / "queue.yml"
    queue_yml.write_text("servers:\n  - {hostname: 192.0.2.2, username: me, nickname: lab2}\n")
    monkeypatch.setenv("NVIDB_QUEUE_CONFIG", str(queue_yml))
    monkeypatch.setattr(role_mod.keeper_mod, "status",
                        lambda: {"installed": True, "running": False})
    return tmp_path


def test_a_machine_without_a_queue_yet_is_told_so_and_gets_none(machine):
    db_path = machine / "queue.db"
    view = role_mod.report(db_path=str(db_path), root=str(machine / "jobs"))
    assert view["queue"]["exists"] is False and view["queue"]["nodes"] == ["lab2"]
    assert not db_path.exists()
    text = role_mod.render(view)
    assert "none yet" in text and "installed, not running" in text


def test_role_names_the_queue_where_commands_go_and_whose_jobs_ran_here(machine, monkeypatch):
    conn = dbm.open_db(machine / "queue.db")
    queue_id = dbm.queue_id(conn)
    dbm.insert_job(conn, name="x", command="true")
    conn.close()
    root = str(machine / "jobs")
    os.makedirs(root)
    _two_queues(root)
    with open(machine / "queue.yml", "a") as handle:
        handle.write("remote: {host: lab1, username: me}\n")
    monkeypatch.delenv(remote_role_mod.NO_REMOTE_ENV, raising=False)
    run_dir = os.path.join(root, "q-aaaaaaaaaaaa", "3")
    os.remove(os.path.join(run_dir, "exit_code"))
    job = subprocess.Popen(["bash", "-c", f"exec -a 'bash {run_dir}/run.sh' sleep 30"])
    try:
        with open(os.path.join(run_dir, "pid"), "w") as handle:
            handle.write(str(job.pid))
        entry = ledger_mod.build_entry(
            queue_id="aaaaaaaaaaaa", queue_host="lab1", owner="aaaaaaaaaaaa/3/1/-", job_id=3,
            attempt=1, run_dir=run_dir, gpu_ids=[0], vram_mb=8192, mode="shared", kind="lane")
        subprocess.run(["/bin/sh", "-c", ledger_mod.claim_command(entry, [])], check=True)

        view = role_mod.report(db_path=str(machine / "queue.db"), root=root)
    finally:
        job.kill()
        job.wait()

    assert (view["queue"]["id"], view["queue"]["layout"]) == (queue_id, "queue")
    assert view["queue"]["jobs"] == {"pending": 1}
    assert view["queue"]["job_root"] == f".nvidb/jobs/q-{queue_id}"
    assert view["remote"] == {"host": "lab1", "port": None, "username": "me"}
    groups = {group["id"]: (group["jobs"], group["active"]) for group in view["node"]["queues"]}
    assert groups == {None: (1, 0), "aaaaaaaaaaaa": (1, 1)}
    [held] = view["node"]["reservations"]
    assert ledger_mod.label(held) == "lab1:3"
    text = role_mod.render(view)
    assert f"own queue  {queue_id}" in text and "go to me@lab1" in text
    assert "GPU 0  lab1:3  8.0G  shared  lane" in text


def test_queue_role_is_never_forwarded(parser, machine, monkeypatch, capsys):
    monkeypatch.setattr(remote_role_mod, "load_target", lambda *a: pytest.fail("forwarded"))
    monkeypatch.setattr(role_mod, "_remote", lambda cfg: None)
    argv = ["queue", "role", "--json", "--db-path", str(machine / "queue.db"),
            "--root", str(machine / "jobs")]
    assert sched_cli.dispatch(parser.parse_args(argv)) == 0
    assert json.loads(capsys.readouterr().out)["host"] == records.host_label()
