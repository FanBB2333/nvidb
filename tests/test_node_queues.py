"""Several queues on one node: separate directories, and no taking each other's jobs.

Every queue database has its own identity. A new queue keeps its files on a
node under a directory named after it, so two queues never meet there; a
queue that launched work before this keeps the flat layout its older
processes still expect. Where two flat queues do meet - their job ids are only
unique inside each queue - a directory whose manifest names another owner is
never adopted, overwritten or reported as this queue's job.
"""
import json
import os
import subprocess
import sys
import time

import pytest

from fake_cluster import FakeCluster, FakeGpu, FakeNode, make_scheduler
from nvidb.sched import db as dbm
from nvidb.sched import records, runner_agent
from nvidb.sched.executor import JobExecutor, LaunchRejected, build_run_script
from nvidb.sched.model import Job, Node
from nvidb.sched.scheduler import Scheduler
from nvidb.sched.transport import LocalTransport

posix_only = pytest.mark.skipif(os.name == "nt", reason="nodes are POSIX machines")

FOREIGN = "0123456789ab/1/1/2026-01-01T00:00:00+00:00"


def _mine(job_id=1):
    job = Job(id=job_id, name="mine", command="true", state="pending",
              created_at="2026-11-16T00:00:00+00:00")
    return records.build_manifest(job, queue_id="fedcba987654", node="here", gpu_ids=[],
                                  attempt=1, allocation_mode=None)


def _foreign_dir(path, *, exit_code="0 1700000000"):
    """A run directory another queue's job already finished in."""
    os.makedirs(path)
    with open(os.path.join(path, "job.json"), "w") as handle:
        handle.write(records.manifest_text({"format": 1, "owner": FOREIGN}) + "\n")
    for name, text in (("started", "1700000000"), ("pid", "4242"), ("exit_code", exit_code),
                       ("stdout.log", "theirs\n")):
        with open(os.path.join(path, name), "w") as handle:
            handle.write(text)


def _files(path):
    return {name: open(os.path.join(path, name)).read() for name in sorted(os.listdir(path))}


# --- where a queue's files go ---------------------------------------------------

def test_a_new_queue_keeps_its_node_files_in_a_directory_of_its_own(tmp_path):
    conn = dbm.open_db(tmp_path / "queue.db")
    scheduler = Scheduler(conn, cfg={"servers": [{"hostname": "192.0.2.9", "nickname": "gpu"}]},
                          settings=None)
    try:
        assert dbm.node_layout(conn) == "queue"
        own = f"q-{scheduler.queue_id}"
        backend = scheduler._default_backend_factory(Node(name="gpu"))
        assert backend.executor.job_root == f".nvidb/jobs/{own}"
        assert scheduler._spool_root() == f".nvidb/lanes/{own}"
    finally:
        scheduler.close()
        conn.close()


@pytest.mark.parametrize("purged", [False, True])
def test_a_queue_that_already_launched_work_keeps_the_flat_layout(tmp_path, purged):
    """Its older processes tick the same database and know only the flat
    paths; one of them looking for a lane runner elsewhere would start a
    second runner on the same card."""
    path = tmp_path / "queue.db"
    conn = dbm.open_db(path)
    job_id = dbm.insert_job(conn, name="old", command="true")
    if purged:
        conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
    # As if the database predates the layout: the decision is made on first open.
    conn.execute("DELETE FROM meta WHERE key = 'node_layout'")
    conn.commit()
    conn.close()

    conn = dbm.open_db(path)
    try:
        assert dbm.node_layout(conn) == "flat"
        scheduler = Scheduler(conn, cfg={"servers": []}, settings=None)
        assert scheduler._spool_root() == ".nvidb/lanes"
        scheduler.close()
    finally:
        conn.close()


def test_the_layout_never_changes_once_decided(tmp_path):
    path = tmp_path / "queue.db"
    conn = dbm.open_db(path)
    dbm.insert_job(conn, name="later", command="true")
    conn.close()
    conn = dbm.open_db(path)
    try:
        assert dbm.node_layout(conn) == "queue"
    finally:
        conn.close()


# --- launching into another queue's directory -----------------------------------

@posix_only
def test_a_launch_refuses_a_directory_that_holds_another_queues_job(tmp_path):
    executor = JobExecutor(LocalTransport("here"), job_root=str(tmp_path / "jobs"))
    run_dir = executor.run_dir(1)
    _foreign_dir(run_dir)
    before = _files(run_dir)

    with pytest.raises(LaunchRejected, match="another queue's job"):
        executor.launch(job_id=1, job_name="mine", command="echo mine",
                        node_name="here", manifest=_mine())
    # Only the (empty) lock every launch and cancel of a directory shares.
    after = _files(run_dir)
    assert after.pop("launch.lock") == ""
    assert after == before


@posix_only
def test_a_launch_still_adopts_its_own_attempt(tmp_path):
    executor = JobExecutor(LocalTransport("here"), job_root=str(tmp_path / "jobs"))
    first = executor.launch(job_id=1, job_name="mine", command="sleep 1",
                            node_name="here", manifest=_mine())
    deadline = time.time() + 10
    while not os.path.exists(os.path.join(first.run_dir, "job.json")) and time.time() < deadline:
        time.sleep(0.05)
    again = executor.launch(job_id=1, job_name="mine", command="sleep 1",
                            node_name="here", manifest=_mine())
    assert again.adopted and again.pid == first.pid


@posix_only
def test_a_probe_reports_whom_a_run_directory_belongs_to(tmp_path):
    executor = JobExecutor(LocalTransport("here"), job_root=str(tmp_path / "jobs"))
    launched = executor.launch(job_id=1, job_name="mine", command="true",
                               node_name="here", manifest=_mine())
    deadline = time.time() + 10
    while not os.path.exists(os.path.join(launched.run_dir, "exit_code")) and time.time() < deadline:
        time.sleep(0.05)
    legacy = executor.run_dir(2)
    os.makedirs(legacy)

    probe = executor.probe([(1, launched.run_dir), (2, legacy)])
    assert probe.jobs[1].owner == _mine()["owner"]
    assert probe.jobs[2].owner is None


# --- the scheduler never takes another queue's job for its own -------------------

@pytest.fixture
def cluster():
    return FakeCluster(FakeNode("box", [FakeGpu(0, "RTX 3090 Ti", 24564)]))


@pytest.fixture
def scheduler(tmp_path, cluster):
    conn = dbm.open_db(tmp_path / "queue.db")
    sched = make_scheduler(conn, cluster, lane_lookahead=1)
    yield sched
    sched.close()
    conn.close()


def test_a_launch_into_a_foreign_directory_is_a_launch_failure(scheduler, cluster):
    scheduler.tick(force=True)
    cluster["box"].foreign_dirs["/fake/box/jobs/1"] = {"owner": FOREIGN, "exit_code": 0}
    job_id = scheduler.submit("mine", node="box", vram="1G")
    summary = scheduler.tick(force=True)

    job = dbm.get_job(scheduler.conn, job_id)
    assert job.state == "pending" and job.exit_code is None
    assert any("another queue's job" in error["error"] for error in summary["errors"])
    assert cluster["box"].jobs == {}


def test_a_running_job_found_in_a_foreign_directory_is_failed_not_credited(scheduler, cluster):
    """The case a legacy directory allows: adopted before its manifest
    appeared. Its exit code is the other job's and must not become ours."""
    scheduler.tick(force=True)
    job_id = scheduler.submit("mine", node="box", vram="1G")
    scheduler.tick(force=True)
    record = cluster["box"].jobs[job_id]
    record.update(owner=FOREIGN, exit_code=0, alive=False)

    summary = scheduler.tick(force=True)
    job = dbm.get_job(scheduler.conn, job_id)
    assert job.state == "failed"
    assert job.exit_code is None and job.remote_pid is None
    assert "another queue's job" in job.last_error
    assert {"id": job_id, "state": "failed", "exit_code": None} in summary["finished"]
    assert [a["kind"] for a in summary["alerts"]] == ["job_failed"]


def test_its_own_manifest_is_not_foreign(scheduler, cluster):
    scheduler.tick(force=True)
    job_id = scheduler.submit("mine", node="box", vram="1G")
    scheduler.tick(force=True)
    job = dbm.get_job(scheduler.conn, job_id)
    cluster["box"].jobs[job_id]["owner"] = cluster["box"].jobs[job_id]["manifest"]["owner"]
    cluster["box"].finish_job(job_id)
    scheduler.tick(force=True)
    assert dbm.get_job(scheduler.conn, job_id).state == "completed"
    assert job.run_dir == cluster["box"].jobs[job_id]["run_dir"]


def test_a_staged_lane_job_in_a_foreign_directory_fails_and_moves_on(scheduler, cluster):
    scheduler.tick(force=True)
    cluster["box"].foreign_dirs["/fake/box/jobs/1"] = {"owner": FOREIGN, "exit_code": 0,
                                                       "pid": 4242}
    job_id = scheduler.submit("mine", lane="box:0", vram="1G")
    scheduler.tick(force=True)  # staged; the runner will not start it there
    scheduler.tick(force=True)  # the probe reads the other queue's manifest

    job = dbm.get_job(scheduler.conn, job_id)
    assert job.state == "failed" and job.exit_code is None
    assert "another queue's job" in job.last_error
    # The attempt is spent, so running it again uses a directory of its own.
    assert scheduler.requeue(job_id)
    scheduler.tick(force=True)
    scheduler.tick(force=True)
    job = dbm.get_job(scheduler.conn, job_id)
    assert job.state == "running" and job.run_dir == "/fake/box/jobs/1-attempt-2"


# --- the lane runner and its spool ------------------------------------------------

@posix_only
def test_the_runner_leaves_another_queues_directory_untouched(tmp_path):
    import base64

    spool = tmp_path / "spool"
    (spool / "queue").mkdir(parents=True)
    (spool / "claimed").mkdir()
    run_dir = str(tmp_path / "jobs" / "1")
    _foreign_dir(run_dir)
    before = _files(run_dir)
    script = build_run_script(job_id=1, job_name="mine", command="echo mine",
                              run_dir=run_dir, workdir=None, manifest=_mine())
    spec = {"job_id": 1, "lane": "test:0", "seq": 1, "run_dir": run_dir, "gpu_ids": [],
            "vram_mb": 0, "owner": _mine()["owner"],
            "script_b64": base64.b64encode(script.encode()).decode()}
    (spool / "queue" / "000000000001-1.json").write_text(json.dumps(spec))
    runner = tmp_path / "runner.py"
    runner.write_text(runner_agent.RUNNER_SCRIPT)

    result = subprocess.run(
        [sys.executable, "-u", str(runner), str(spool), "test:0", "NVIDB_LANE=test",
         "v", "0.05", "0.5"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "holds another queue's job" in result.stderr
    assert _files(run_dir) == before
    state = json.loads((spool / "state.json").read_text())
    assert state["finished"] == [] and list((spool / "claimed").iterdir()) == []


@posix_only
@pytest.mark.parametrize("holder,refused", [("aaaaaaaaaaaa", True), ("bbbbbbbbbbbb", False)])
def test_a_lane_spool_stays_with_the_queue_that_staged_into_it(tmp_path, holder, refused):
    spool_root = str(tmp_path / "lanes")
    spool = os.path.join(spool_root, runner_agent.lane_slug("box:0"))
    os.makedirs(os.path.join(spool, "queue"))
    os.makedirs(os.path.join(spool, "claimed"))
    with open(os.path.join(spool, "lane.json"), "w") as handle:
        json.dump({"queue_id": holder, "concurrency": 1}, handle)
    staged = os.path.join(spool, "queue", "000000000001-1.json")
    with open(staged, "w") as handle:
        json.dump({"job_id": 1, "seq": 1, "run_dir": "/nowhere/1"}, handle)

    command = runner_agent.build_sync_command(
        lane_name="box:0", spool_root=spool_root, specs=[], want_runner=False,
        python_exe=sys.executable, lane_config={"queue_id": "bbbbbbbbbbbb", "concurrency": 1},
    )
    result = LocalTransport("here").run(command, timeout=30)
    if refused:
        assert result.exit_status != 0
        assert "belongs to queue aaaaaaaaaaaa" in result.stderr
        assert os.path.exists(staged)  # the other queue's work is still there
    else:
        assert result.exit_status == 0, result.stderr
        assert not os.path.exists(staged)  # withdrawn: no longer in this queue's window
