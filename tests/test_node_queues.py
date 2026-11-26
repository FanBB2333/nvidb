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
        assert scheduler._spool_root() == f".nvidb/spool/{own}"
        assert scheduler._lane_spool_root() == f".nvidb/lanes/{own}"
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
        assert scheduler._lane_spool_root() == ".nvidb/lanes"
        # Node agents are new: no older process knows their spools, so even
        # a flat queue keeps its own, which another flat queue cannot take.
        assert scheduler._spool_root() == f".nvidb/spool/q-{scheduler.queue_id}"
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


@pytest.mark.usefixtures("queue_host_places")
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


# --- the node's reservation ledger -------------------------------------------------

from nvidb.sched import ledger as ledger_mod  # noqa: E402


def _entry(queue_id="0123456789ab", job_id=1, run_dir="/nowhere", gpu_ids=(0,), vram_mb=20480,
           mode="shared", **extra):
    entry = ledger_mod.build_entry(
        queue_id=queue_id, queue_host="lab9", owner=f"{queue_id}/{job_id}/1/-",
        job_id=job_id, attempt=1, run_dir=run_dir, gpu_ids=list(gpu_ids),
        vram_mb=vram_mb, mode=mode, kind="pool",
    )
    entry.update(extra)
    return entry


def _held(entry, name=None):
    """The entry as a probe reads it back from a node."""
    return dict(entry, name=name or f"{entry['queue_id']}-{entry['job_id']}-1.json",
                pid=entry.get("pid"), pgid=entry.get("pgid"))


def _node_shell(command, home):
    return subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True,
                          timeout=60, env=dict(os.environ, HOME=str(home)))


@posix_only
def test_a_reservation_holds_until_its_job_finishes(tmp_path):
    """And then disappears by itself: nothing has to remember to remove it."""
    home = tmp_path / "home"
    run_dir = tmp_path / "jobs" / "1"
    run_dir.mkdir(parents=True)
    (run_dir / "run.sh").write_text("sleep 30\n")
    job = subprocess.Popen(["bash", str(run_dir / "run.sh")])
    try:
        (run_dir / "pid").write_text(str(job.pid))
        claim = _node_shell(ledger_mod.claim_command(_entry(run_dir=str(run_dir)), []), home)
        assert claim.returncode == 0 and "BUSY" not in claim.stdout, claim.stderr
        read = _node_shell(ledger_mod.read_command(), home)
        [held] = ledger_mod.parse_entries(read.stdout.splitlines()[1:])
        assert (held["job_id"], held["pid"], held["gpu_ids"]) == (1, job.pid, [0])
    finally:
        job.kill()
        job.wait()
    (run_dir / "exit_code").write_text("137 1")
    read = _node_shell(ledger_mod.read_command(), home)
    assert ledger_mod.parse_entries(read.stdout.splitlines()[1:]) == []
    assert not (home / ".nvidb" / "ledger" / "0123456789ab-1-1.json").exists()


@posix_only
def test_a_reservation_still_being_launched_holds_for_a_while(tmp_path):
    home = tmp_path / "home"
    run_dir = tmp_path / "jobs" / "1"
    run_dir.mkdir(parents=True)
    _node_shell(ledger_mod.claim_command(_entry(run_dir=str(run_dir)), []), home)
    read = _node_shell(ledger_mod.read_command(), home)
    assert len(ledger_mod.parse_entries(read.stdout.splitlines()[1:])) == 1
    # A launch that never wrote its pid died before starting the job.
    path = home / ".nvidb" / "ledger" / "0123456789ab-1-1.json"
    stale = json.loads(path.read_text())
    stale["at"] -= 3600
    path.write_text(json.dumps(stale))
    read = _node_shell(ledger_mod.read_command(), home)
    assert ledger_mod.parse_entries(read.stdout.splitlines()[1:]) == []


@posix_only
def test_a_claim_is_refused_when_another_queue_took_the_card_unseen(tmp_path):
    home = tmp_path / "home"
    theirs = tmp_path / "jobs" / "theirs"
    theirs.mkdir(parents=True)
    _node_shell(ledger_mod.claim_command(_entry(run_dir=str(theirs)), []), home)
    name = "0123456789ab-1-1.json"
    mine = _entry(queue_id="fedcba987654", job_id=5, run_dir=str(tmp_path / "jobs" / "mine"))

    refused = _node_shell(ledger_mod.claim_command(mine, []), home)
    assert "NVIDB_BUSY=1" in refused.stdout
    elsewhere = _node_shell(ledger_mod.claim_command(dict(mine, gpu_ids=[1]), []), home)
    assert "NVIDB_BUSY" not in elsewhere.stdout
    planned_around = _node_shell(ledger_mod.claim_command(dict(mine, job_id=6), [name]), home)
    assert "NVIDB_BUSY" not in planned_around.stdout
    names = sorted(os.listdir(home / ".nvidb" / "ledger"))
    assert names == ["0123456789ab-1-1.json", "fedcba987654-5-1.json", "fedcba987654-6-1.json",
                     "lock"]


@posix_only
def test_a_claim_is_refused_when_this_queues_own_agent_took_the_card_unseen(tmp_path):
    """The node agent starts jobs while the controller plans; a placement
    planned before one of them reserved the card is planned again."""
    home = tmp_path / "home"
    agent_job = _entry(queue_id="fedcba987654", job_id=1, run_dir=str(tmp_path / "jobs" / "1"))
    _node_shell(ledger_mod.claim_command(agent_job, []), home)
    # Replaying a launch never collides with the attempt's own reservation.
    assert "NVIDB_BUSY" not in _node_shell(ledger_mod.claim_command(agent_job, []), home).stdout

    pool_job = _entry(queue_id="fedcba987654", job_id=2, run_dir=str(tmp_path / "jobs" / "2"))
    assert "NVIDB_BUSY=1" in _node_shell(ledger_mod.claim_command(pool_job, []), home).stdout
    seen = [ledger_mod.entry_name("fedcba987654", 1, 1)]
    assert "NVIDB_BUSY" not in _node_shell(ledger_mod.claim_command(pool_job, seen), home).stdout


def _admission(snapshot, groups=None):
    """The node-side admission code, with the driver and ps answers given."""
    ns = {"__name__": "admission"}
    exec(ledger_mod.LEDGER_CORE + ledger_mod.ADMISSION_CORE, ns)
    ns["gpu_snapshot"] = lambda: snapshot
    ns["process_group_table"] = lambda: dict(groups or {})
    return ns["admission_problem"]


def _live(entry, pid=None, pgid=None):
    return dict(entry, name=ledger_mod.entry_name(entry["queue_id"], entry["job_id"], 1),
                pid=pid, pgid=pgid)


def test_admission_counts_what_this_queues_own_jobs_have_not_allocated_yet():
    """A job this queue launched a moment ago is promised memory the driver
    still reports free; another start on the card must not take it."""
    card = {0: {"total": 32768, "used": 2768, "free": 30000}}
    fresh = _live(_entry(queue_id="fedcba987654", job_id=3, vram_mb=20000), pid=7, pgid=7)
    admit = _admission((card, {(0, 7): 5000}), groups={7: 7})
    entries = [fresh]
    # 30000 free, of which 15000 is still promised to job 3.
    assert admit([0], 14000, 512, "shared", entries, "fedcba987654", 4) is None
    problem = admit([0], 15000, 512, "shared", entries, "fedcba987654", 4)
    assert problem == "GPU 0 has 15000 MiB to give, the job needs 15512"
    # Without the ledger, the driver alone would have said 30000 was free.
    assert admit([0], 15000, 512, "shared", [], "fedcba987654", 4) is None


def test_admission_charges_reservations_whole_where_the_driver_names_no_memory():
    """WSL: memory is in use, but no process is said to hold any of it."""
    card = {0: {"total": 24576, "used": 10000, "free": 14576}}
    held = _live(_entry(queue_id="0123456789ab", vram_mb=20000))
    admit = _admission((card, {(0, 7): 0}))
    # 24576 total less the larger of what is in use and what is reserved.
    assert admit([0], 4000, 512, "shared", [held], "fedcba987654", 4) is None
    problem = admit([0], 5000, 512, "shared", [held], "fedcba987654", 4)
    assert problem == "GPU 0 has 4576 MiB to give, the job needs 5512"


def test_admission_keeps_an_exclusive_card_to_one_job_of_any_queue():
    card = {0: {"total": 24576, "used": 0, "free": 24576}}
    ours = _live(_entry(queue_id="fedcba987654", job_id=3, vram_mb=0, mode="exclusive"))
    admit = _admission((card, {}))
    assert admit([0], 0, 512, "exclusive", [ours], "fedcba987654", 1) == \
        "GPU 0 is reserved by lab9:3"
    assert admit([0], 0, 512, "exclusive", [], "fedcba987654", 1) is None
    # A process the driver lists without memory figures still occupies the card.
    busy = _admission((card, {(0, 99): 0}))
    assert busy([0], 0, 512, "exclusive", [], "fedcba987654", 1) == \
        "GPU 0 runs processes this queue did not start"


def test_admission_limits_this_queues_jobs_per_card_and_waits_when_blind():
    card = {0: {"total": 73415, "used": 0, "free": 73415}}
    ours = [_live(_entry(queue_id="fedcba987654", job_id=n, vram_mb=1024)) for n in (3, 4)]
    admit = _admission((card, {}))
    assert admit([0], 1024, 512, "shared", ours, "fedcba987654", 2) == \
        "GPU 0 already runs 2 of this queue's jobs"
    assert admit([0], 1024, 512, "shared", ours, "fedcba987654", 3) is None
    no_driver = _admission(None)
    assert no_driver([0], 1024, 512, "shared", [], "fedcba987654", 4) == "GPU memory cannot be read"
    # A spec that names neither a mode nor an estimate starts as it always did.
    assert no_driver([0], 0, 512, None, [], "fedcba987654", 4) is None


def test_a_node_without_a_ledger_gets_none_from_being_read(tmp_path):
    read = _node_shell(ledger_mod.read_command(), tmp_path)
    assert read.stdout.strip() == ledger_mod.LEDGER_MARKER
    assert not (tmp_path / ".nvidb").exists()


@posix_only
def test_a_probe_carries_the_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _node_shell(ledger_mod.claim_command(_entry(run_dir=str(tmp_path)), []), tmp_path / "home")
    executor = JobExecutor(LocalTransport("here"), job_root=str(tmp_path / "jobs"))
    assert executor.probe([]).ledger == []  # only read when asked for
    [held] = executor.probe([], ledger=True).ledger
    assert held["queue_id"] == "0123456789ab" and held["name"] == "0123456789ab-1-1.json"


# --- the scheduler counts other queues' reservations ------------------------------------

def _gpu(scheduler):
    return dbm.get_node(scheduler.conn, "box").gpus[0]


@pytest.fixture
def shared(tmp_path, cluster):
    conn = dbm.open_db(tmp_path / "shared.db")
    sched = make_scheduler(conn, cluster, gpu_mode="shared")
    yield sched
    sched.close()
    conn.close()


def test_another_queues_reservation_counts_before_its_job_uses_the_memory(shared, cluster):
    cluster["box"].ledger.append(_held(_entry(vram_mb=20480)))
    shared.tick(force=True)
    assert _gpu(shared).external_mem_mb == 20480
    job_id = shared.submit("mine", node="box", vram="8G")
    small = shared.submit("small", node="box", vram="2G")
    shared.tick(force=True)
    assert dbm.get_job(shared.conn, job_id).state == "pending"  # 24G card, 20G promised
    assert dbm.get_job(shared.conn, small).state == "running"

    cluster["box"].ledger.clear()  # their job finished
    shared.tick(force=True)
    assert dbm.get_job(shared.conn, job_id).state == "running"


def test_another_queues_job_is_charged_its_reservation_once(scheduler, cluster):
    """What its processes use is part of its reservation, not on top of it."""
    gpu = cluster["box"].gpus[0]
    gpu.processes[7001] = 6144
    cluster["box"].ledger.append(_held(_entry(vram_mb=10240, pid=7001, pgid=7001)))
    scheduler.tick(force=True)
    state = _gpu(scheduler)
    assert state.external_mem_mb == 10240
    [process] = state.processes
    assert process.queue == "lab9:1" and process.owner == "queue lab9:1"

    gpu.processes[7001] = 12288  # grown past what it reserved
    scheduler.tick(force=True)
    assert _gpu(scheduler).external_mem_mb == 12288


@pytest.mark.usefixtures("queue_host_places")
def test_its_own_reservations_are_not_counted_twice(scheduler, cluster):
    scheduler.tick(force=True)
    job_id = scheduler.submit("mine", node="box", vram="8G")
    scheduler.tick(force=True)
    [mine] = cluster["box"].reservations
    assert (mine["job_id"], mine["vram_mb"], mine["kind"]) == (job_id, 8192, "pool")
    cluster["box"].ledger.append(_held(dict(mine, pid=None, pgid=None)))
    scheduler.tick(force=True)
    assert _gpu(scheduler).external_mem_mb == 0


def test_an_exclusive_card_reserved_by_another_queue_is_taken(tmp_path, cluster):
    conn = dbm.open_db(tmp_path / "queue.db")
    scheduler = make_scheduler(conn, cluster, gpu_mode="exclusive")
    try:
        cluster["box"].ledger.append(_held(_entry(vram_mb=0, mode="exclusive")))
        scheduler.tick(force=True)
        job_id = scheduler.submit("mine", node="box")
        scheduler.tick(force=True)
        assert dbm.get_job(scheduler.conn, job_id).state == "pending"
        cluster["box"].ledger.clear()
        scheduler.tick(force=True)
        assert dbm.get_job(scheduler.conn, job_id).state == "running"
    finally:
        scheduler.close()
        conn.close()


@pytest.mark.usefixtures("queue_host_places")
def test_a_card_taken_since_the_probe_is_retried_not_reported(shared, cluster):
    shared.tick(force=True)
    cluster["box"].ledger_late.append(_held(_entry(vram_mb=1024)))
    job_id = shared.submit("mine", node="box", vram="1G")
    summary = shared.tick(force=True)
    job = dbm.get_job(shared.conn, job_id)
    assert job.state == "pending" and job.run_dir is None
    assert summary.get("busy") and not summary["errors"]
    assert dbm.list_alerts(shared.conn) == []

    cluster["box"].ledger.extend(cluster["box"].ledger_late)  # now the probe sees it
    shared.tick(force=True)
    assert dbm.get_job(shared.conn, job_id).state == "running"


@pytest.mark.usefixtures("queue_host_places")
def test_a_card_this_queues_agent_took_since_the_probe_is_retried(shared, cluster):
    shared.tick(force=True)
    cluster["box"].ledger_late.append(_held(_entry(queue_id=shared.queue_id, job_id=99,
                                                   vram_mb=1024)))
    job_id = shared.submit("mine", node="box", vram="1G")
    summary = shared.tick(force=True)
    assert dbm.get_job(shared.conn, job_id).state == "pending"
    assert summary.get("busy") and not summary["errors"]


@pytest.mark.usefixtures("queue_host_places")
def test_a_pass_plans_around_the_reservations_it_just_made(shared, cluster):
    """Two jobs placed on one card in one pass: the second launch is checked
    against everything the pass knew of, including the first launch."""
    shared.tick(force=True)
    first = shared.submit("first", node="box", vram="1G")
    second = shared.submit("second", node="box", vram="1G")
    shared.tick(force=True)
    assert [dbm.get_job(shared.conn, job).state for job in (first, second)] == ["running"] * 2
    assert {ledger_mod.entry_name(shared.queue_id, job, 1) for job in (first, second)} <= set(
        shared._ledger_seen["box"])


def test_a_lane_spec_carries_its_reservation(scheduler, cluster, monkeypatch):
    runner = cluster.backends["box"].runner
    staged = []
    original = runner.sync

    def capture(specs, *args):
        staged.extend(specs)
        return original(specs, *args)

    monkeypatch.setattr(runner, "sync", capture)
    scheduler.tick(force=True)
    job_id = scheduler.submit("mine", lane="box:0", vram="1G")
    scheduler.tick(force=True)
    spec = next(spec for spec in staged if spec["job_id"] == job_id)
    reservation = spec["reservation"]
    assert spec["queue_id"] == reservation["queue_id"] == scheduler.queue_id
    assert (reservation["kind"], reservation["gpu_ids"], reservation["vram_mb"]) == ("lane", [0], 1024)
    assert reservation["run_dir"] == spec["run_dir"]


# --- the lane runner waits for another queue's card ---------------------------------------

@posix_only
@pytest.mark.parametrize("holder_queue", ["0123456789ab", "fedcba987654"])
def test_the_runner_waits_while_another_queue_holds_its_card(tmp_path, holder_queue):
    """Whoever holds the card - another queue, or this queue's own job that
    the controller launched beside the lane."""
    import base64

    home = tmp_path / "home"
    theirs = tmp_path / "jobs" / "theirs"
    theirs.mkdir(parents=True)
    (theirs / "run.sh").write_text("sleep 30\n")
    other = subprocess.Popen(["bash", str(theirs / "run.sh")])
    spool = tmp_path / "spool"
    (spool / "queue").mkdir(parents=True)
    (spool / "claimed").mkdir()
    run_dir = str(tmp_path / "jobs" / "mine")
    try:
        (theirs / "pid").write_text(str(other.pid))
        _node_shell(ledger_mod.claim_command(
            _entry(queue_id=holder_queue, run_dir=str(theirs), vram_mb=0, mode="exclusive"),
            []), home)
        script = build_run_script(job_id=5, job_name="mine", command="echo ran",
                                  run_dir=run_dir, workdir=None, gpu_ids=[0])
        reservation = _entry(queue_id="fedcba987654", job_id=5, run_dir=run_dir, vram_mb=0)
        spec = {"job_id": 5, "lane": "test:0", "seq": 1, "run_dir": run_dir, "gpu_ids": [0],
                "vram_mb": 0, "reservation": reservation,
                "script_b64": base64.b64encode(script.encode()).decode()}
        (spool / "queue" / "000000000001-5.json").write_text(json.dumps(spec))
        runner = tmp_path / "runner.py"
        runner.write_text(runner_agent.RUNNER_SCRIPT)
        command = [sys.executable, "-u", str(runner), str(spool), "test:0", "NVIDB_LANE=test",
                   "v", "0.05", "1"]
        env = dict(os.environ, HOME=str(home))
        log = tmp_path / "runner.log"

        # A runner with work never idles out, so it waits for as long as the card is taken.
        with open(log, "w") as sink:
            lane = subprocess.Popen(command, stdout=sink, stderr=sink, env=env)
        try:
            deadline = time.time() + 20
            while "waits" not in log.read_text() and time.time() < deadline:
                time.sleep(0.05)
            assert "job 5 waits: GPU 0 is reserved by lab9:1" in log.read_text()
            time.sleep(0.5)
            assert not os.path.exists(run_dir), log.read_text()

            other.kill()
            other.wait()
            (theirs / "exit_code").write_text("137 1")
            assert lane.wait(timeout=30) == 0, log.read_text()
        finally:
            if lane.poll() is None:
                lane.kill()
                lane.wait()
        assert open(os.path.join(run_dir, "stdout.log")).read().strip() == "ran"
        recorded = json.loads((home / ".nvidb" / "ledger" / "fedcba987654-5-1.json").read_text())
        assert recorded["run_dir"] == run_dir and recorded["kind"] == "pool"
    finally:
        if other.poll() is None:
            other.kill()
            other.wait()
