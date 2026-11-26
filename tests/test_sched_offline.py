"""Work that keeps moving on its node while the queue host is away.

The case from docs/proposals/dispatch-while-host-offline.md: a laptop hosts
the queue, node A has a 32 GB card (lane A:0) and a 72 GB card (lane A:1).
Every later step is already decided, so none of it should need the laptop.
"""
import pytest

from fake_cluster import FakeCluster, FakeGpu, FakeNode, make_scheduler
from nvidb.sched import db as dbm


@pytest.fixture
def cluster():
    return FakeCluster(
        FakeNode("A", [FakeGpu(0, "Tesla V100-SXM2-32GB", 32768), FakeGpu(1, "RTX PRO 6000", 73415)]),
        FakeNode("B", [FakeGpu(0, "RTX 3090 Ti", 24564)]),
    )


@pytest.fixture
def scheduler(tmp_path, cluster):
    conn = dbm.open_db(tmp_path / "queue.db")
    sched = make_scheduler(conn, cluster, gpu_mode="shared")
    sched.tick(force=True)
    yield sched
    sched.close()
    conn.close()


def _agent(cluster, node="A"):
    return cluster.backends[node].runner


def _state(scheduler, job_id):
    return dbm.get_job(scheduler.conn, job_id).state


def test_a_serial_lane_runs_to_its_end_with_no_scheduler_pass(scheduler, cluster):
    ids = [scheduler.submit(f"X{n}", lane="A:1", vram="50G") for n in (1, 2, 3)]
    scheduler.tick(force=True)
    assert _state(scheduler, ids[0]) == "running"
    # The laptop sleeps from here on.
    for job in ids:
        assert cluster["A"].jobs[job]["alive"], f"X{ids.index(job) + 1} should be running"
        cluster["A"].finish_job(job)
        _agent(cluster).poll()
    scheduler.tick(force=True)
    assert [_state(scheduler, job) for job in ids] == ["completed"] * 3


@pytest.mark.parametrize("exit_code", [0, 3])
def test_a_job_after_a_cpu_job_on_its_node_needs_no_scheduler_pass(scheduler, cluster, exit_code):
    """C polls node B and copies the result to A; Y evaluates it on A:0."""
    c = scheduler.submit("C", node="A", gpus=0)
    y = scheduler.submit("Y", lane="A:0", vram="24G", depends_on=[c])
    z = scheduler.submit("Z", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    assert _state(scheduler, c) == "running"
    assert dbm.get_job(scheduler.conn, y).synced_node == "A"
    # C was placed by this queue after the node was synced; the next pass
    # tells the agent where to find it, and from then on it needs no one.
    scheduler.tick(force=True)
    deps = _agent(cluster).deps
    assert deps[str(c)] == {"local": True, "run_dir": dbm.get_job(scheduler.conn, c).run_dir,
                            "owner": deps[str(c)]["owner"], "may_retry": False}

    cluster["A"].finish_job(c, exit_code=exit_code)
    _agent(cluster).poll()
    if exit_code == 0:
        assert cluster["A"].jobs[y]["alive"]
        scheduler.tick(force=True)
        assert _state(scheduler, y) == "running"
        return
    # Y keeps its place, and so does everything behind it in the lane.
    assert _agent(cluster).held[str(y)] == f"dependency {c} ended as failed"
    assert y not in cluster["A"].jobs and z not in cluster["A"].jobs
    scheduler.tick(force=True)
    job = dbm.get_job(scheduler.conn, y)
    assert job.state == "pending" and job.held_reason == f"dependency {c} ended as failed"
    assert [a["kind"] for a in dbm.list_alerts(scheduler.conn, open_only=True)
            if a["job_id"] == y] == ["job_held"]
    assert _state(scheduler, z) == "pending"


def test_a_dependency_on_another_node_is_resolved_by_the_controller(scheduler, cluster):
    upstream = scheduler.submit("on B", node="B", vram="1G")
    waiting = scheduler.submit("on A", lane="A:0", vram="1G", depends_on=[upstream])
    scheduler.tick(force=True)
    scheduler.tick(force=True)
    assert _agent(cluster).deps[str(upstream)] == {
        "local": False, "terminal": False, "state": "running"}
    cluster["B"].finish_job(upstream)
    _agent(cluster).poll()
    assert waiting not in cluster["A"].jobs  # A cannot see B
    scheduler.tick(force=True)
    assert _agent(cluster).deps[str(upstream)] == {
        "local": False, "terminal": True, "state": "completed"}
    assert _state(scheduler, waiting) == "running"


def test_taking_a_lane_back_keeps_a_job_its_agent_already_started(scheduler, cluster, monkeypatch):
    agent = _agent(cluster)
    first = scheduler.submit("first", lane="A:0", vram="1G")
    second = scheduler.submit("second", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    assert _state(scheduler, first) == "running"
    # The agent starts `second` just before the lane is taken back.
    cluster["A"].finish_job(first)
    agent.poll()
    assert cluster["A"].jobs[second]["alive"]

    scheduler.set_lane_runner("A:0", False)
    # The node reported it started: it is a running job, never a local record
    # the queue could place a second time.
    job = dbm.get_job(scheduler.conn, second)
    assert job.state == "running" and job.synced_node is None
    assert job.run_dir == cluster["A"].jobs[second]["run_dir"]
    scheduler.tick(force=True)
    assert _state(scheduler, second) == "running"
    assert dbm.get_lane(scheduler.conn, "A:0").runner_state is None


def test_taking_a_lane_back_makes_its_jobs_local_records_again(scheduler, cluster):
    first = scheduler.submit("first", lane="A:0", vram="1G")
    queued = scheduler.submit("queued", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    assert dbm.get_job(scheduler.conn, queued).synced_node == "A"
    scheduler.set_lane_runner("A:0", False)
    job = dbm.get_job(scheduler.conn, queued)
    assert (job.synced_node, job.run_dir, job.script_sha256) == (None, None, None)
    assert _agent(cluster).specs == []
    # Without the agent the lane still runs in order, from scheduler passes.
    cluster["A"].finish_job(first)
    scheduler.tick(force=True)
    assert _state(scheduler, queued) == "running"


def test_a_script_is_sent_once_and_again_only_when_it_changes(scheduler, cluster, monkeypatch):
    backend = cluster.backends["A"]
    sent = []
    original = backend.node_sync

    def record(**kwargs):
        sent.append(sorted(kwargs["scripts"]))
        return original(**kwargs)

    monkeypatch.setattr(backend, "node_sync", record)
    scheduler.set_lane_paused("A:0", True)
    job = scheduler.submit("waits", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    scheduler.tick(force=True)
    assert sent == [[f"{job}-1"], []]
    scheduler.set_notes(job, "the manifest changed")
    scheduler.tick(force=True)
    assert sent[-1] == [f"{job}-1"]


def test_a_node_that_lost_a_script_is_sent_it_again_at_once(scheduler, cluster, monkeypatch):
    backend = cluster.backends["A"]
    original = backend.node_sync
    calls = []

    def lossy(**kwargs):
        calls.append(sorted(kwargs["scripts"]))
        report, state, pid = original(**kwargs)
        if len(calls) == 2:
            report = dict(report, missing=list(report["kept"]))
        return report, state, pid

    monkeypatch.setattr(backend, "node_sync", lossy)
    scheduler.set_lane_paused("A:0", True)
    job = scheduler.submit("waits", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    scheduler.tick(force=True)
    assert calls == [[f"{job}-1"], [], [f"{job}-1"]]


def test_the_lane_view_shows_what_the_agent_says(scheduler, cluster):
    upstream = scheduler.submit("upstream", lane="A:1", vram="1G")
    scheduler.submit("after", lane="A:0", vram="1G", depends_on=[upstream])
    scheduler.tick(force=True)
    lane = dbm.get_lane(scheduler.conn, "A:0")
    assert lane.runner_up()
    assert lane.runner_state["waiting"] == {str(upstream + 1): f"waits for job {upstream}"}


def test_a_job_that_ended_before_its_agent_noticed_is_left_alone(scheduler, cluster, monkeypatch):
    job = scheduler.submit("short", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    agent = _agent(cluster)
    stale = agent._state()
    cluster["A"].finish_job(job)
    reaped = []
    backend = cluster.backends["A"]
    monkeypatch.setattr(backend.executor, "reap", lambda **kw: reaped.append(kw) or True)
    # The agent's last report still lists the job as running.
    monkeypatch.setattr(agent, "_advance", lambda lane_name=None: None)
    monkeypatch.setattr(agent, "_state", lambda: stale)
    summary = scheduler.tick(force=True)
    assert _state(scheduler, job) == "completed"
    assert reaped == [] and not summary.get("reaped")


def test_a_job_cancelled_before_its_agent_heard_is_stopped(scheduler, cluster, monkeypatch):
    first = scheduler.submit("first", lane="A:0", vram="1G")
    second = scheduler.submit("second", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    cluster["A"].online = False
    scheduler.cancel(second)  # the node cannot be told
    cluster["A"].online = True
    cluster["A"].finish_job(first)
    _agent(cluster).poll()  # starts `second` before the next sync withdraws it
    assert cluster["A"].jobs[second]["alive"]
    scheduler.tick(force=True)
    assert _state(scheduler, second) == "cancelled"
    assert not cluster["A"].jobs[second]["alive"]
