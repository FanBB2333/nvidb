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
    # C and Y go to A together, so A knows from the start where to find C.
    assert _state(scheduler, c) == "running"
    assert dbm.get_job(scheduler.conn, y).synced_node == "A"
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


# --- changing what a node holds ----------------------------------------------------


def _queued_on_node(cluster, lane="A:0", node="A"):
    return [spec["job_id"] for spec in _agent(cluster, node).lanes[lane]["queued"]]


@pytest.fixture
def held_lane(scheduler, cluster):
    """A lane whose head runs and whose next two jobs wait on the node."""
    head = scheduler.submit("head", lane="A:0", vram="1G")
    second = scheduler.submit("second", lane="A:0", vram="1G")
    third = scheduler.submit("third", lane="A:0", vram="1G")
    scheduler.tick(force=True)
    assert _state(scheduler, head) == "running"
    assert _queued_on_node(cluster) == [second, third]
    return head, second, third


def test_a_command_edit_reaches_the_node_before_it_is_recorded(scheduler, cluster, held_lane):
    _head, second, _third = held_lane
    scheduler.edit_job(second, command="python new.py")
    job = dbm.get_job(scheduler.conn, second)
    script = _agent(cluster).scripts[f"{second}-1"]
    assert job.command == "python new.py" and "python new.py" in script
    assert job.script_sha256 == _agent(cluster).specs[0]["script_sha256"]


def test_vram_and_dependency_edits_reach_the_node(scheduler, cluster, held_lane):
    head, second, _third = held_lane
    scheduler.edit_job(second, vram="2G", add=[head])
    spec = next(spec for spec in _agent(cluster).specs if spec["job_id"] == second)
    assert spec["vram_mb"] == 2048 and spec["depends_on"] == [head]
    assert spec["reservation"]["vram_mb"] == 2048
    assert _agent(cluster).deps[str(head)]["local"] is True


def test_a_reorder_reaches_the_node(scheduler, cluster, held_lane):
    _head, second, third = held_lane
    scheduler.lane_swap(second, third)
    assert _queued_on_node(cluster) == [third, second]
    scheduler.lane_skip("A:0")
    assert _queued_on_node(cluster) == [second, third]


def test_moving_a_job_out_takes_it_back_from_the_node(scheduler, cluster, held_lane):
    _head, second, third = held_lane
    scheduler.lane_assign(second, "A:1")
    assert _queued_on_node(cluster) == [third]
    job = dbm.get_job(scheduler.conn, second)
    assert (job.lane, job.run_dir, job.synced_node) == ("A:1", None, None)
    scheduler.tick(force=True)
    assert _state(scheduler, second) == "running"  # A:1 was free


def test_cancelling_takes_a_job_back_from_the_node(scheduler, cluster, held_lane):
    head, second, third = held_lane
    assert scheduler.cancel(second)
    assert _queued_on_node(cluster) == [third]
    cluster["A"].finish_job(head)
    _agent(cluster).poll()
    assert second not in cluster["A"].jobs and cluster["A"].jobs[third]["alive"]


def test_an_edit_on_a_job_its_node_already_started_is_refused(scheduler, cluster, held_lane):
    head, second, _third = held_lane
    cluster["A"].finish_job(head)
    _agent(cluster).poll()  # starts `second` with no scheduler pass
    with pytest.raises(ValueError, match="already started on A"):
        scheduler.edit_job(second, command="too late")
    job = dbm.get_job(scheduler.conn, second)
    assert job.state == "running" and job.command == "second"
    with pytest.raises(ValueError, match="only queued jobs"):
        scheduler.lane_move(second, to="head")


def test_cancelling_a_job_its_node_already_started_stops_it(scheduler, cluster, held_lane):
    head, second, _third = held_lane
    cluster["A"].finish_job(head)
    _agent(cluster).poll()
    assert scheduler.cancel(second)
    assert _state(scheduler, second) == "cancelled"
    assert not cluster["A"].jobs[second]["alive"]


def test_a_start_the_node_has_not_reported_yet_is_sealed(scheduler, cluster, held_lane,
                                                          monkeypatch):
    """Claimed under the spool lock, but its state file not written yet."""
    head, second, third = held_lane
    agent = _agent(cluster)
    cluster["A"].finish_job(head)
    agent.poll()
    monkeypatch.setattr(agent, "_state", lambda: dict(
        pid=99000, version="fake", current=[], queued=[third], held={}, waiting={}, finished=[]))
    assert scheduler.cancel(second)
    assert _state(scheduler, second) == "cancelled"
    assert not cluster["A"].jobs[second]["alive"]
    assert dbm.get_job(scheduler.conn, second).run_dir in cluster["A"].sealed


def test_an_unreachable_node_refuses_edits(scheduler, cluster, held_lane):
    _head, second, third = held_lane
    cluster["A"].online = False
    for change in (lambda: scheduler.edit_job(second, command="x"),
                   lambda: scheduler.lane_assign(second, None),
                   lambda: scheduler.lane_move(third, to="head")):
        with pytest.raises(ValueError, match="cannot be reached"):
            change()
    job = dbm.get_job(scheduler.conn, second)
    assert (job.command, job.lane, job.synced_node) == ("second", "A:0", "A")


def test_a_cancel_while_unreachable_is_finished_on_reconnect(scheduler, cluster, held_lane):
    head, second, third = held_lane
    cluster["A"].online = False
    assert scheduler.cancel(second)
    assert _state(scheduler, second) == "cancelled"
    [orphan] = dbm.list_orphans(scheduler.conn, "A")
    assert orphan["pid"] is None
    assert orphan["run_dir"] == dbm.get_job(scheduler.conn, second).run_dir
    # The node, alone, starts it before it hears of the cancel.
    cluster["A"].online = True
    cluster["A"].finish_job(head)
    _agent(cluster).poll()
    assert cluster["A"].jobs[second]["alive"]
    scheduler.tick(force=True)
    assert not cluster["A"].jobs[second]["alive"]
    assert dbm.list_orphans(scheduler.conn, "A") == []
    assert _state(scheduler, second) == "cancelled"
    assert cluster["A"].jobs[third]["alive"]  # the lane carries on past it


def test_a_cancel_while_unreachable_never_starts_the_job(scheduler, cluster, held_lane):
    head, second, third = held_lane
    cluster["A"].online = False
    scheduler.cancel(second)
    cluster["A"].online = True
    scheduler.tick(force=True)  # seals it before the agent's turn comes
    cluster["A"].finish_job(head)
    _agent(cluster).poll()
    assert second not in cluster["A"].jobs
    assert cluster["A"].jobs[third]["alive"]


# --- jobs bound to one node outside any lane ------------------------------------


def test_a_job_pinned_to_a_node_is_started_by_its_agent(scheduler, cluster):
    cpu = scheduler.submit("cpu", node="A", gpus=0)
    pinned = scheduler.submit("pinned", node="A", gpu_ids=[0], vram="1G")
    chosen = scheduler.submit("chosen", node="A", vram="40G")
    summary = scheduler.tick(force=True)
    started = {entry["id"]: entry for entry in summary["dispatched"]}
    assert all(started[job]["runner"] for job in (cpu, pinned, chosen))
    assert dbm.get_job(scheduler.conn, cpu).gpu_ids == []
    assert dbm.get_job(scheduler.conn, pinned).gpu_ids == [0]
    # Only the 72 GB card holds 40G: the agent chose it.
    assert dbm.get_job(scheduler.conn, chosen).gpu_ids == [1]
    assert cluster["A"].jobs[chosen]["manifest"]["gpu_ids"] == [1]
    assert cluster["A"].jobs[chosen]["command"] == "chosen"


def test_bound_jobs_queue_on_their_node_by_priority(scheduler, cluster):
    cluster["A"].add_foreign_process(1, 73000)  # A:1 is full for now
    low = scheduler.submit("low", node="A", gpu_ids=[1], vram="1G")
    high = scheduler.submit("high", node="A", gpu_ids=[1], vram="1G", priority=5)
    scheduler.tick(force=True)
    assert [spec["job_id"] for spec in _agent(cluster).specs] == [high, low]
    cluster["A"].clear_gpu(1)
    scheduler.settings["max_jobs_per_gpu"] = 1
    scheduler.tick(force=True)
    assert _state(scheduler, high) == "running" and _state(scheduler, low) == "pending"


def test_a_node_runs_no_more_cpu_jobs_than_it_may(scheduler, cluster):
    scheduler.settings["max_cpu_jobs_per_node"] = 2
    jobs = [scheduler.submit(f"cpu{n}", node="A", gpus=0) for n in range(3)]
    scheduler.tick(force=True)
    assert [_state(scheduler, job) for job in jobs] == ["running", "running", "pending"]
    [started] = [event for event in dbm.list_events(scheduler.conn, job_id=jobs[0])
                 if event["kind"] == "job_started"]
    assert started["message"].endswith("(node agent)")
    cluster["A"].finish_job(jobs[0])
    _agent(cluster).poll()
    assert cluster["A"].jobs[jobs[2]]["alive"]


def test_the_free_pool_does_not_take_a_card_promised_to_a_bound_job(scheduler, cluster,
                                                                     monkeypatch):
    monkeypatch.setattr(_agent(cluster), "_advance", lambda lane_name=None: None)
    bound = scheduler.submit("bound", node="A", vram="30G")
    scheduler.tick(force=True)
    assert dbm.get_job(scheduler.conn, bound).synced_node == "A"
    # A:1 is where the agent will put `bound`; what is left there is too
    # small for this one, and no other card holds it.
    free = scheduler.submit("free", vram="60G")
    scheduler.tick(force=True)
    assert _state(scheduler, free) == "pending"


def test_a_job_whose_node_chose_its_cards_records_them_even_if_it_ran_unseen(
        scheduler, cluster, monkeypatch):
    agent = _agent(cluster)
    first = scheduler.submit("first", node="A", gpu_ids=[0], vram="1G")
    later = scheduler.submit("later", node="A", vram="40G", depends_on=[first])
    scheduler.tick(force=True)
    cluster["A"].finish_job(first)
    agent.poll()  # starts `later` on the card it chooses
    cluster["A"].finish_job(later)
    monkeypatch.setattr(agent, "_state", lambda: dict(
        pid=99000, version="fake", current=[], queued=[], held={}, waiting={}, finished=[]))
    scheduler.tick(force=True)  # sees it only through its run directory
    job = dbm.get_job(scheduler.conn, later)
    assert job.state == "completed" and job.gpu_ids == [1]


def test_a_pool_on_one_node_is_that_nodes_to_start(tmp_path, cluster):
    cfg = cluster.config()
    cfg["queue"] = {"pools": {"big": [{"node": "A", "gpus": [1]}]}}
    conn = dbm.open_db(tmp_path / "pool.db")
    sched = make_scheduler(conn, cluster, cfg=cfg, gpu_mode="shared")
    try:
        sched.tick(force=True)
        job = sched.submit("pooled", pool="big", vram="1G")
        summary = sched.tick(force=True)
        assert [(entry["id"], entry.get("runner")) for entry in summary["dispatched"]] == [
            (job, True)]
        assert dbm.get_job(sched.conn, job).gpu_ids == [1]  # the pool's card, not A:0
    finally:
        sched.close()
        conn.close()


def test_a_job_an_unreachable_node_holds_is_placed_nowhere_else(tmp_path, cluster, monkeypatch):
    """A's agent holds it; while A is away the job stops being A's alone."""
    cfg = cluster.config()
    cfg["servers"] = [server for server in cfg["servers"] if server["nickname"] == "A"]
    conn = dbm.open_db(tmp_path / "one.db")
    sched = make_scheduler(conn, cluster, cfg=cfg, gpu_mode="shared")
    monkeypatch.setattr(_agent(cluster), "_advance", lambda lane_name=None: None)
    sched.tick(force=True)
    job = sched.submit("on A", vram="1G")
    sched.tick(force=True)
    assert dbm.get_job(conn, job).synced_node == "A"
    sched.close()
    cluster["A"].online = False
    sched = make_scheduler(conn, cluster, gpu_mode="shared")  # B joins the queue
    try:
        sched.tick(force=True)
        assert _state(sched, job) == "pending" and job not in cluster["B"].jobs
        cluster["A"].online = True
        sched.tick(force=True)  # A gives it back, and only then is it placed
        assert _state(sched, job) == "running"
        assert dbm.get_job(conn, job).synced_node is None
    finally:
        sched.close()
        conn.close()


def test_a_card_promised_to_a_job_pinned_to_it_is_not_given_away(scheduler, cluster,
                                                                  monkeypatch):
    monkeypatch.setattr(_agent(cluster), "_advance", lambda lane_name=None: None)
    bound = scheduler.submit("bound", node="A", gpu_ids=[1], vram="60G")
    scheduler.tick(force=True)
    assert dbm.get_job(scheduler.conn, bound).synced_node == "A"
    free = scheduler.submit("free", vram="60G")  # only A:1 could ever hold it
    scheduler.tick(force=True)
    assert _state(scheduler, free) == "pending"


def test_a_serial_lane_holds_one_cpu_slot_not_one_per_queued_job(scheduler, cluster,
                                                                  monkeypatch):
    monkeypatch.setattr(_agent(cluster), "_advance", lambda lane_name=None: None)
    for n in range(4):
        scheduler.submit(f"L{n}", lane="A:0", gpus=0)
    scheduler.submit("bound", node="A", gpus=0)
    scheduler.tick(force=True)
    # The lane runs one at a time; the job outside it starts on its own.
    assert scheduler._promised_cpu_starts(dbm.get_node(scheduler.conn, "A")) == 2


def test_an_agents_hold_from_before_a_requeue_is_not_taken(scheduler, cluster):
    dep = scheduler.submit("dep", node="A", gpus=0)
    after = scheduler.submit("after", node="A", gpus=0, depends_on=[dep])
    scheduler.tick(force=True)
    stale = {"held": {str(after): f"dependency {dep} ended as failed"}}
    scheduler._adopt_agent_state(dbm.get_node(scheduler.conn, "A"), stale,
                                 {"errors": [], "alerts": [], "dispatched": []})
    assert dbm.get_job(scheduler.conn, after).held_reason is None
    assert not [a for a in dbm.list_alerts(scheduler.conn, open_only=True) if a["job_id"] == after]


def test_a_reorder_refused_on_the_node_changes_nothing_there(scheduler, cluster, held_lane):
    head, second, third = held_lane
    cluster["A"].finish_job(head)
    _agent(cluster).poll()  # `second` starts, with no scheduler pass
    before = [(spec["job_id"], spec["seq"]) for spec in _agent(cluster).specs]
    with pytest.raises(ValueError, match="already started"):
        scheduler.lane_swap(second, third)
    assert [(spec["job_id"], spec["seq"]) for spec in _agent(cluster).specs] == before


def test_an_agent_resting_on_purpose_is_shown_idle_not_down(scheduler, cluster, held_lane,
                                                             monkeypatch):
    from nvidb.sched import cli as sched_cli
    runner = _agent(cluster)
    real_sync = runner.sync

    def resting(*args, **kwargs):
        report, state, _pid = real_sync(*args, **kwargs)
        return dict(report, idle=True), state, None  # gone, with nothing new to try

    monkeypatch.setattr(runner, "sync", resting)
    scheduler.tick(force=True)
    lane = dbm.get_lane(scheduler.conn, "A:0")
    assert lane.runner_up() and lane.runner_state["idle"] is True
    table = sched_cli._render_lanes([scheduler.lane_view(lane)])
    assert table.splitlines()[1].split()[2] == "idle"
    assert "node agent idle" in sched_cli._render_runner_status(lane)


def test_a_drained_node_is_handed_nothing_new(scheduler, cluster):
    scheduler.set_node_enabled("A", False)
    job = scheduler.submit("waits", node="A", gpus=0)
    scheduler.tick(force=True)
    assert dbm.get_job(scheduler.conn, job).synced_node is None
    scheduler.set_node_enabled("A", True)
    scheduler.tick(force=True)
    assert _state(scheduler, job) == "running"
