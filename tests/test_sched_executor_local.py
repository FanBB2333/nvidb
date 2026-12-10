"""Integration tests for the job executor against real local processes.

These exercise the mechanism the queue relies on everywhere: a detached process
group, a pid file, an atomically written exit code, captured output, and a
`result.json` handed back to whoever asked for the job.
"""
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from nvidb.sched.executor import JobExecutor, JobProbe, NodeProbe
from nvidb.sched.transport import CommandResult, LocalTransport


def _wait_for_exit(executor, job_id, run_dir, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        probe = executor.probe([(job_id, run_dir)]).jobs.get(job_id)
        # The probe checks liveness before it reads the exit code, so a job
        # caught inside its EXIT trap reports both: finished, yet still alive.
        if probe is not None and probe.finished and not probe.alive:
            return probe
        time.sleep(0.1)
    pytest.fail(f"job {job_id} did not finish within {timeout}s")


@pytest.fixture
def executor(tmp_path):
    return JobExecutor(LocalTransport("test-local"), job_root=str(tmp_path / "jobs"))


@pytest.mark.parametrize("exit_code", [0, 42])
def test_wait_for_exit_waits_for_cleanup_after_status_is_published(
    executor, monkeypatch, exit_code
):
    """An exit code can be visible while the wrapper is still in its EXIT trap."""
    stopped = JobProbe(job_id=1, exit_code=exit_code, alive=False)
    probe = Mock(side_effect=[
        NodeProbe(),
        NodeProbe(jobs={1: JobProbe(job_id=1, alive=True)}),
        NodeProbe(jobs={1: JobProbe(job_id=1, exit_code=exit_code, alive=True)}),
        NodeProbe(jobs={1: stopped}),
    ])
    monkeypatch.setattr(executor, "probe", probe)
    monkeypatch.setattr(time, "sleep", lambda _: None)

    assert _wait_for_exit(executor, 1, "unused") is stopped
    assert probe.call_count == 4


def test_a_job_runs_detached_and_reports_its_exit_code(executor):
    launched = executor.launch(
        job_id=1,
        job_name="hello",
        command="echo out-line; echo err-line >&2; exit 0",
        node_name="test-local",
    )
    assert launched.pid

    probe = _wait_for_exit(executor, 1, launched.run_dir)
    assert probe.exit_code == 0
    assert probe.alive is False
    assert "out-line" in executor.read_log(launched.run_dir)
    assert "err-line" in executor.read_log(launched.run_dir, stream="stderr")


def test_a_failing_command_propagates_its_status(executor):
    launched = executor.launch(
        job_id=2, job_name="boom", command="exit 42", node_name="test-local"
    )
    probe = _wait_for_exit(executor, 2, launched.run_dir)
    assert probe.exit_code == 42
    # The job stamps its own finish time, so elapsed does not depend on how
    # soon anyone happens to look.
    assert probe.finished_epoch is not None
    assert abs(probe.finished_epoch - time.time()) < 60


def test_a_large_job_script_launches_and_reports_its_result(executor):
    command = "# large multi-line script 中文 $HOME\n" * 40000 + (
        "printf '%s' '{\"large_script\": true}' > \"$NVIDB_JOB_DIR/result.json\"\n"
    )
    launched = executor.launch(
        job_id=42, job_name="large", command=command, node_name="test-local",
    )
    assert _wait_for_exit(executor, 42, launched.run_dir).exit_code == 0
    assert executor.read_result(launched.run_dir) == {"large_script": True}


def _block_the_atomic_publish(run_dir) -> None:
    """Stand where the exit code's temporary file goes.

    The redirect into it then fails the way it does on a filesystem with no
    room left, which is the failure that used to cost a job its status.
    """
    (run_dir / "exit_code.tmp").mkdir(parents=True)


def test_a_command_that_leaves_errexit_on_still_reports_its_status(
    executor, tmp_path
):
    """`set -e` in the job command must not follow it into the exit trap.

    With that option in force there, one failed write abandoned the rest of
    the trap, and a job that had merely failed was reported as having vanished.
    """
    _block_the_atomic_publish(tmp_path / "jobs" / "11")
    launched = executor.launch(
        job_id=11,
        job_name="strict",
        command="set -e\nfalse\necho never",
        node_name="test-local",
    )
    assert _wait_for_exit(executor, 11, launched.run_dir).exit_code == 1


@pytest.mark.parametrize("command, exit_code", [
    ("trap 'echo cleanup' EXIT\nexit 0", 0),
    ("trap 'echo cleanup' EXIT\nexit 3", 3),
    ("trap - EXIT\nfalse", 1),
    ("exec sh -c 'exit 0'", 0),
    ("exec sh -c 'exit 5'", 5),
    ("exec sh -c 'kill -KILL $$'", 137),
], ids=["trap", "trap-failing", "trap-reset", "exec", "exec-failing", "exec-killed"])
def test_a_command_cannot_take_the_wrappers_status_report_with_it(
    executor, command, exit_code
):
    """Setting an EXIT trap or ending in `exec` is ordinary shell.

    Run in the wrapper's own shell, the first replaced the trap that publishes
    the exit code and the second replaced the shell that would have run it, so
    jobs that had finished normally were recorded as lost.
    """
    launched = executor.launch(
        job_id=13, job_name="own-trap", command=command, node_name="test-local"
    )
    assert _wait_for_exit(executor, 13, launched.run_dir).exit_code == exit_code
    if "cleanup" in command:
        assert "cleanup" in executor.read_log(launched.run_dir)


def test_a_command_is_read_as_a_script_of_its_own(executor):
    """It sees no arguments, and an option that changes how bash parses takes
    effect for the lines after it, as in any script."""
    launched = executor.launch(
        job_id=14,
        job_name="script",
        command=(
            "echo \"args=$#\"\n"
            "shopt -s extglob\n"
            "case train.log in !(*.csv)) echo matched ;; esac"
        ),
        env={"MODE": "offline"},
        node_name="test-local",
    )
    assert _wait_for_exit(executor, 14, launched.run_dir).exit_code == 0
    assert executor.read_log(launched.run_dir).split() == ["args=0", "matched"]


@pytest.mark.parametrize("on_term, exit_code", [
    ("", 143),
    ("trap 'echo saved; exit 0' TERM\n", 0),
], ids=["default", "own-handler"])
def test_a_stopped_job_reports_how_its_command_ended(executor, on_term, exit_code):
    """TERM reaches the wrapper and the command alike. The wrapper outlives the
    command's clean-up and reports the command's status, not its own."""
    launched = executor.launch(
        job_id=15,
        job_name="stopped",
        command=(
            on_term
            + "(trap 'sleep 1; : > \"$NVIDB_JOB_DIR/flushed\"; exit 0' TERM\n"
            ": > \"$NVIDB_JOB_DIR/ready\"\n"
            "while :; do sleep 0.1; done)\n"
            "echo never"
        ),
        node_name="test-local",
    )
    run_dir = Path(launched.run_dir)
    deadline = time.time() + 10
    while not (run_dir / "ready").exists():
        assert time.time() < deadline, "the command never started"
        time.sleep(0.05)
    assert executor.terminate(run_dir=launched.run_dir, pid=launched.pid,
                              pgid=launched.pgid, grace=8)
    assert _wait_for_exit(executor, 15, launched.run_dir).exit_code == exit_code
    assert (run_dir / "flushed").exists()
    assert "never" not in executor.read_log(launched.run_dir)


def test_a_status_is_published_even_when_it_cannot_be_written_atomically(
    executor, tmp_path
):
    """A full disk breaks the write, not the reporting.

    The two-step publish is what a probe relies on to never read half a value,
    but when it cannot happen at all, an exit code written directly still beats
    the job looking as though its process disappeared.
    """
    _block_the_atomic_publish(tmp_path / "jobs" / "12")
    launched = executor.launch(
        job_id=12, job_name="nospace", command="exit 7", node_name="test-local"
    )
    assert _wait_for_exit(executor, 12, launched.run_dir).exit_code == 7


def test_the_probe_checks_liveness_before_it_reads_the_exit_code(tmp_path):
    """The order inside one probe is what keeps a finishing job from being lost.

    A job publishes its exit code from an EXIT trap and is gone a moment later.
    Read the file first and check the process second, and a job that finished
    between the two reads as "no exit code, no process" - the definition of
    vanished. Checked the other way round, a process seen dead has already
    written whatever it was going to write.
    """

    class RecordingTransport:
        name = "recorder"

        def __init__(self):
            self.commands = []

        def run(self, command, timeout=None):
            self.commands.append(command)
            return CommandResult(0, "", "")

    transport = RecordingTransport()
    JobExecutor(transport, job_root=str(tmp_path)).probe([(1, str(tmp_path / "1"))])

    script = transport.commands[-1]
    assert script.index("kill -0") < script.index("exit_code")


def test_the_probe_reports_free_space_where_jobs_are_written(executor):
    probe = executor.probe([])
    assert probe.disk_free_mb is not None
    assert probe.disk_free_mb > 0


def test_a_job_can_hand_back_a_result_payload(executor):
    command = (
        'printf \'{"accuracy": 0.91, "note": "done"}\' > "$NVIDB_JOB_DIR/result.json"'
    )
    launched = executor.launch(
        job_id=3, job_name="eval", command=command, node_name="test-local"
    )
    _wait_for_exit(executor, 3, launched.run_dir)
    assert executor.read_result(launched.run_dir) == {"accuracy": 0.91, "note": "done"}


def test_a_job_publishes_progress_through_its_status_file(executor):
    command = "\n".join(
        [
            'echo "epoch 1/3" > "$NVIDB_STATUS_FILE"',
            "sleep 1",
            'echo "epoch 2/3 loss 0.42" > "$NVIDB_STATUS_FILE"',
            "sleep 4",
        ]
    )
    launched = executor.launch(
        job_id=11, job_name="trainer", command=command, node_name="test-local"
    )
    time.sleep(0.5)
    assert executor.probe([(11, launched.run_dir)]).jobs[11].progress == "epoch 1/3"

    time.sleep(1.2)
    probe = executor.probe([(11, launched.run_dir)]).jobs[11]
    assert probe.progress == "epoch 2/3 loss 0.42"
    assert probe.alive is True
    executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)


def test_only_the_last_status_line_is_reported(executor):
    command = 'printf "old line\\nnewest line\\n" > "$NVIDB_STATUS_FILE"'
    launched = executor.launch(
        job_id=12, job_name="appender", command=command, node_name="test-local"
    )
    _wait_for_exit(executor, 12, launched.run_dir)
    assert executor.probe([(12, launched.run_dir)]).jobs[12].progress == "newest line"


def test_a_job_that_reports_nothing_has_no_progress(executor):
    launched = executor.launch(
        job_id=13, job_name="quiet", command="echo hi", node_name="test-local"
    )
    _wait_for_exit(executor, 13, launched.run_dir)
    assert executor.probe([(13, launched.run_dir)]).jobs[13].progress is None


def test_the_job_environment_describes_the_placement(executor):
    command = 'env | grep -E "^(NVIDB_|CUDA_VISIBLE_DEVICES)" | sort'
    launched = executor.launch(
        job_id=4,
        job_name="envcheck",
        command=command,
        gpu_ids=[0, 1],
        env={"MY_SETTING": "value with spaces"},
        node_name="node-x",
    )
    _wait_for_exit(executor, 4, launched.run_dir)
    log = executor.read_log(launched.run_dir)
    assert "CUDA_VISIBLE_DEVICES=0,1" in log
    assert "NVIDB_JOB_ID=4" in log
    assert "NVIDB_NODE=node-x" in log
    # The status file is how a job reports progress, so it must be advertised.
    assert "NVIDB_STATUS_FILE=" in log


def test_a_command_with_awkward_quoting_survives_the_trip(executor):
    command = """python3 -c 'print("quotes \\" and $dollar and \\'\\''single\\'\\''")'"""
    launched = executor.launch(
        job_id=5, job_name="quoting", command=command, node_name="test-local"
    )
    probe = _wait_for_exit(executor, 5, launched.run_dir)
    assert probe.exit_code == 0
    assert 'quotes " and $dollar and' in executor.read_log(launched.run_dir)


def test_a_multi_line_command_runs_as_a_script(executor):
    command = "\n".join(
        [
            "total=0",
            "for i in 1 2 3; do",
            "  total=$((total + i))",
            "done",
            'echo "total=$total"',
        ]
    )
    launched = executor.launch(
        job_id=6, job_name="script", command=command, node_name="test-local"
    )
    _wait_for_exit(executor, 6, launched.run_dir)
    assert "total=6" in executor.read_log(launched.run_dir)


def test_relaunching_a_live_job_adopts_it_instead_of_running_it_twice(executor):
    """The transport retries a command whose channel died mid-flight.

    If that retry reached a node which had already started the job, the queue
    would end up with two copies of the same training run and a record of only
    one of them.
    """
    launched = executor.launch(
        job_id=20,
        job_name="long",
        command='echo started; sleep 30',
        node_name="test-local",
    )
    assert launched.adopted is False
    time.sleep(0.4)

    again = executor.launch(
        job_id=20, job_name="long", command="echo started; sleep 30", node_name="test-local"
    )
    assert again.adopted is True
    assert again.pid == launched.pid
    assert again.run_dir == launched.run_dir

    # One process, one "started" line: the second call started nothing.
    log = executor.read_log(launched.run_dir)
    assert log.count("started") == 1
    assert executor.probe([(20, launched.run_dir)]).jobs[20].alive is True
    executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)


def test_a_finished_job_can_still_be_launched_again(executor):
    """A deliberate requeue uses a fresh attempt directory."""
    launched = executor.launch(
        job_id=21, job_name="short", command="echo run-one", node_name="test-local"
    )
    _wait_for_exit(executor, 21, launched.run_dir)

    again = executor.launch(
        job_id=21, job_name="short", command="echo run-two", node_name="test-local", attempt=2
    )
    assert again.adopted is False
    assert again.pid != launched.pid
    _wait_for_exit(executor, 21, again.run_dir)
    log = executor.read_log(again.run_dir)
    assert "run-two" in log and "run-one" not in log  # the log was reset


def test_replaying_a_finished_attempt_preserves_its_result_and_log(executor):
    launched = executor.launch(job_id=81, job_name="short", command="echo original")
    _wait_for_exit(executor, 81, launched.run_dir)
    again = executor.launch(job_id=81, job_name="short", command="echo duplicate")
    assert again.adopted
    assert again.pid == launched.pid
    assert executor.read_log(again.run_dir).strip() == "original"


def test_concurrent_launch_replays_start_one_process(executor):
    from concurrent.futures import ThreadPoolExecutor
    def launch():
        return executor.launch(job_id=82, job_name="race", command="echo started; sleep 30")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: launch(), range(2)))
    try:
        assert first.pid == second.pid
        assert sorted([first.adopted, second.adopted]) == [False, True]
        assert executor.read_log(first.run_dir).count("started") == 1
    finally:
        executor.terminate(run_dir=first.run_dir, pid=first.pid, pgid=first.pgid)


def test_cancelling_without_a_pid_seals_the_attempt_before_a_late_launch(executor):
    run_dir = executor.run_dir(83)
    assert not executor.terminate(run_dir=run_dir, pid=None)
    replay = executor.launch(job_id=83, job_name="cancelled", command="echo must-not-run")
    assert replay.pid is None
    assert executor.read_log(run_dir) == ""


def test_cancelling_without_a_pid_finds_an_already_started_process(executor):
    launched = executor.launch(job_id=84, job_name="lost reply", command="echo ready; sleep 30")
    try:
        deadline = time.monotonic() + 5
        while "ready" not in executor.read_log(launched.run_dir):
            assert time.monotonic() < deadline
            time.sleep(.05)
        assert executor.terminate(run_dir=launched.run_dir, pid=None)
        assert _wait_for_exit(executor, 84, launched.run_dir).exit_code != 0
    finally:
        executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)


def test_an_interrupted_claim_never_reexecutes_the_same_attempt(executor):
    from pathlib import Path
    run_dir = Path(executor.run_dir(85))
    run_dir.mkdir(parents=True)
    (run_dir / "launch.claimed").touch()
    replay = executor.launch(job_id=85, job_name="interrupted", command="echo duplicate")
    assert replay.adopted
    assert replay.pid is None
    assert not (run_dir / "run.sh").exists()


def test_requeued_attempts_use_distinct_run_directories(executor):
    assert executor.run_dir(22, 1).endswith("/22")
    assert executor.run_dir(22, 2).endswith("/22-attempt-2")


def test_reaping_kills_a_leftover_process_but_only_the_right_one(executor):
    """The cleanup runs long after the fact, when the pid may belong to anyone."""
    launched = executor.launch(
        job_id=30, job_name="leftover", command="sleep 30", node_name="test-local"
    )
    time.sleep(0.3)

    # A pid that is alive but is not this job: an unrelated process, which the
    # node has every right to have started since.
    import subprocess

    stranger = subprocess.Popen(["sleep", "30"])
    try:
        assert executor.reap(run_dir=launched.run_dir, pid=stranger.pid) is False
        assert stranger.poll() is None  # untouched
    finally:
        stranger.kill()
        stranger.wait()

    assert executor.reap(
        run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid
    ) is True
    probe = _wait_for_exit(executor, 30, launched.run_dir)
    assert probe.alive is False
    # Reaping something already gone is a no-op, not an error.
    assert executor.reap(run_dir=launched.run_dir, pid=launched.pid) is False


def test_probe_does_not_adopt_a_reused_pid(executor):
    import subprocess
    from pathlib import Path

    stranger = subprocess.Popen(["sleep", "30"])
    run_dir = Path(executor.run_dir(31))
    run_dir.mkdir(parents=True)
    (run_dir / "pid").write_text(str(stranger.pid))
    try:
        probe = executor.probe([(31, str(run_dir))])
        assert probe.jobs[31].alive is False
        assert stranger.poll() is None
    finally:
        stranger.kill()
        stranger.wait()


def test_a_missing_workdir_fails_the_job_instead_of_hanging(executor):
    launched = executor.launch(
        job_id=7,
        job_name="badcwd",
        command="echo never",
        workdir="/definitely/not/here",
        node_name="test-local",
    )
    assert _wait_for_exit(executor, 7, launched.run_dir).exit_code == 127


def test_a_running_job_can_be_terminated(executor):
    launched = executor.launch(
        job_id=8, job_name="sleeper", command="sleep 120", node_name="test-local"
    )
    time.sleep(0.5)
    assert executor.probe([(8, launched.run_dir)]).jobs[8].alive is True

    assert executor.terminate(
        run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid
    ) is True
    deadline = time.time() + 10
    while time.time() < deadline:
        if not executor.probe([(8, launched.run_dir)]).jobs[8].alive:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the job was still alive after SIGTERM")


def test_the_probe_reports_the_process_group_table(executor):
    launched = executor.launch(
        job_id=9, job_name="sleeper", command="sleep 5", node_name="test-local"
    )
    time.sleep(0.4)
    probe = executor.probe([(9, launched.run_dir)])
    assert probe.process_groups
    # The job's own pid must appear, which is what lets GPU processes be
    # attributed to the job that owns them.
    assert launched.pid in probe.process_groups
    executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)


def test_probing_an_unknown_job_reports_nothing_rather_than_failing(executor, tmp_path):
    probe = executor.probe([(99, str(tmp_path / "missing"))])
    assert probe.jobs[99].alive is False
    assert probe.jobs[99].exit_code is None


def test_timeout_request_is_recorded_and_does_not_reclassify_a_finished_job(executor):
    from pathlib import Path
    launched = executor.launch(job_id=71, job_name="timeout", command="sleep 30")
    try:
        assert executor.request_timeout(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)
        probe = _wait_for_exit(executor, 71, launched.run_dir)
        assert probe.timed_out
        assert probe.exit_code != 0
    finally:
        executor.terminate(run_dir=launched.run_dir, pid=launched.pid, pgid=launched.pgid)
    finished = executor.launch(job_id=72, job_name="finished", command="true")
    _wait_for_exit(executor, 72, finished.run_dir)
    assert not executor.request_timeout(run_dir=finished.run_dir, pid=finished.pid, pgid=finished.pgid)
    assert not (Path(finished.run_dir) / "timeout").exists()
