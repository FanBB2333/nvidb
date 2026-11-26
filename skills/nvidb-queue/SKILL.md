---
name: nvidb-queue
description: Run GPU work on the user's own cluster through the nvidb job queue instead of starting it by hand. Use whenever a task needs a GPU, needs to run on a remote machine, is long-running, or must survive this session ending - training, evaluation, inference sweeps, dataset preprocessing, benchmarks. Also use to check what is running, read a job's output or result, wait for one to finish, or find out why one failed. Do NOT use for short local commands that need no GPU.
license: MIT
compatibility: Designed for Claude Code, Codex, and any Agent Skills-compatible tool.
metadata:
  author: L1ght
  version: "1.0"
  requires:
    bins: ["nvidb"]
  cliHelp: "nvidb queue --help"
---

# nvidb queue

`nvidb` schedules GPU jobs across the user's own machines. Its state lives in one
SQLite file (`~/.nvidb/queue.db`), which is the point: several agent sessions
coordinate through that file alone, without talking to each other and without
any of them needing to stay alive.

`nvidb q` is a short alias for `nvidb queue`; both forms expose the same command
tree. The examples below use the full spelling for clarity.

That file may be on another machine. When `~/.nvidb/queue.yml` has a `remote:`
section, every command below is forwarded to the queue host and behaves
identically — same output, same exit codes — so nothing here changes. It does
mean jobs keep being dispatched after this session ends, not merely the ones
already running.

**Never start GPU work with a bare `ssh ... python train.py &`.** A job started
that way is invisible to every other session, holds no reservation, and is lost
when its SSH connection drops. Submit it to the queue instead.

## The rule

| Situation | What to do |
| --- | --- |
| Needs a GPU | `nvidb job submit` |
| Runs on a remote machine | `nvidb job submit` |
| Takes more than a minute or two | `nvidb job submit` |
| Must outlive this session | `nvidb job submit` |
| Short local command, no GPU | run it directly |

## Always use `--json`

Every command prints one JSON document with `--json`. Parse that; do not scrape
the human tables, which adapt their columns to the data.

## Submitting

Put the command last, after `--`, or pass it as one quoted string:

```bash
nvidb job submit --json --name train --vram 20G -- python train.py --epochs 10
```

Key options:

- `--vram 20G` — state a realistic peak estimate **per GPU**. The default
  `exclusive` mode gives each GPU to one queue job and permits omitting this
  estimate; detected external GPU processes block exclusive placement. In
  `shared` mode an explicit positive estimate is required, even if
  `default_vram` is configured. The reservation guides placement; it does not
  enforce a memory limit. CPU-only work (`--gpus 0`) needs no GPU reservation.
- `--gpus N` — GPUs required, default 1 (or the number of `--gpu-ids`). Use
  `--gpus 0` for CPU-only work.
- `--node <name>` — pin to one machine; prefix matches, so `--node gpu-node` works.
  Leave it off unless the job genuinely needs that machine (its data is there,
  it needs that GPU's memory); the scheduler places it better than you can.
  A server-level `gpu_ids: [0, 1]` allowlist is applied automatically to new
  placements and must not be treated as hiding the node's other cards.
- `--pool <name>` — run on any card in a named GPU pool, across nodes; the card
  is chosen when the job starts. Use it instead of `--node` when the job needs
  "one of these machines" (its environment or data exists on each of them).
  `nvidb queue pools --json` lists the pools, their member cards and their jobs.
  It cannot be combined with `--node` or `--lane`. Pools are configured by the
  user under `queue.pools`; do not invent one.
- `--gpu-ids 4,5,6,7` — run on exactly these cards of `--node` (required), as
  `nvidia-smi` numbers them; the order becomes `CUDA_VISIBLE_DEVICES`. Use it
  only when the user names the cards, or the work must sit on particular cards
  (for example, because of how they are linked over PCIe). The job waits for those cards and
  never takes others. It cannot be combined with `--pool` or `--lane`.
- `--note "..."` — **write one.** Say what the job is for and what would make it
  a success. Another session, or the user in a week, reads this to understand
  why the job exists. `--name` is a label; the note is the explanation.
- `--after 12,13` — run only after those jobs complete **successfully**. This is
  how to build a pipeline and then exit: the ordering lives in the database, not
  in your session. If a dependency ends any other way — failed, cancelled, timed
  out — the dependent is **held**, not failed: it stays pending, keeps its place
  and its note, and waits for a person. Nothing cascades.
- `--after-any 12` — run once job 12 *finishes*, whatever the outcome. Use this
  when the next step should look at the wreckage rather than skip it.
- `--timeout SECONDS` — stop an overrunning job. A node agent enforces this
  locally for the jobs it started, with SIGTERM and, after five seconds,
  SIGKILL for remaining process group members. Jobs the queue host placed need
  a controller tick and a reachable node; an unreachable overdue job stays
  running until its outcome is known.
- `--retries N` — restart if the process vanishes (node reboot, OOM killer).
  Do not use it for jobs that are not safe to run twice.
- `--workdir '~/proj'` — use a directory under the execution node's home.
  Quote `~` so the submitting shell does not expand it; absolute paths are
  preserved. The project, data and environment must already exist on that node.
  nvidb transfers the command or `--script` contents, not those files.
- `--env KEY=VALUE`, `--priority N`, `--tag`.
- `--script FILE` — use a local file's contents as the command body. Best for
  anything multi-line; write the script, then submit it.
- `--wait` — block until the job finishes. Only when you truly cannot proceed
  without the result. It ties up your session for the job's whole runtime.

Identify yourself so the user can tell whose jobs are whose:

```bash
export NVIDB_SUBMITTER="claude-code:refactor-dataloader"
```

## Watching

```bash
nvidb queue status --json     # nodes, per-GPU budgets, jobs, open alerts
nvidb job ls --json --active  # pending and running only
nvidb job show 12 --json      # one job in full, including its events
nvidb job logs 12 -n 200      # its output
nvidb job wait 12 13 --json   # block until both finish (see the exit codes below)
```

Read commands refresh from the nodes themselves (rate-limited), so a plain
`nvidb job show` is current. Add `--no-tick` for a pure database read when
polling in a tight loop.

`nvidb job wait` exits **0** when everything completed, **1** when a job ended
badly, and **2** when `--timeout` ran out with work still going. Two is not a
failure: the job is still running and can be waited on again. Do not report a
timeout to the user as a failed job.

## Lanes: running a sequence on one GPU

A **lane** is one GPU and the order it runs its jobs in, stored in the database.
Use a lane whenever several jobs must run one after another on the same card —
a sweep, a set of arms, anything where the second job would otherwise fight the
first for memory. It is named `<node>:<gpu>`, and prefix matching works.

```bash
nvidb queue lanes --json                    # every GPU: what it runs now, what is next
nvidb queue lane lab1:0 --json              # one lane's queue, in running order
nvidb job submit --lane lab1:0 --vram 20G -n arm-a "bash run.sh"
```

Submitting to a lane appends to it. The lane runs its jobs strictly in order,
one at a time, starting the next the moment the previous one exits.

**Prefer a lane over an `--after` chain for same-GPU sequencing.** A chain says
"B must succeed after A"; a lane says "this card runs A then B". They differ when
something goes wrong: cancelling a job in a lane just lets the next one start,
while cancelling a link in a chain holds everything behind it for a decision.
Keep `--after` for genuine data dependencies, especially across machines.

Reordering is a local database write, so it is instant and works while the node
is unreachable or busy:

```bash
nvidb queue lane lab1:0 move 1419 --to head       # run this one next
nvidb queue lane lab1:0 move 1419 --before 1417
nvidb queue lane lab1:0 swap 1417 1419
nvidb queue lane lab1:0 skip                      # send the next job to the back
nvidb queue lane lab1:0 assign 1421 --at head     # move a job into this lane
nvidb queue lane lab1:0 pause                     # stop starting new jobs here
nvidb queue lane lab1:0 resume
```

Positions are 1-based over the *queued* jobs, so `--to 1` means "next to run".
A running job cannot be reordered — cancel it if it must stop.

`pause` never touches what is already running: the lane finishes its current job
and then stops. That is what makes it safe to pause a lane in order to rearrange
what comes after it.

A lane stops rather than stepping over a problem. If its next job is held, or
its card is full of work the queue did not start, the whole lane waits and
`blocked` in `nvidb queue lanes --json` says which it is. That is deliberate:
the printed order is a promise about what runs next.

### The node agent

Each node has an nvidb process of the queue's living on it, the node agent. It
starts every job whose node is already decided — every job of a lane, and every
job pinned with `--node`, in a pool on a single node, or in a single-node queue —
as its own child. That is why a lane starts its next job the instant the
previous one exits, and why work keeps going while the queue host (say, a
laptop) is asleep: the whole lane, with its dependencies, is already on the
node. A dependency on a job of the same node is met there; one on another node
waits for the queue host. A job that names no GPUs gets them from the agent as
it starts.

It looks after itself: it is started when its node has work, adopts jobs
already running if it is restarted, is started again by the user's cron after a
logout or reboot (a tagged crontab line, removed when it goes idle), and exits
once nothing is left for it to start. You should not normally need to touch it.
When a lane is not moving and you want to know whether the node's side is alive:

```bash
nvidb queue lane lab1:0 runner --json       # up? what is it running? what is on the node?
nvidb queue lane lab1:0 runner restart      # never touches the jobs it started
nvidb job ls --here                         # on the node: what it holds and runs
nvidb job ls --here --remote lab1           # the same, asked from here
```

`--remote HOST` runs any queue or job command on another machine against that
machine's own queue (`nvidb queue status --remote lab1 --no-tick`), without
changing where this machine's commands go.

Editing, reordering or cancelling a job the node already holds changes it on
the node first; if the node started it a moment before, the change is refused
and the job shows as running. While the node is unreachable such edits and
moves are refused; a cancel is recorded at once and finished when the node
answers.

## Reporting progress from inside a job

A job can publish a status line by writing `$NVIDB_STATUS_FILE`; only the last
line is read, so overwrite it. This is what makes a long run watchable without
tailing its log, and it is worth adding to any script that loops:

```python
import os
with open(os.environ["NVIDB_STATUS_FILE"], "w") as handle:
    handle.write(f"epoch {epoch}/{total} loss {loss:.3f}")
```

```bash
echo "step $i/$n" > "$NVIDB_STATUS_FILE"
```

Every job also gets `CUDA_VISIBLE_DEVICES` set to its allocation, plus
`NVIDB_JOB_ID`, `NVIDB_JOB_NAME`, `NVIDB_NODE` and `NVIDB_JOB_DIR`.

## Passing results between sessions

A job that writes `$NVIDB_JOB_DIR/result.json` has that payload collected on
completion. Any later session reads it back:

```bash
nvidb job result 12 --json
nvidb job result 12 --set '{"chosen_lr": 1e-4}'   # or write one directly
```

Use this for anything a later step needs — a metric, a checkpoint path, a
decision. It survives your session ending, which a variable in your context does
not.

## When something fails

Failures become **alerts** in the queue, classified by what happened:
`job_failed` (non-zero exit), `job_lost` (process vanished), `job_timeout`,
`job_overdue` (runtime limit passed but the node cannot confirm the outcome),
`job_held` (a prerequisite ended badly, so this job is parked for a decision),
`job_unschedulable` (no GPU in the cluster could ever hold it), `launch_failed`,
`node_down`, `node_disk_low` (the node cannot write job output any more),
`job_retried`.

A `job_lost` alert says whether processes from the job's own process group are
still running: its wrapper died, but the work it started did not. Nothing is
killed for you - look before deciding, because that is usually a training run
still making progress.

```bash
nvidb queue alerts --json            # what needs attention
nvidb queue alerts --detail          # with the captured stderr
nvidb queue ack 3                    # once it is understood
```

`nvidb queue alerts` exits non-zero while anything is unacknowledged, so it is a
cheap health check to run before reporting to the user.

A failed job carries the tail of its stderr, so `nvidb job show 12 --json` gives
you the traceback without another SSH round trip. Diagnose from that first;
only fetch more with `nvidb job logs` if you need earlier output.

### Held jobs

A job whose prerequisite was cancelled, failed or timed out is **held**: still
pending, still in place, going nowhere until someone decides what it should have
waited for. `nvidb job ls --held` lists them and `nvidb job show` explains each
one. Three ways out, and the right one depends on what the user meant:

```bash
nvidb job release 1418                              # run it without the dead prerequisite
nvidb job edit 1418 --drop-after 1404 --add-after 1415   # reattach it to the re-run
nvidb job cancel 1418                               # it is genuinely moot now
```

Prefer `edit` over resubmitting. Resubmitting loses the note, the queue position
and the original submitter; editing keeps all three. Never release a job whose
prerequisite produced the input it reads — releasing it makes it run against
missing or stale data. Check what it consumes first, and when it is not obvious,
ask the user rather than guessing.

**Do not acknowledge an alert the user has not seen.** Acknowledging is the
user's signal that they have dealt with it. Report the failure, and only ack
when they say so or when you have actually fixed the cause.

## Capacity, and why a job is waiting

Check the queue's allocation mode before interpreting free memory. In default
`exclusive` mode each GPU runs at most one queue job, and detected external GPU
processes prevent new exclusive placements. Increasing `max_jobs_per_gpu` or
lane concurrency does not override exclusive mode.

In explicitly configured `shared` mode, schedulable memory is:

```
free = total − memory used by processes the queue did not start − reservations − headroom
```

Each GPU job must supply a positive `--vram` estimate; underestimating a later
peak can still cause OOM. Existing allocations keep their recorded mode until
that attempt finishes. A pending job may be waiting for an exclusive card,
VRAM, a slot, a pinned GPU, dependencies or a hold. Read its waiting reason and
node state before treating `free_mb` as available capacity.

A request no GPU in the cluster could ever hold — more GPUs than any node has,
or more VRAM than the largest card — fails immediately with `job_unschedulable`
rather than waiting forever. If that happens, the reservation was wrong, not the
cluster.

## What is actually on the GPUs

These are the user's own workstations and they run plenty of work nobody
submitted through the queue. `nvidb queue nodes` reports the whole card, not
just the queue's share (cards outside a server's `gpu_ids` are left out, as in
`queue status`, unless one of the queue's jobs is still on them):

```bash
nvidb queue nodes --json      # per-GPU memory, utilisation and every process
nvidb queue nodes --procs     # same, as a table with a PID/USER/MEM/OWNER row each
```

Per GPU: `mem_used_mb` / `mem_total_mb` / `mem_used_percent` and `util_percent`
describe the card itself; `external_mem_mb` (+ `external_procs`) is what the
queue does not manage, `queue_mem_mb` is what its own jobs hold right now, and
`reserved_mb` is what it has promised them. `processes[]` names them all, each
with `managed` and, when the queue started it, `job_id`. Another machine's
queue may share the node: its jobs' processes carry `queue` (`host:id`), and
`external_mem_mb` charges each of its reservations in full until the job grows
into it.

**Read `util_percent` and `external_mem_mb` before telling the user a machine is
free.** A GPU at 99% utilisation with no queue jobs on it is busy with the
user's own work. Detected external GPU processes block exclusive placement;
shared placement still depends on the memory and slot budgets.

Some GPUs report `"attribution": "blind"`: their driver (WSL) accounts for none
of the memory in use, either naming no processes or naming them without memory
figures. The foreign/queue split there is inferred from reservations, not
measured, so treat it as approximate.

## Jobs that ran on this machine

When this session runs on a GPU node, `--here` lists what ran on it, whichever
machine's queue launched it. It reads the node's own job directories; no
database, no network:

```bash
nvidb job ls --here --json
nvidb job show --here 12 --json   # add --queue <host or id> if two queues used id 12
nvidb job logs --here 12 -n 100
```

It is read-only: cancel or change a job through the queue that launched it
(`queue_host` in the JSON). `nvidb queue role --json` says which queue this
machine's commands use and which queues run jobs here.

## Managing

```bash
nvidb job cancel 12          # kill the remote process group
nvidb job requeue 12         # run a finished job again
nvidb job edit 12 --vram 19G # change a pending job's reservation in place
nvidb job edit 12 --command 'python evaluate.py --limit 200' --no-tick --json
nvidb job edit 12 --script evaluate.sh --no-tick --json
nvidb job note 12 --append "loss plateaued at epoch 30"
nvidb job priority 12 5      # dispatch earlier (bare number sets, +1/-2 adjust)
nvidb job priority 12 --up 2 # move a pending job two slots earlier instead
nvidb queue drain gpu-node        # stop scheduling onto a node (`resume` undoes it)
nvidb queue ignore offline-node   # do not probe, schedule, or normally display it
nvidb queue unignore offline-node # restore it (`nodes --include-ignored` finds hidden nodes)
```

Cancelling is destructive and discards work in progress. **Confirm with the user
before cancelling a job you did not submit** — another session may be waiting on
it.

Cancellation returns before its five-second TERM-to-KILL grace period ends.
Cleanup follows verified children even if their wrapper has exited. Check the
node before reporting its GPU free; if cleanup cannot verify process identity,
inspect the attempt directory's `cleanup.log` instead of signalling an old PID.

Use `job edit --vram` when a pending reservation was estimated incorrectly.
It preserves the job's queue/lane position, note and submitter, and immediately
runs a scheduler pass unless `--no-tick` is given. It refuses running jobs
because their placement is already active. Lower a reservation only with
evidence that the workload fits; the reservation is not an enforced memory
limit, so underestimating it can oversubscribe a GPU and cause an out-of-memory
failure.

Draining and ignoring are different. A drained node is still probed so jobs
already running there can finish. Ignore an unavailable node only when it has no
running queue jobs; it then disappears from normal status/TUI views and makes no
SSH connections until it is unignored.

Use `job edit --command '...'` or `job edit --script FILE` to replace a
pending job's command. `--script` reads a local UTF-8 file, including
when the queue host is remote. The two options are mutually exclusive. The job
keeps its ID, dependencies, lane position, environment, working directory and
notes; a command-only edit also keeps any dependency hold. `--no-tick` avoids
starting a scheduling pass after the edit. The command change is recorded in a
`job_command` event with the previous and replacement text.

Running and finished jobs refuse command edits. A pending job its node's agent
holds is edited on the node first, and refused if the node started it a moment
before or cannot be reached right now: it may be starting there. Do not work
around this guard by changing the database directly.

## Things to avoid

- Starting GPU work over raw SSH. It is invisible to the scheduler and to every
  other session.
- Assuming free memory permits sharing. Exclusive mode admits one queue job
  per card; shared GPU jobs require a positive `--vram` estimate. Do not change
  the user's allocation mode just to make a job start sooner.
- Pinning with `--node` out of habit. It defeats the scheduler and leaves jobs
  queued behind a busy machine while another sits idle. If the job only needs
  one of a few machines, submit it to a `--pool` that covers them. The same
  goes for `--gpu-ids`: a job pinned to busy cards waits while others sit idle.
- Polling `nvidb job ls` in a tight loop. Use `nvidb job wait`, or poll with
  `--no-tick` and a sleep.
- Acknowledging alerts to make the output look clean.

## More

`nvidb queue --help`, `nvidb job submit --help`, and `docs/queue.md` in the
nvidb repository cover the rest: the TUI (`nvidb queue`), the optional notification daemon
(`nvidb queue daemon`), the event log (`nvidb queue events --since <id>`, for
catching up on what happened while you were not running), the keeper that keeps
a queue host scheduling (`nvidb queue keeper status`), consistent database
snapshots (`nvidb queue backup --json`), and the `queue:` settings in
`~/.nvidb/config.yml` or `~/.nvidb/queue.yml`.

## 1.10.0 recovery and upgrade behavior

Back up the queue database before upgrading the queue host, restart its keeper
or daemon, and update the clients that use it. Avoid mixing old and new
controllers. Existing job IDs, attempts, dependencies and lane positions remain
in place; node runners receive updated code during the next controller sync.
The client and queue host support Linux/macOS with Python 3.9+. GPU execution
nodes require Linux or WSL2 with NVIDIA support, Python 3.9+, SSH, a POSIX shell,
Bash and standard Unix tools; native Windows nodes are not supported.

An ordinary launch with a lost acknowledgement keeps its original placement
and attempt for reconciliation. Do not submit a replacement merely because the
launch response was lost; the original command may already be running.

If a node agent restarts while a timed-out group is alive but its job wrapper
cannot be identified, it leaves the group alone and keeps its cards reserved.
Check the remaining work and the agent's `agent.log` (in its spool under
`~/.nvidb/spool/`) before cancelling; do not blindly kill an old process-group
ID or remove its claim.

An unreachable job past its runtime limit remains `running` with a deduplicated
`job_overdue` warning until node evidence arrives. Do not requeue it merely
because its wall-clock runtime exceeded the limit. Obsolete dependency holds
clear automatically, including outside a lane's staging window; dependencies
and positions are preserved.

`nvidb job cancel ID --no-tick --json` cancels only the requested jobs without
an extra scheduling tick. JSON parse errors also return JSON (exit status 2).
`keeper stop` disables automatic ensure until an explicit start/restart.
`--no-tick` reads do not restart the keeper. macOS supports
`nvidb queue keeper install --launchd --start --json`; changing the installed
manager is separate from editing the queue.

Lane concurrency changes apply to future starts without stopping current jobs.
Agent restarts adopt running jobs whose process identity can be verified.
From 1.11.0 on, each node's lane runners are taken over by its node agent on
the first scheduler pass that reaches it; `lane_lookahead` is ignored.

`job cancel ID... --no-tick --json` can cancel unstaged runner lane
jobs locally during a tick. It does not contact nodes or change other jobs.
Staged/running jobs, free-pool jobs and lanes without a runner still need the
scheduler lease. An older active controller also requires that lease until it
exits or is restarted; `--no-tick` does not bypass this protection.
