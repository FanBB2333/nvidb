# Proposal: dispatch node-bound work while the queue host is offline

Status: implemented for 1.11.0 on branch `feat/offline-dispatch` (2026-11-26), on top of `main`
at 998f392; see docs/queue.md for the behaviour as built. Written against `main` at 6b265a6
(1.10.1 plus unreleased work) on 2026-11-26.

Where the implementation differs from the text below:

- The amend protocol reuses the full sync (`build_sync_command`) instead of a separate
  `build_amend_command`: the controller builds the node's specs as they will be after the change,
  syncs them under `spool.lock`, and commits only if the attempt was not claimed.
- The agent, not `node_sync`, maintains its crontab line: it installs it on start and removes it
  under the spool lock as it exits idle or stops, so a sync and an exit never race over it.
- An unreachable cancel leaves an `orphans` row with `pid = NULL`; on reconnect the existing
  reap path seals the attempt under its launch lock (`cancelled` marker), which the agent and
  `run.sh` both honour, and stops it if it already started.
- A drained node is handed no new work; what it already holds stays there, paused.

## What is wanted

Raised by the user on 2026-11-26. A chain of jobs was submitted from a laptop that hosts the
queue. Every later step was a fixed script already in the queue, with its order and
dependencies recorded, yet the laptop had to stay awake until the last two jobs had been
started. The user's expectation: the queue, or at least the part of it that concerns a server,
is kept on that server. A process resident there would then start each job when its turn
comes, for as long as there is work, without the machine that submitted it.

## The case

- **Queue host.** A laptop runs the queue: `queue.db`, a launchd keeper, `gpu_mode: shared`,
  `lane_lookahead` at its default of 1. No `remote:` is configured.
- **Node A.** It has a 32 GB card (lane `A:0`) and a 72 GB card (lane `A:1`).
- **Node B.** It trains a model in rounds.

What was queued:

- **Lane `A:1`.** Evaluation X1 is running with a 50 GB reservation. Evaluation X2, also 50 GB,
  is queued behind it, and every dependency of X2 has completed.
- **Lane `A:0`.** The lane is idle. Evaluation Y (24 GB) waits `--after` C. C is a CPU-only
  free-pool job running on node A: it polls node B until the last round has been written, then
  copies it to node A.

Both lane runners reported only their current job, with `queued: []`. So two starts needed the
laptop:

- Y could start only at a scheduler pass after C exited.
- X2 could start only at a scheduler pass after X1 exited.

Jobs that were already running were not affected.

## The current architecture

- **The queue is one SQLite file on one machine.**
  - Whichever machine runs a queue command uses its own `queue.db`, unless `remote:` forwards
    the command to another machine.
  - Every placement decision is made in a scheduler pass, which reads and writes that file.
- **A pass runs only when some client or the keeper runs one.**
  - Commands refresh from the nodes, rate-limited.
  - The keeper runs the daemon. On macOS the keeper is a LaunchAgent, which "does not keep a
    sleeping computer awake" (`docs/queue.md`).
- **Nodes have nothing installed.**
  - The controller launches each job over SSH with `setsid`, so a job outlives the client.
  - The job's directory records `pid`, `pgid`, the `exit_code` with its finish time, `job.json`,
    and, for a cancelled job, a cancel marker.
  - Free-pool jobs are started directly by the controller during a pass.
- **A lane is a per-GPU order kept in `queue.db`.**
  - It is driven by a lane runner (`runner_agent.py`). The runner is a stdlib Python process
    shipped inline over SSH and resident on the node.
  - The runner owns the lane's spool and starts staged specs as its own children, one at a time
    for a lane with concurrency 1.
  - Before each start, it checks the cards' real free memory with `nvidia-smi` and the node
    ledger (`_maybe_start_locked`, `admit`).
  - It enforces timeouts locally, and exits after `lane_idle_exit` (900 s) with nothing to run.
- **The controller hands each runner a window of pending jobs.**
  - The window is `_lane_specs` with `_lane_window`: `max(lane_lookahead, concurrency)` jobs.
  - A staged run directory is a durable reservation, charged in `_gpu_budgets` until
    reconciliation proves the attempt finished.
  - Everything behind the window exists only in `queue.db`.
- **Dependencies are evaluated only by the controller.**
  - `--after` and `--after-any` are checked in `_gate` through `_dependencies_ready`, which
    reads the dependencies' states from `queue.db`.
  - A runner spec carries no dependency information.

## Why the queue stopped

### 1. Dispatch lives with the queue host

- Only a scheduler pass can stage new lane work, start a free-pool job, release a dependency or
  raise an alert.
- With the queue on a laptop, nothing beyond what was already handed to the nodes moves while
  the laptop sleeps or is offline.
- Running jobs, already-staged lane jobs and their timeouts continue, because they are local
  to the node.

### 2. Shared-mode staging charges a serial lane twice

- `_lane_specs` stages the next pending job only if
  `_lane_has_room(lane, node, {node: _gpu_budgets(node, staging_lane=lane.name)}, ...)` holds.
- In `_gpu_budgets`, `reserved` is the running jobs' reservations plus every staged job's. The
  exemption for the lane being staged (`reserved = 0  # same-lane jobs run serially, never
  together`) is inside the `if exclusive:` branch only.
- In shared mode, the 72 GB card therefore showed roughly 72 − 50 − 0.5 (headroom) ≈ 21.5 GB
  free, below X2's 50 GB, so X2 was not staged while X1 ran.
- Nothing is protected by this. A concurrency-1 runner never starts a second job while one is
  running, and it checks real free memory and the ledger before every start anyway.
- The same arithmetic means that raising `lane_lookahead` does not help on a card where each
  job reserves more than half of it: every additional staged job adds its own reservation.

### 3. A dependency can only be released by the controller

- For Y, `_gate` returns `waiting` while C is still running.
- `_lane_specs` stops at the first job that cannot start (head-of-line), so lane `A:0` was
  handed nothing.
- The facts the decision needs were on node A itself: C ran there, and its run directory will
  hold its `exit_code`. The runner has no way to use them, because neither the spec nor the
  runner knows about dependencies.

### 4. An existing queue cannot be moved to a machine that stays on

- `docs/queue.md` ("Keeping the queue on a machine that stays on") describes how to set up a
  queue host on a server and point the laptop at it with `remote:`. That is the supported way
  to keep dispatching while the laptop is closed.
- It covers a new queue, not one with work already running. `node-roles.md` dropped
  `queue adopt` and any handover (decision of 2026-11-16), so a live queue has to be moved by
  hand:
  - Stop the old keeper first, so that two controllers never schedule the same jobs.
  - Copy the database (`queue backup` gives a consistent snapshot).
  - Rewrite the server list for the new host: servers reached through it by `proxyjump` lose
    that hop.
  - Keep `local_node_name` equal to the name its jobs and lanes are recorded under, because
    lane names embed node names and changing it strands those jobs.
  - Install a keeper there, and configure `remote:` on the laptop.
- In the case, node A, the obvious new host, already had a `queue.db` of its own, which a copy
  must not overwrite.

## Proposed design

The execution node does not have root access and has nothing pre-installed beyond Python 3.9+,
POSIX shell utilities and the NVIDIA driver. Instead of moving `queue.db` onto one central
server and keeping a permanent daemon there, each execution node keeps a persistent copy of the
slice of the queue that targets that node (**node spool**) and runs one demand-started,
self-exiting stdlib scheduler process (**node agent**) for as long as there is progressable work
on that node.

### 1. One node spool and one node agent per `(queue, node)`

Replace the per-lane `runner.py` processes on a node with a single node-level spool and agent
per `(queue_id, node)`:

```text
~/.nvidb/
  spool/q-<queue-id>/<node-slug>/   # flat queues omit q-<queue-id>/, matching job_root
    config.json                     # mode, headroom, limits, allowlist, placement, lanes
    queue.json                      # all synced pending specs for this node + deps map
    scripts/<job-id>-<attempt>.sh   # generated run.sh + manifest, content-addressed
    claimed/<job-id>-<attempt>.json # written atomically when the agent admits a job
    state.json                      # current, queued, held, finished, agent pid/version
    spool.lock                      # coordinates controller sync/amend with agent claims
    agent.lock                      # single-instance flock held by the live agent
    agent.py / supervisor.sh / ensure.sh
    agent.pid / agent.version / agent.log / stop
  jobs/q-<queue-id>/<id>/           # unchanged per-attempt run_dir
  ledger/                           # unchanged cross-queue reservation ledger
```

- **NFS-safe path.** Including `<node-slug>` inside the spool directory keeps nodes that mount a
  shared NFS `$HOME` from overwriting each other's queues or locks.
- **One poll instead of $N$.** On an 8-GPU machine, one `node_agent.py` runs one `nvidia-smi`
  and `ps` pass per interval instead of eight, and has the node-wide view needed to enforce
  `max_jobs_per_gpu`, `max_cpu_jobs_per_node`, dynamic card choice (`spread` / `pack`) and
  intra-node dependencies across lanes and non-lane jobs alike.
- **Script deduplication.** Each spec in `queue.json` carries `script_sha256`. `node_sync`
  transfers `scripts/<job-id>-<attempt>.sh` only when the file is absent or its hash changed, so
  periodic ticks do not re-upload large `--script` payloads for waiting jobs.

### 2. Full node-queue sync (`Synced` vs `Claimed`) without locking out edits

The reason `lane_lookahead` defaulted to `1` was that setting `job.run_dir` immediately forbade
`job edit --command`, `job edit --vram` and `lane assign`. Separating **queued in the node's
spool (`Synced`)** from **started by the node agent (`Claimed`)** removes that trade-off:

- **What gets synced.** Every `pending` job whose execution node is uniquely determined is
  synced to that node's spool on the first tick after submit:
  - lane jobs (`--lane`, when `lane.runner` is enabled);
  - node-pinned GPU jobs (`--node A`, with or without `--gpu-ids`);
  - node-pinned CPU jobs (`--node A --gpus 0`);
  - jobs in a `--pool` whose configured members all belong to one node, or any job when only one
    node is configured.
- **Static gate at sync, dynamic gate at start.** Syncing a job to `spool` checks only
  `_request_hold_reason` and `_impossible_reason` (whether the node's cards can ever fit the
  request's width and `vram_mb + headroom_mb`), never current free VRAM (`_lane_has_room`). If
  cards are temporarily full of queue or foreign work when the laptop closes, the specs are
  already on the node and start as soon as capacity frees up.
- **Editing, reordering and cancelling synced jobs.** `jobs.synced_node` records which node's
  spool currently holds a pending attempt:
  - When `synced_node` is `NULL`, `edit_job`, `lane_move`, `lane_assign` and `cancel` stay
    purely local SQLite transactions.
  - When `synced_node` names a reachable node, mutating commands acquire `spool.lock` on that
    node in one round trip and check `claimed/<job-id>-<attempt>.json` plus `pid` / `started` /
    `exit_code` in `run_dir`:
    - **Not claimed yet:** the node updates, reorders or withdraws the spec in `queue.json` (and
      `scripts/` if the command or manifest changed) before releasing `spool.lock`; the
      controller then commits the change in `queue.db`.
    - **Already claimed:** the node returns `ALREADY_CLAIMED` with `state.json`; the controller
      adopts the start into `queue.db` and refuses the edit (`cancel` proceeds to terminate the
      live process group as usual).
  - When `synced_node` is unreachable: `edit_job` and `lane_assign` refuse rather than creating
    a local command/reservation that disagrees with what the offline node may already be
    starting. `cancel` closes the record in `queue.db` and writes an `orphans` row carrying
    `run_dir` (with `pid=NULL`), so the first reconnect withdraws the spec under `spool.lock`
    and reaps any process started while offline, even across a later `requeue` or `purge`.

### 3. Shared-mode budget accounting and node-side admission

Both sides of the VRAM budget are corrected so serial chains stage freely while concurrent
allocations never oversubscribe a card:

- **Controller `_gpu_budgets` (planning across lanes and the multi-node free pool).**
  - A lane $L$ with concurrency $C$, running jobs $A_L$ and synced pending jobs $P_L$ can never
    run more than $C$ jobs at once.
  - Against other lanes and the opportunistic pool, $L$ charges at most
    $\min(|A_L| + |P_L|, C)$ job slots on its cards, and for VRAM charges the sum of the top-$C$
    per-GPU footprints across $A_L$ (`max(vram_mb, measured_mb)`) and the next $C$ runnable/waiting
    jobs of $P_L$ (`vram_mb`), instead of summing every queued job in $L$.
  - For the standard `concurrency = 1` serial lane (`A:1` in the case), `X1` (50 GB running)
    plus `X2..Xn` (50 GB queued) charges **1 slot and 50 GB**, never 100 GB+.
- **Node-side admission in `node_agent.py`.**
  - Before starting any job, `node_agent.py` holds `spool.lock` and `ledger.lock`, queries
    `nvidia-smi` and `ps` (each with a `10s` timeout), and reads **all** live entries in
    `~/.nvidb/ledger/` — both other queues' entries and **this queue's own live entries**
    (including pool jobs launched directly by the controller):
    - **Exclusive mode:** every target card must have `0` live ledger entries, `0` compute
      processes in `nvidia-smi`, and `0` jobs in `current` using that card.
    - **Shared mode:** every target card must have `< max_jobs_per_gpu` live jobs of this queue,
      and its schedulable memory must satisfy `effective_free >= vram_mb + headroom_mb`:
      ```text
      effective_free[i] = smi_free[i] - sum(
          max(0, entry.vram_mb - measured_mb(entry, i))
          for entry in all_live_ledger_entries_on_card(i)
      )
      ```
      Because `smi_free[i]` already subtracts `measured_mb` for all processes, subtracting only
      the unallocated remainder `max(0, vram_mb - measured_mb)` across **every** live ledger
      entry (same queue and foreign queues alike) accounts for recently started jobs that have
      not yet grown into their PyTorch/CUDA reservation without double-counting. On `blind`
      drivers (WSL, where `smi_used > 0` and per-process memory sums to `0`), it falls back to
      `mem_total_mb - max(smi_used_mb, sum_all_reservations_mb)`, matching
      `Scheduler._build_gpu_states`.
    - **CPU-only jobs (`gpus == 0`):** live CPU jobs of this queue on the node must be below
      `max_cpu_jobs_per_node`.
  - **Dynamic GPU choice on the node.** For `--node A --gpus K` jobs with neither `lane` nor
    `gpu_constraint`, `node_agent.py` filters `gpu_allowlist` to fitting cards and picks `K`
    using the configured `spread` or `pack` rank. `build_run_script` exports
    `CUDA_VISIBLE_DEVICES="${NVIDB_ASSIGNED_GPUS:-<static>}"`; at start, `node_agent.py` passes
    `NVIDB_ASSIGNED_GPUS`, writes the chosen `gpu_ids` into `job.json`, `claimed/` and `ledger`,
    and reports them in `state.json`.

### 4. Intra-node dependency evaluation (`--after`, `--after-any`) and local holds

- **Dependency table in `queue.json`.** Each spec carries `depends_on` and `depends_any`.
  `queue.json` includes a `deps` map for every upstream id referenced by any spec in the spool:
  - `{"local": true, "run_dir": "<path>", "owner": "<owner>"}` when the upstream job is running
    or queued on this same node;
  - `{"local": false, "terminal": true, "state": "completed"}` when already settled in
    `queue.db`;
  - `{"local": false, "terminal": false, "state": "running"|"pending"}` when the upstream lives
    on another node or is unplaced.
- **Local resolution on every poll.** For `local: true` entries, `node_agent.py` derives the
  upstream job's state directly from its `run_dir` (`exit_code`, `timeout`, `cancelled`, live
  `pid` verified against `run.sh`, and manifest `owner`, using the same rules as
  `records._derive_state` and checking `process_group_alive` on timeouts):
  - `depends_any`: satisfied as soon as the upstream reaches any terminal state.
  - `depends_on`: satisfied when the upstream reaches `completed` (`exit_code == 0`, no
    `timeout` or `cancelled` marker). In the case above, as soon as `C` writes `0 <epoch>` to
    its `exit_code` on node A, `node_agent.py` unlocks and starts `Y` on `A:0` within one poll
    interval (`3s`).
  - **Local hold on upstream failure.** If a `depends_on` upstream ends as `failed`,
    `cancelled`, `timeout` or `lost`, `node_agent.py` records a local hold on the dependent job
    (`"dependency <id> ended as <state>"`) in `state.json`. Held jobs are never started; a held
    job at the head of a lane blocks that lane rather than being stepped over, preserving the
    controller's exact lane order invariant.
- **Dispatch priority on the node.** On each poll, `node_agent.py` starts ready lane heads first
  (strictly in `lane_seq` order per lane, head-of-line blocking), then ready non-lane node jobs
  in `priority DESC, job_id ASC` order (non-blocking across independent jobs, matching
  `Scheduler._dispatch`).

### 5. Keeping the node agent running without root

A user-space process on a shared GPU server faces four hazards: SSH disconnect (`SIGHUP`),
unexpected crashes or hung driver calls, `systemd-logind` session teardown on last SSH logout
(`KillUserProcesses=yes`) or host reboot, and stripped container environments (Docker / K8s /
AutoDL pods) with neither `systemd` nor `cron`. Four non-root layers cover all four while
leaving zero idle processes once the queue drains:

1. **Session detachment and parent/child isolation.**
   - Launched detached via `setsid` (`nohup` fallback) with `stdin` on `/dev/null`,
     `stdout`/`stderr` on `agent.log`, and inherited lock file descriptors closed.
   - Each job's `run.sh` starts in its own `os.setsid()` session. Killing, crashing or upgrading
     `node_agent.py` never touches running jobs; a new instance acquires `agent.lock`, reads
     `claimed/`, verifies `pid` + `run.sh` in `ps -ww`, and re-adopts every live job.
2. **POSIX `/bin/sh` self-supervisor (`supervisor.sh`) + bounded subprocess timeouts.**
   - `supervisor.sh` runs `python3 -u agent.py` in a loop:
     - When `agent.py` exits `0` (clean idle exit after `lane_idle_exit`, default `900s`, with
       `current == []` and no locally-progressable specs in `queue.json`), `supervisor.sh`
       exits `0` as well, leaving nothing running on idle servers.
     - On any non-zero exit (unhandled error, accidental `kill`), `supervisor.sh` sleeps `5s`
       and restarts `agent.py`.
   - Every `nvidia-smi` and `ps` invocation in `agent.py` runs with an explicit `10s` timeout
     so a wedged GPU driver never hangs the event loop, and the pure-stdlib footprint (~12 MB
     RSS) keeps its Linux OOM score negligible next to multi-GB training children.
3. **Self-cleaning user `crontab` watchdog (`ensure.sh`, configurable via `node_watchdog`).**
   - `ensure.sh` is an idempotent shell check under `flock`: if `agent.lock` is held by a live
     supervisor/agent, or no progressable work remains, it exits in a few milliseconds;
     otherwise it starts `supervisor.sh` under `setsid`.
   - When `crontab` is available on the node (`node_watchdog: auto`, default), `node_sync`
     idempotently maintains one tagged entry while active/progressable work is synced:
     `* * * * * "$HOME/.nvidb/spool/.../ensure.sh" >/dev/null 2>&1 # nvidb-watchdog:<queue-id>:<node-slug>`
   - Because `crond` runs outside SSH login scopes, this recovers the agent after
     `KillUserProcesses=yes` logout sweeps and across host reboots without `root` or
     `loginctl enable-linger`. Before exiting on `idle_exit` (or on `stop`), the agent removes
     its tagged `crontab` line so idle nodes retain no cron entry.
4. **Job `EXIT` trap relay wakeup (for containers without `systemd` or `cron`).**
   - `build_run_script`'s `nvidb_finish` trap invokes
     `[ -x "$NVIDB_SPOOL_DIR/ensure.sh" ] && "$NVIDB_SPOOL_DIR/ensure.sh" >/dev/null 2>&1 || true`
     right after publishing `exit_code`. In containerised GPU pods where PID 1 is `sshd` and
     `crond` is absent, a finishing job wakes the agent immediately if the background loop died
     while the job ran.

### 6. Reconciling when the queue host reconnects, and `--here` views

- **Lossless catch-up.** Every synced job has its deterministic `run_dir` stored in `queue.db`
  before sync. When the laptop wakes up — even after dozens of jobs started and finished and the
  node agent exited on idle — `executor.probe` inspects all `running` and `synced` `run_dir`s
  plus `state.json`:
  - `started`, `exit_code` (with finish epoch), `job.json` (`gpu_ids` chosen dynamically on the
    node), `result.json`, `status`, `timeout` and failure stderr tails are reconciled into
    `queue.db` with accurate start/finish timestamps and `job_failed` / `job_timeout` alerts.
  - Local holds reported in `state.json` (or observed from failed upstream jobs during `_gate`)
    become normal `held_reason` rows and `job_held` alerts.
- **Node-local `--here` visibility.** `records.scan` also reads unclaimed specs from
  `~/.nvidb/spool/`, so `nvidb job ls --here` and `nvidb queue tui --here` on the server show
  the pending queue waiting on that server alongside its running and finished jobs.

## Limits

- **Unpinned multi-node free-pool jobs still need a controller pass.** A job submitted without
  `--node` or `--lane` (or to a `--pool` spanning multiple nodes) could run on either node A or
  node B. Handing an active copy to both offline nodes would run the job twice, so multi-node
  opportunistic placement stays with the controller. Pin chains to a node (`--node` or
  `--lane`) when submitting from a machine that will go offline.
- **Direct cross-node `--after` edges without a polling job.** Nodes are not assumed to have SSH
  access to each other. If job `J_A` on node A depends `--after J_B` on node B directly, `J_A`
  is staged in A's spool waiting on `J_B`, and releases on the next controller pass after `J_B`
  completes (or run a polling/copy step `C` on node A as in the case above, or host `queue.db`
  on an always-on machine with `remote:`).
- **Editing a synced job while its node is unreachable.** Refused rather than risking split
  execution; reconnect to the node to amend or move an unstarted synced job.

## Changes, file by file

### `nvidb/sched/db.py` & `nvidb/sched/model.py`

- Add `synced_node TEXT` and `script_sha256 TEXT` to `jobs` (`_SCHEMA` and `_ADDED_COLUMNS`),
  clearing both in `_FRESH_ATTEMPT` on retry/requeue.
- Expose `synced_node` on `Job` (`from_row`, `to_dict`) so CLI/TUI views distinguish locally
  pending jobs from jobs already queued on an autonomous node.

### `nvidb/sched/node_agent.py` (new, replacing per-lane `runner_agent.py` runtime)

- Shipped stdlib `AGENT_SCRIPT`, `supervisor.sh`, `ensure.sh`, `build_sync_command`,
  `build_amend_command` (atomic edit/withdraw/reorder under `spool.lock` when unclaimed) and
  `build_stop_command`.
- Unifies lane queues, `--node` GPU/CPU queues, local `deps` resolution + `held` state, full
  `ledger` (same-queue + foreign-queue) VRAM/slot admission, `10s` subprocess timeouts, optional
  `crontab` watchdog registration/cleanup, and `idle_exit`.
- Migration on first sync after upgrade: quiesces any legacy `~/.nvidb/lanes/.../runner.py`
  processes on the node (`stop` + wait for acknowledgement) and adopts their `claimed/` running
  jobs into the node spool without interrupting live work.

### `nvidb/sched/executor.py` & `nvidb/sched/ledger.py`

- `build_run_script`: honour `NVIDB_ASSIGNED_GPUS` when set (`CUDA_VISIBLE_DEVICES`), export
  `NVIDB_SPOOL_DIR` when launched from a spool, and call `"$NVIDB_SPOOL_DIR/ensure.sh"` at the
  end of `nvidb_finish`.
- `probe` / `parse_probe_output`: include `gpu_ids` from `job.json` so dynamically placed
  `--node` jobs that started and finished offline report the cards they actually used.
- `ledger.py`: add helper returning all live entries on overlapping cards (including same
  `queue_id`) alongside `ledger_conflicts` (foreign `queue_id`s).

### `nvidb/sched/scheduler.py`

- Fix `_gpu_budgets` in shared mode so a lane with concurrency $C$ charges at most $C$ slots and
  top-$C$ reservations rather than summing all queued serial jobs.
- Replace `_lane_specs` + `_sync_lane_runners` with `_node_specs` + `_sync_node_agent`, syncing
  all eligible node-bound pending jobs (lanes, `--node` GPU/CPU, single-node pools) and their
  `deps` map without gating staging on transient `_lane_has_room`.
- Update `edit_job`, `lane_move`, `lane_swap`, `lane_skip`, `lane_assign` and `cancel` to use
  `spool_amend` under `spool.lock` when `job.synced_node` is set (and record `run_dir` orphans
  on unreachable cancels of synced pending jobs).
- Update `_reconcile_staged` and `_adopt_node_state` to reconcile dynamically chosen `gpu_ids`,
  node-side CPU/GPU starts, and locally `held` dependents.
- Add setting `node_watchdog: "auto"` (`"auto" | "cron" | "none"`), retaining `lane_poll_interval`
  and `lane_idle_exit` for compatibility.

### `nvidb/sched/records.py`, `docs/queue.md` & `skills/nvidb-queue/SKILL.md`

- `records.scan`: include unclaimed specs from `~/.nvidb/spool/` as `pending` / `held` records
  in `--here` CLI and TUI views.
- Update `docs/queue.md` and `skills/nvidb-queue/SKILL.md` to document full node-spool autonomy,
  online editability of unclaimed synced jobs, and the multi-node free-pool boundary.

## Suggested order

1. **Shared-mode lane budget fix and same-queue ledger accounting.** Fixes issue 2 (`X1 -> X2`
   in shared mode) immediately and prevents same-queue cold-start oversubscription on nodes.
2. **Intra-node `deps` resolution, local holds, and full lane staging.** Removes the
   `lane_lookahead = 1` cap for lanes, stages `deps`, and lets `C -> Y` and multi-step lane
   chains complete while the host is offline.
3. **`Synced` vs `Claimed` online amend protocol.** Restores `job edit --command/--vram`,
   `lane move` and `lane assign` for synced-but-unclaimed jobs via `spool.lock`, plus
   unreachable-cancel orphan sealing.
4. **Unified `node_agent.py` (covering `--node` GPU/CPU jobs), 4-layer liveness (`supervisor.sh`
   + self-cleaning `crontab` + `EXIT` relay), and `--here` spool view.** Completes full
   per-server queue autonomy and retires legacy per-lane runners cleanly.

## Tests

- **Shared-mode serial staging (`tests/test_sched_gpu_modes.py`):** on a 72 GB card in `shared`
  mode, running `X1` (50 GB) stages `X2` and `X3` (50 GB each) in `A:1`, charges 1 slot / 50 GB
  against the free pool, and runs `X1 -> X2 -> X3` sequentially with no controller ticks in
  between.
- **Intra-node dependencies (`tests/test_sched_node_agent.py`):**
  - CPU job `C` (`--gpus 0 --node A`) followed by `Y` (`--lane A:0 --after C`) starts `Y`
    automatically when `C` writes `exit_code` `0` while the controller is offline;
  - non-zero exit of `C` marks `Y` locally `held`, blocks `A:0` behind `Y`, and raises
    `job_held` on the next controller tick;
  - `--after-any` advances on both zero and non-zero upstream exits.
- **Online edits and races (`tests/test_sched_edit.py`):**
  - `job edit --command`, `--vram`, `--add-after`, `lane move`, `lane assign` and `cancel`
    succeed on synced unclaimed jobs and update the node spool atomically;
  - once `node_agent` claims a job, `edit_job` sees `ALREADY_CLAIMED`, reconciles the job to
    `running`, and refuses the edit;
  - while the node is unreachable, `edit_job` on a synced job refuses cleanly, and `cancel`
    records a `run_dir` orphan that withdraws/reaps on reconnect.
- **Liveness without root (`tests/test_sched_node_agent.py`):**
  - `supervisor.sh` restarts a killed `agent.py` (`rc != 0`), re-adopts a live `setsid` child
    without restarting it, and exits `0` cleanly after `idle_exit`;
  - hung `nvidia-smi` times out after `10s` without wedging timeout enforcement;
  - `ensure.sh` + `crontab` registration is idempotent on sync and removed on `idle_exit`;
  - `run.sh`'s `EXIT` trap restarts a dead agent and advances the next queued job with `cron`
    disabled.
