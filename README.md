<p align="center">
  <img src="https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/nvidb-icon.png" alt="nvidb logo" width="160" height="160">
</p>

<h1 align="center">nvidb</h1>

<p align="center">
One terminal for every NVIDIA GPU you can SSH to — monitor them, queue jobs onto them, and keep those jobs moving after you disconnect.
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/monitor-gpus.png" alt="nvidb monitor: every GPU on every server in one view">
</p>

## Highlights

### See every GPU

- **All your servers, one screen.** `nvidb --remote` shows every GPU on every
  configured host, live. Sort, filter and group cards, or switch to per-node panels.
- **Nothing to install on the nodes.** Remote stats come from NVML through a
  standard-library Python agent over SSH. ProxyJump and `~/.ssh/config` import
  work out of the box; slow or offline hosts never stall the others.
- **See who is on each GPU.** Per-GPU process lists with owner, VRAM and full
  command, utilization history, and SIGINT / SIGTERM / SIGKILL from the TUI.
- **Logs and a web dashboard.** `nvidb log` records sessions to SQLite;
  `nvidb web` charts them and shows the live cluster in the browser.

### Put them to work

- **Submit a job, not an SSH session.** `nvidb job submit --vram 20G -- python train.py`
  waits until a card has room, counting work started outside the queue, then
  runs the job detached on that node.
- **Keeps running without you.** A background daemon goes on scheduling after you
  close the terminal, and an agent on each node starts the next job there even
  while the machine that queued it is offline. See
  [Submit and walk away](#submit-and-walk-away).
- **Plan the order.** Per-GPU lanes, `--after` dependencies, priorities and GPU
  pools. Waiting jobs can be edited, reordered or cancelled in place.
- **Know how it went.** Follow output and live progress and collect results. A
  failure raises an alert that keeps the end of the job's error output, and the
  daemon can pass it on as a desktop notification or to a command of yours.
- **Any machine can schedule onto any other.** Several queues can share a node
  without double-booking a card, and every node keeps its own job history
  (`nvidb job ls --here`).
- **Built for scripts and agents.** Queue commands speak `--json`, and
  [`skills/nvidb-queue`](https://github.com/FanBB2333/nvidb/blob/main/skills/nvidb-queue/SKILL.md) teaches coding agents to use the queue.

## Quick start

```bash
pip install nvidb          # or: pip install .   (add `dash` for the web dashboard)
nvidb add                  # add a server interactively (or: nvidb import ~/.ssh/config)

nvidb --remote             # live monitor of local + remote GPUs
nvidb log --remote         # record GPU stats to SQLite
nvidb web                  # web dashboard at http://localhost:8501

nvidb job submit --vram 20G -- python train.py   # queue a job
nvidb queue                                      # watch the queue
nvidb queue keeper install --start               # keep scheduling in the background
```

Servers live in `~/.nvidb/config.yml` (see [config.example.yml](https://github.com/FanBB2333/nvidb/blob/main/config.example.yml)).
The client and queue host support Linux or macOS with Python 3.9+. GPU nodes
need Linux (including WSL2 with NVIDIA GPU support), Python 3.9+, SSH, a POSIX
shell, Bash and an NVIDIA driver with NVML. Local GPU monitoring requires the
same Linux/NVIDIA setup; a macOS client can monitor and schedule remote nodes.
Native Windows nodes are not supported.

Commands run in the execution node's environment. For a project in that node's
home directory, use `--workdir '~/proj'`; quote `~` so your local shell does not
expand it. Project files, data and Python environments must already exist on
the chosen node; nvidb sends the command or `--script` contents.

Upgrading? Restart the queue keeper or daemon afterwards, and check the
[upgrade notes](https://github.com/FanBB2333/nvidb/blob/main/docs/queue.md#upgrade-notes).

## Submit and walk away

```bash
nvidb queue keeper install --start    # once: run the scheduler in the background

nvidb job submit --lane lab1:0 --vram 20G --name train -- python train.py
nvidb job submit --lane lab1:0 --vram 8G --after 1 -- python eval.py   # once job 1 succeeds

nvidb job logs 1 -f                   # follow the output
nvidb job wait 2                      # block until it finishes
nvidb queue alerts                    # what failed while you were away
```

The keeper runs the queue daemon under launchd, systemd or a portable shell
supervisor. launchd runs it while you are logged in; under systemd, run
`loginctl enable-linger` once so that it also survives logging out. What carries on
depends on what went away:

| Gone | Still going |
| --- | --- |
| Your terminal | Running jobs, and the daemon: it starts waiting jobs as cards free up and sends alerts. |
| The machine that holds the queue, asleep or offline | Running jobs, and waiting jobs already handed to their node's agent: it starts them in order and enforces their time limits. |
| The daemon or a node agent, after a crash | Running jobs. The keeper restarts the daemon, and a supervisor on the node restarts the agent, which picks up the jobs it had started. |

An agent holds the jobs whose node is already decided, such as those in a lane or
submitted with `--node`. A job that could run on several nodes waits for the queue's
own machine, so [keep the queue on one that stays on](https://github.com/FanBB2333/nvidb/blob/main/docs/queue.md#keeping-the-queue-on-a-machine-that-stays-on)
if you rely on those; a laptop can then submit to it as a client.

The daemon is optional: without it, queue commands and the open TUI do the
scheduling. Node agents need no root and no setup. nvidb copies them over SSH
into `~/.nvidb`, and they exit when there is nothing left to start. While one has
work it keeps a single tagged line in your crontab, which `node_watchdog: none`
turns off.

## Screenshots

**Per-node view** (`v` in the monitor)

![nvidb per-node view](https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/monitor-nodes.png)

**Job queue** (`nvidb queue`) — overview, and the task-flow view with lanes and dependencies

![nvidb queue overview](https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/queue-overview.png)

![nvidb queue task flow](https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/queue-flow.png)

**Web dashboard** (`nvidb web`) — live cluster and recorded log sessions

![nvidb web live](https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/web-live.png)

![nvidb web logs](https://raw.githubusercontent.com/FanBB2333/nvidb/main/resources/web-logs.png)

## Documentation

- [Monitor, logging and web dashboard](https://github.com/FanBB2333/nvidb/blob/main/docs/monitor.md) — configuration, every
  command, TUI key bindings, the `@nvidb.monitor` decorator
- [Cluster job queue](https://github.com/FanBB2333/nvidb/blob/main/docs/queue.md) — scheduling rules, submitting and watching
  jobs, lanes, alerts, the daemon and node agents, the queue TUI, running the queue
  on an always-on host

## Acknowledgements

Built on NVIDIA NVML and [nvidia-ml-py](https://pypi.org/project/nvidia-ml-py),
[Paramiko](https://github.com/paramiko/paramiko), [blessed](https://github.com/jquast/blessed),
[Dash](https://github.com/plotly/dash) / [Plotly](https://github.com/plotly/plotly.py),
[pandas](https://github.com/pandas-dev/pandas), [PyYAML](https://github.com/yaml/pyyaml) and
[termcolor](https://github.com/termcolor/termcolor). Thanks to
[nvitop](https://github.com/XuehaiPan/nvitop) for showing how to poll NVML efficiently.
