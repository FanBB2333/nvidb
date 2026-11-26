"""What this machine is to nvidb: a queue of its own, a client, and a node.

Nothing designates a machine's role. Whichever machine runs a queue command
uses its own queue, unless `remote:` in its queue.yml forwards the commands to
another machine's; and a machine is a node of every queue that launches jobs
on it. All three are read from the machine itself - its queue database and
settings, its `remote:` setting, and the records and reservations that queues
left here - so the report needs no network and changes nothing.
"""
from __future__ import annotations

import os
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import config as nvidb_config
from . import db as dbm
from . import keeper as keeper_mod
from . import ledger as ledger_mod
from . import records
from . import remote as remote_mod
from .model import format_mb
from .node_agent import DEFAULT_SPOOL_ROOT
from .scheduler import load_settings, node_name_for_server


def report(*, db_path: Optional[str] = None, root: Optional[str] = None) -> Dict[str, Any]:
    cfg = nvidb_config.load_queue_config()
    return {
        "host": records.host_label(),
        "queue": _own_queue(cfg, db_path),
        "remote": _remote(cfg),
        "node": _node(root),
    }


def _own_queue(cfg: dict, db_path: Optional[str]) -> Dict[str, Any]:
    """This machine's own queue, without creating one that does not exist yet."""
    settings = load_settings(cfg)
    path = Path(db_path).expanduser() if db_path else dbm.default_db_path()
    nodes = sorted(node_name_for_server(server) for server in cfg.get("servers") or [])
    if settings.get("include_local"):
        nodes.append(str(settings.get("local_node_name") or "local"))
    queue: Dict[str, Any] = {
        "database": str(path),
        "exists": path.exists(),
        "id": None,
        "layout": None,
        "nodes": nodes,
        "jobs": {},
        "job_root": None,
        "lane_root": None,
    }
    if path.exists():
        with closing(dbm.open_db(path)) as conn:
            queue["id"] = dbm.queue_id(conn)
            queue["layout"] = dbm.node_layout(conn)
            queue["jobs"] = dbm.job_counts(conn)
        queue["job_root"] = records.queue_root(
            str(settings["job_root"]), queue["id"], queue["layout"])
        # Node agent spools are every queue's own, whatever its job layout.
        queue["lane_root"] = records.queue_root(
            str(settings.get("node_spool_root") or DEFAULT_SPOOL_ROOT), queue["id"],
            records.LAYOUT_QUEUE)
    keeper = keeper_mod.status()
    queue["keeper"] = {"installed": keeper["installed"], "running": keeper["running"]}
    return queue


def _remote(cfg: dict) -> Optional[Dict[str, Any]]:
    target = remote_mod.load_target(cfg)
    if target is None:
        return None
    return {key: target.get(key) for key in ("host", "port", "username")}


def _node(root: Optional[str]) -> Dict[str, Any]:
    """The queues whose jobs ran here, and the reservations held here now."""
    root = records.expand_root(root) if root else records.default_root()
    rows = records.scan(root) if os.path.isdir(root) else []
    labels = records.queue_labels(rows)
    groups: Dict[Optional[str], Dict[str, Any]] = {}
    for record in rows:
        group = groups.setdefault(record.queue_id, {
            "queue": labels.get(record.queue_id, record.queue_label),
            "id": record.queue_id, "jobs": 0, "active": 0, "last": 0.0,
        })
        group["jobs"] += 1
        group["active"] += record.state in ("pending", "running")
        group["last"] = max(group["last"], record.sort_epoch)
    queues = sorted(groups.values(), key=lambda group: -group["last"])
    for group in queues:
        last = group.pop("last")
        group["last_at"] = (
            datetime.fromtimestamp(last, tz=timezone.utc).isoformat(timespec="seconds")
            if last else None
        )
    return {"root": root, "queues": queues, "reservations": _reservations()}


def _reservations() -> List[Dict[str, Any]]:
    """The node ledger here, read the way a queue's probe reads it."""
    try:
        completed = subprocess.run(
            ["/bin/sh", "-c", ledger_mod.read_command()],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return ledger_mod.parse_entries(completed.stdout.splitlines())


# --- rendering ------------------------------------------------------------------

def _on_node(path: str) -> str:
    """A node-side root as a user would type it: relative ones live in $HOME."""
    return path if path.startswith("/") else f"~/{path}"


def render(view: Dict[str, Any]) -> str:
    queue, remote, node = view["queue"], view["remote"], view["node"]
    lines = [f"{view['host']} (this machine)", ""]

    nodes = f"    nodes      {', '.join(queue['nodes']) or 'none configured'}"
    if queue["exists"]:
        lines.append(f"  own queue  {queue['id']}")
        lines.append(f"    database   {queue['database']}")
        lines.append(nodes)
        counts = queue["jobs"]
        active = ", ".join(f"{counts[state]} {state}" for state in ("running", "pending")
                           if counts.get(state))
        finished = sum(n for state, n in counts.items() if state not in ("running", "pending"))
        lines.append(f"    jobs       {active or 'none active'}"
                     + (f", {finished} finished" if finished else ""))
        layout = ("its own directory on every node" if queue["layout"] == records.LAYOUT_QUEUE
                  else "the shared flat layout it used before queues had their own")
        lines.append(f"    on nodes   {_on_node(queue['job_root'])}, {_on_node(queue['lane_root'])} ({layout})")
    else:
        lines.append("  own queue  none yet: the first queue command here creates it")
        lines.append(f"    database   {queue['database']}")
        lines.append(nodes)
    keeper = queue["keeper"]
    lines.append("    keeper     " + ("running" if keeper["running"]
                                      else "installed, not running" if keeper["installed"]
                                      else "not installed"))

    lines.append("")
    if remote:
        who = f"{remote['username']}@" if remote.get("username") else ""
        lines.append(f"  commands   go to {who}{remote['host']} (remote: in queue.yml); "
                     "--local uses the queue above")
    else:
        lines.append("  commands   use the queue above (no remote: in queue.yml)")

    lines.append("")
    if node["queues"]:
        lines.append(f"  node for   {len(node['queues'])} queue(s) ran jobs here, under {node['root']}:")
        width = max(len("QUEUE"), *(len(str(group["queue"])) for group in node["queues"]))
        lines.append(f"    {'QUEUE'.ljust(width)}  {'ID'.ljust(12)}  {'JOBS':>5}  {'ACTIVE':>6}  LAST")
        for group in node["queues"]:
            lines.append(
                f"    {str(group['queue']).ljust(width)}  {(group['id'] or '-').ljust(12)}  "
                f"{group['jobs']:>5}  {group['active']:>6}  "
                f"{(group['last_at'] or '-').replace('T', ' ')[:16]}"
            )
    else:
        lines.append(f"  node for   no queue has run jobs under {node['root']}")
    if node["reservations"]:
        lines.append("    reserved now:")
        for entry in sorted(node["reservations"], key=lambda e: (e.get("gpu_ids"), e["name"])):
            cards = ",".join(str(index) for index in entry.get("gpu_ids") or [])
            lines.append(f"      GPU {cards}  {ledger_mod.label(entry)}  "
                         f"{format_mb(entry.get('vram_mb')) if entry.get('vram_mb') else '-'}  "
                         f"{entry.get('mode') or '-'}  {entry.get('kind') or '-'}")
    else:
        lines.append("    no GPU reservations held here now")
    return "\n".join(lines)
