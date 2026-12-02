"""Attribute kernel OOM kills: a container hitting its own limit vs a host event (Q8).

The pool guard used to stop the whole pool on any rise in `/proc/vmstat oom_kill`.
That counter also counts a sandbox container killed for exceeding its own
`--memory` cap, which is contained, harmless to the host and simply a failed check.

Attribution (cgroup v2, systemd driver; Docker scopes live under `system.slice`, whose
`memory.events` is hierarchical because the mount has no `memory_localevents`):
- `oom_kill` counts processes killed by *any* OOM killer;
- `oom` counts times a cgroup's *own limit* was reached. A global (host) OOM kill does
  not raise it.

A rise d in vmstat `oom_kill` counts as **container_local** only when all of these hold:
1. the slice's `oom_kill` rose by exactly d (every kill was inside the slice);
2. its `oom` rose by at least d (every kill is matched by a limit-hit event);
3. no non-container unit in the slice has a memory limit (otherwise its limit OOMs
   would look the same);
4. the counters are readable and did not reset.

If the slice's `oom_kill` did not rise, the event is **host**. Anything else is
**ambiguous**, and the guard treats host and ambiguous alike: it stops the pool (fail
safe). Host health (MemAvailable floor, swap growth) is checked separately and first.
"""

import re
from dataclasses import dataclass
from pathlib import Path

CGROUP_SLICE = Path("/sys/fs/cgroup/system.slice")
VMSTAT = Path("/proc/vmstat")
CONTAINER_UNIT = re.compile(r"^docker-[0-9a-f]{12,64}\.scope$")


def read_events(path: Path):
    """`memory.events` as a dict, or None when it cannot be read."""
    try:
        text = Path(path).read_text()
    except OSError:
        return None
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def vmstat_oom(path: Path = VMSTAT):
    for line in Path(path).read_text().splitlines():
        if line.startswith("oom_kill "):
            return int(line.split()[1])
    return 0


def limited_non_container_units(slice_dir: Path = CGROUP_SLICE):
    """Children of the slice with a memory limit that are not Docker container scopes."""
    found = []
    try:
        children = [c for c in Path(slice_dir).iterdir() if c.is_dir()]
    except OSError:
        return ["<slice unreadable>"]
    for child in children:
        try:
            limit = (child / "memory.max").read_text().strip()
        except OSError:
            continue
        if limit != "max" and not CONTAINER_UNIT.match(child.name):
            found.append(child.name)
    return sorted(found)


@dataclass(frozen=True)
class Snapshot:
    vm: int
    oom: int | None
    kill: int | None


def snapshot(vmstat: Path = VMSTAT, slice_dir: Path = CGROUP_SLICE) -> Snapshot:
    events = read_events(Path(slice_dir) / "memory.events")
    if events is None or "oom" not in events or "oom_kill" not in events:
        return Snapshot(vmstat_oom(vmstat), None, None)
    return Snapshot(vmstat_oom(vmstat), events["oom"], events["oom_kill"])


def classify(before: Snapshot, after: Snapshot, slice_dir: Path = CGROUP_SLICE):
    """("none"|"container_local"|"host"|"ambiguous", detail)."""
    d = after.vm - before.vm
    if d <= 0:
        return "none", {}
    detail = {"vmstat_delta": d}
    if None in (before.oom, before.kill, after.oom, after.kill):
        return "ambiguous", {**detail, "reason": "slice memory.events unreadable"}
    dk, do = after.kill - before.kill, after.oom - before.oom
    detail.update(slice_kill_delta=dk, slice_limit_delta=do)
    if dk < 0 or do < 0:
        return "ambiguous", {**detail, "reason": "slice counters reset"}
    if dk == 0:
        return "host", {**detail, "reason": "kills outside the container slice"}
    if dk == d and do >= d:
        others = limited_non_container_units(slice_dir)
        if others:
            return "ambiguous", {**detail, "reason": f"memory-limited non-container units {others}"}
        return "container_local", detail
    return "ambiguous", {**detail, "reason": "kills not all matched by container limit events"}
