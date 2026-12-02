"""The campaign's memory governor (D207, 2026-11-21): one place that decides whether the host can
take more, from a window of samples rather than one reading.

CPU and GPU share the GB10's unified memory, so ``MemAvailable`` is the quantity that matters
(it counts reclaimable page cache; model weights loaded with mmap are page cache that is *not*
reclaimable while mapped and in use). The governor samples every few seconds and publishes a
level to ``runs/campaign/memory.json``; the driver's dispatch health gate, the benchmark loader
and the campaign controller read it.

Levels (the user's directive of 2026-11-20, section 3.2), from the 30 s median of available
memory:

- ``normal``   >= 35 GiB: admissions follow ``admit``;
- ``warning``  <  35 GiB: no new model admissions; new dispatch is held (concurrency falls as
  work in flight ends);
- ``critical`` <  25 GiB: stop nonessential admissions, drain, unload lower-priority servers;
- ``emergency`` < 20 GiB, swap growth > 2 GiB over the baseline, or a new kernel OOM kill:
  stop memory growth (the controller stops the segment; no restart until recovery).

A falling trend is treated one level more strictly: when the slope over the last
two minutes (Theil-Sen) projects the critical threshold within five minutes. During a Flash window
(``mode="flash"``; the coding pool is down and Flash alone holds about 80 GiB) the user's
interim policy applies: 30-35 GiB is expected and reported as ``warning``; ``critical`` begins at
28 GiB, where the Flash runtime's own operational floor stops Flash.

Recovery: after ``critical`` or ``emergency`` the level stays at least ``warning`` until the
median has been above RECOVERY_GIB for RECOVERY_SECONDS.
"""

import json
import os
import statistics
import time
from collections import deque
from pathlib import Path

GIB = 2**30
try:  # thresholds from the configuration ([memory_governor]); defaults for 128 GB hosts
    from ..config import CONFIG as _CONFIG

    _MG = _CONFIG.get("memory_governor", {})
except ImportError:  # pragma: no cover
    _MG = {}
WARNING_GIB = float(_MG.get("warning_gib", 35.0))
CRITICAL_GIB = float(_MG.get("critical_gib", 25.0))
EMERGENCY_GIB = float(_MG.get("emergency_gib", 20.0))
FLASH_CRITICAL_GIB = 28.0
# D227: in a Flash window the trend escalates only this close to the floor (Flash allocates its
# KV in steps; live 11-21 two steps at 34-35 GiB raised false criticals); the Flash runtime's own
# guard samples every second and stops Flash at the floor
FLASH_TREND_MARGIN_GIB = 4.0
ADMISSION_MARGIN_GIB = 2.0
SWAP_GROWTH_GIB = 2.0
MEDIAN_SECONDS = 30.0
SLOPE_SECONDS = 120.0
PROJECTION_SECONDS = 300.0
RECOVERY_GIB = float(_MG.get("recovery_gib", max(45.0, WARNING_GIB + 10)))
RECOVERY_SECONDS = 600.0
RESTORE_SECONDS = 3600.0  # A27: a published unrecovered level this recent survives a restart
UNMEASURED_FACTOR = 1.25  # an unmeasured model's projection is inflated by this much
STALE_SECONDS = 60.0  # a published level older than this is not trusted (callers fall back)
LEVELS = ("normal", "warning", "critical", "emergency")


def read_sample() -> dict:
    """One sample of the host: bytes, counters and pressure."""
    out = {"t": time.time()}
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, value = line.split(":", 1)
        info[name] = int(value.split()[0]) * 1024
    out["available"] = info.get("MemAvailable", 0)
    out["total"] = info.get("MemTotal", 0)
    out["swap_used"] = info.get("SwapTotal", 0) - info.get("SwapFree", 0)
    try:
        for line in Path("/proc/vmstat").read_text().splitlines():
            name, _, value = line.partition(" ")
            if name in ("oom_kill", "pswpin", "pswpout"):
                out[name] = int(value)
    except OSError:
        pass
    try:  # PSI: share of time some task stalled on memory (avg10, percent)
        for line in Path("/proc/pressure/memory").read_text().splitlines():
            kind, *fields = line.split()
            avg10 = dict(f.split("=") for f in fields).get("avg10")
            out[f"psi_{kind}"] = float(avg10) if avg10 is not None else None
    except (OSError, ValueError):
        pass
    return out


def _slope(points) -> float:
    """Theil-Sen slope (bytes per second) of (t, value) points: the median of pairwise slopes,
    so one outlying reading cannot make a trend; 0 with too few points."""
    if len(points) < 3:
        return 0.0
    pairs = [(b[1] - a[1]) / (b[0] - a[0]) for i, a in enumerate(points)
             for b in points[i + 1:] if b[0] != a[0]]  # fmt: skip
    return statistics.median(pairs) if pairs else 0.0


class Governor:
    def __init__(self, state_dir: Path, sampler=read_sample, clock=time.time):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sampler, self.clock = sampler, clock
        self.samples = deque()
        self.baseline = None
        self.mode = "pool"
        self.worst_since_recovery = None  # the most severe level not yet recovered from
        self.recovered_since = None
        self.last = None
        self._restore()

    def _restore(self):
        """A27: a restarted controller keeps an unrecovered critical or emergency (live 11-21:
        the restart after the 15:5x emergency cleared the 10-minute recovery hold)."""
        try:
            state = json.loads((self.dir / "memory.json").read_text())
        except (OSError, ValueError):
            return
        if self.clock() - float(state.get("time", 0)) > RESTORE_SECONDS:
            return
        if state.get("unrecovered") in LEVELS:
            self.worst_since_recovery = state["unrecovered"]
            since = state.get("recovered_since")
            self.recovered_since = float(since) if since else None

    # ---- sampling and levels

    def sample(self) -> dict:
        s = self.sampler()
        if self.baseline is None:
            self.baseline = {"swap_used": s.get("swap_used", 0), "oom_kill": s.get("oom_kill")}
        self.samples.append(s)
        horizon = s["t"] - max(MEDIAN_SECONDS, SLOPE_SECONDS) - 5
        while self.samples and self.samples[0]["t"] < horizon:
            self.samples.popleft()
        return self.assess()

    def set_mode(self, mode: str):
        if mode not in ("pool", "flash"):
            raise ValueError(mode)
        self.mode = mode

    def assess(self) -> dict:
        now = self.samples[-1]["t"]
        recent = [x["available"] for x in self.samples if x["t"] >= now - MEDIAN_SECONDS]
        median = statistics.median(recent)
        slope = _slope([(x["t"], x["available"]) for x in self.samples
                        if x["t"] >= now - SLOPE_SECONDS])  # fmt: skip
        last = self.samples[-1]
        reasons = []
        critical_floor = FLASH_CRITICAL_GIB if self.mode == "flash" else CRITICAL_GIB
        g = median / GIB
        if g < EMERGENCY_GIB:
            level = "emergency"
            reasons.append(f"available {g:.1f} GiB < {EMERGENCY_GIB:.0f}")
        elif g < critical_floor:
            level = "critical"
            reasons.append(f"available {g:.1f} GiB < {critical_floor:.0f}")
        elif g < WARNING_GIB:
            level = "warning"
            reasons.append(f"available {g:.1f} GiB < {WARNING_GIB:.0f}"
                           + (" (Flash window: expected)" if self.mode == "flash" else ""))
        else:
            level = "normal"
        growth = (last.get("swap_used", 0) - self.baseline["swap_used"]) / GIB
        if growth > SWAP_GROWTH_GIB:
            level = "emergency"
            reasons.append(f"swap grew {growth:.1f} GiB")
        if (self.baseline.get("oom_kill") is not None and last.get("oom_kill") is not None
                and last["oom_kill"] > self.baseline["oom_kill"]):
            level = "emergency"
            reasons.append(f"kernel OOM kills +{last['oom_kill'] - self.baseline['oom_kill']}")
        near = self.mode != "flash" or g < FLASH_CRITICAL_GIB + FLASH_TREND_MARGIN_GIB
        if slope < 0 and level in ("normal", "warning") and near:
            to_critical = (median - critical_floor * GIB) / -slope
            if to_critical < PROJECTION_SECONDS:
                level = LEVELS[LEVELS.index(level) + 1]
                reasons.append(f"falling {-slope * 60 / GIB:.1f} GiB/min: critical in "
                               f"{to_critical:.0f} s")
        # hysteresis: after critical or emergency, at least warning until recovered
        if level in ("critical", "emergency"):
            if self.worst_since_recovery is None or LEVELS.index(level) > LEVELS.index(
                    self.worst_since_recovery):  # fmt: skip
                self.worst_since_recovery = level
            self.recovered_since = None
        elif self.worst_since_recovery is not None:
            if g >= RECOVERY_GIB:
                self.recovered_since = self.recovered_since or now
                if now - self.recovered_since >= RECOVERY_SECONDS:
                    self.worst_since_recovery = None
            else:
                self.recovered_since = None
            if self.worst_since_recovery is not None and level == "normal":
                level = "warning"
                reasons.append(f"recovering from {self.worst_since_recovery}")
        self.last = {"time": now, "available_gib": round(last["available"] / GIB, 2),
                     "median_gib": round(g, 2), "slope_gib_per_min": round(slope * 60 / GIB, 3),
                     "swap_growth_gib": round(growth, 3), "psi_some": last.get("psi_some"),
                     "level": level, "reasons": reasons, "mode": self.mode,
                     "unrecovered": self.worst_since_recovery,
                     "recovered_since": self.recovered_since}  # fmt: skip
        return self.last

    def publish(self, state: dict | None = None) -> dict:
        state = state or self.last
        tmp = self.dir / f".memory.json.{os.getpid()}"
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.dir / "memory.json")
        return state

    # ---- admission

    def admit(self, what: str, demand_bytes: int, measured: bool) -> tuple[bool, str]:
        """May ``what`` (a model load, a slot increase, a benchmark) take ``demand_bytes`` now?
        Unmeasured demands are inflated by UNMEASURED_FACTOR; quarantined configurations and any
        level above normal are refused."""
        if quarantined(self.dir, what):
            return False, f"{what} is quarantined"
        state = self.last or self.assess()
        if state["level"] != "normal":
            return False, f"memory level {state['level']}: " + "; ".join(state["reasons"])
        demand = demand_bytes * (1.0 if measured else UNMEASURED_FACTOR)
        after = state["median_gib"] - demand / GIB
        need = WARNING_GIB + ADMISSION_MARGIN_GIB
        if after < need:
            return False, (f"{what}: {demand / GIB:.1f} GiB would leave {after:.1f} GiB "
                           f"(< {need:.0f})")
        return True, f"{what}: {demand / GIB:.1f} GiB admitted, {after:.1f} GiB would remain"


def published(state_dir: Path, now=None) -> dict | None:
    """The last published state, or None when missing or older than STALE_SECONDS."""
    try:
        state = json.loads((Path(state_dir) / "memory.json").read_text())
    except (OSError, ValueError):
        return None
    now = time.time() if now is None else now
    return state if now - float(state.get("time", 0)) <= STALE_SECONDS else None


def quarantined(state_dir: Path, config: str) -> bool:
    try:
        entries = json.loads((Path(state_dir) / "quarantine.json").read_text())
    except (OSError, ValueError):
        return False
    return any(e.get("config") == config for e in entries)


def quarantine(state_dir: Path, config: str, why: str):
    path = Path(state_dir) / "quarantine.json"
    try:
        entries = json.loads(path.read_text())
    except (OSError, ValueError):
        entries = []
    if not any(e.get("config") == config for e in entries):
        entries.append({"config": config, "why": why[:500], "time": time.time()})
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(entries, indent=1))
        os.replace(tmp, path)
