"""D208: the campaign controller and its watchdog. Fake sessions are real processes (they write a
session record and wait for STOP), memory comes from a scripted sampler; no models, no pool."""

import json
import os
import sys
import time

import pytest

from pipeline_agents.campaign import controller as ctl
from pipeline_agents.campaign import governor as gv
from pipeline_agents.campaign import watchdog as wd
from pipeline_agents.campaign.store import CampaignStore

GIB = gv.GIB

FAKE_SESSION = r"""
import json, os, sys, time
main, seconds, code = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
d = os.path.join(main, "runs", "sessions", "s%d" % os.getpid())
os.makedirs(d)
json.dump({"pid": os.getpid(), "state": "running"}, open(os.path.join(d, "session.json"), "w"))
end = time.time() + seconds
while time.time() < end and not os.path.exists(os.path.join(d, "STOP")):
    time.sleep(0.05)
state = "ended" if code == 0 else "crashed"
json.dump({"pid": os.getpid(), "state": state, "stop_reason": "STOP file" if os.path.exists(
    os.path.join(d, "STOP")) else None}, open(os.path.join(d, "session.json"), "w"))
sys.exit(code)
"""


class Mem:
    def __init__(self, gib=90.0):
        self.gib = gib

    def __call__(self):
        return {"t": time.time(), "available": int(self.gib * GIB), "swap_used": GIB,
                "oom_kill": 0}


class FakeController(ctl.Controller):
    session_seconds, session_code = 30.0, 0

    def segment_command(self, until, args):
        return [sys.executable, "-c", FAKE_SESSION, str(self.main), str(self.session_seconds),
                str(self.session_code)]


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(ctl, "SEGMENT_CHECK", 0)
    monkeypatch.setattr(ctl, "POLL", 0.05)
    main = tmp_path / "main"
    state = main / "runs" / "campaign"
    state.mkdir(parents=True)
    root = main / "runs" / "eng-x"
    (root / "runtime").mkdir(parents=True)
    (root / "runtime" / "code-pin").write_text("")
    now = time.time()
    cfg = {"deadline": now + 7 * 86400, "dispatch_stop": now + 7 * 86400 - 3600,
           "speculative_stop": now + 6 * 86400, "roots": ["runs/eng-x"],
           "session_args": ["--idle", "1"], "deploy_at_boundaries": False}
    (state / "campaign.json").write_text(json.dumps(cfg))
    mem = Mem()

    def make(**kw):
        c = FakeController(main, governor=gv.Governor(state, sampler=mem), sleep=time.sleep,
                           **kw)  # fmt: skip
        return c

    return make, main, state, mem


def _until(c, pred, steps=400):
    for _ in range(steps):
        c.step()
        if pred():
            return True
        time.sleep(0.02)
    return False


def _end(c):
    """Close the dispatch window (no new segment), stop the running one, wait for it."""
    c.cfg.dispatch_stop = time.time()
    if c._running():
        c._request_segment_stop(time.time(), "test end")
    assert _until(c, lambda: not c._running())
    c.step()


def kinds(store):
    return [e["kind"] for e in store.events()]


def test_one_segment_runs_and_a_crash_is_restarted_after_a_backoff(campaign, monkeypatch):
    make, main, state, _ = campaign
    c = make()
    c.session_seconds, c.session_code = 0.3, 3
    c.step()
    seg = c.store.current_segment()
    assert seg is not None and c._running()
    c.step()
    assert len(c.store.segments()) == 1  # exactly one segment
    assert _until(c, lambda: c.store.current_segment() is None)
    inc = c.store.incidents()
    assert inc[-1]["kind"] == "segment_early" and inc[-1]["detail"]["retry_in"] == ctl.BACKOFF[0]
    assert c.not_before > time.time() + 200
    c.step()
    assert len(c.store.segments()) == 1  # waits for the backoff
    _end(c)


def test_restarts_are_bounded_then_the_breaker_opens(campaign, monkeypatch):
    make, *_ = campaign
    monkeypatch.setattr(ctl, "BACKOFF", (0, 0, 0))
    c = make()
    c.session_seconds, c.session_code = 0.1, 1
    assert _until(c, lambda: any(i["kind"] == "segment_breaker" for i in c.store.incidents()),
                  steps=2000)
    assert len(c.store.segments()) == ctl.MAX_RESTARTS + 1
    assert c.not_before >= time.time() + ctl.BREAKER_SECONDS - 60


def test_a_new_controller_adopts_the_running_segment(campaign):
    make, *_ = campaign
    c1 = make()
    c1.step()
    pid = c1.store.current_segment()["pid"]
    c1.store.close()
    c2 = make()  # the controller restarted (systemd KillMode=process leaves the session)
    c2._adopt()
    assert "segment_adopted" in kinds(c2.store) and c2._running()
    c2.step()
    assert len(c2.store.segments()) == 1 and c2.store.current_segment()["pid"] == pid
    _end(c2)
    assert c2.store.segments()[0]["reason"] == "early"  # a planned stop: no incident
    assert not [i for i in c2.store.incidents() if i["kind"].startswith("segment_")]


def test_a_memory_emergency_stops_the_segment_and_holds_until_recovery(campaign, monkeypatch):
    make, main, state, mem = campaign
    monkeypatch.setattr(gv, "RECOVERY_SECONDS", 0.2)
    c = make()
    c.step()
    assert c._running()
    mem.gib = 18.0
    assert _until(c, lambda: c.store.current_segment() is None, steps=600)
    assert c.hold and any(i["kind"] == "memory_emergency" for i in c.store.incidents())
    c.step()
    assert c.store.current_segment() is None  # held: no new segment
    mem.gib = 90.0
    assert _until(c, lambda: c.store.current_segment() is not None, steps=600)
    assert "memory_hold_released" in kinds(c.store)
    _end(c)


def test_exclusive_jobs_run_only_between_segments_and_dependencies_cancel(campaign):
    make, main, state, mem = campaign
    mem.gib = 110.0  # an exclusive job needs the pool's memory back (>= 100 GiB)
    store = CampaignStore(state / "campaign.db")
    ok = store.add_job("bench", [sys.executable, "-c", "print('measured')"], exclusive=True)
    bad = store.add_job("bench", [sys.executable, "-c", "raise SystemExit(4)"], exclusive=True,
                        max_attempts=1)  # fmt: skip
    after_bad = store.add_job("report", [sys.executable, "-c", "pass"], deps=[bad])
    store.close()
    c = make()
    assert _until(c, lambda: c.store.job(ok)["state"] == "done")
    assert c.store.current_segment() is None or c.store.job(bad)["state"] != "queued"
    assert _until(c, lambda: c.store.job(bad)["state"] == "failed")
    c.step()
    assert c.store.job(after_bad)["state"] == "cancelled"
    assert _until(c, lambda: c.store.current_segment() is not None)  # then development
    _end(c)


def test_a_stall_is_recorded_without_killing_and_restarted_only_much_later(campaign,
                                                                           monkeypatch):
    make, main, state, _ = campaign
    monkeypatch.setattr(ctl, "STALL_SECONDS", 0.3)
    monkeypatch.setattr(ctl, "STALL_RESTART_SECONDS", 1.0)
    root = main / "runs" / "eng-x"
    (root / "runtime" / "heartbeat.json").write_text(json.dumps({"phase": "scheduler pass",
                                                                 "since": 1.0}))
    c = make()
    c.step()
    assert _until(c, lambda: any(i["kind"] == "stall" for i in c.store.incidents()))
    assert c._running()  # recorded, not killed
    assert _until(c, lambda: any(i["kind"] == "stall_restart" for i in c.store.incidents()))
    assert _until(c, lambda: c.store.segments()[0]["ended"] is not None)
    _end(c)


def test_the_deadline_stops_everything_runs_the_final_jobs_and_marks_done(campaign):
    make, main, state, _ = campaign
    cfg = json.loads((state / "campaign.json").read_text())
    cfg["final_jobs"] = [[sys.executable, "-c", "print('final report')"]]
    (state / "campaign.json").write_text(json.dumps(cfg))
    c = make()
    c.step()
    assert c._running()
    c.cfg.deadline = time.time() - 1  # the deadline arrives
    out = None
    for _ in range(400):
        out = c.step()
        if out:
            break
        time.sleep(0.02)
    assert out == "done" and (state / "DONE").exists() and not c._running()
    assert json.loads((state / "final-jobs.done").read_text())[0]["exit"] == 0
    assert wd.watchdog(main) == "done"


def test_no_new_segment_near_the_dispatch_stop_or_at_a_warning_level(campaign):
    make, main, state, mem = campaign
    c = make()
    mem.gib = 33.0
    c.step()
    assert c.store.current_segment() is None and "memory level" in c.phase
    mem.gib = 90.0
    c.cfg.dispatch_stop = time.time() + 600
    c.step()
    assert c.store.current_segment() is None and "dispatch stop" in c.phase


def test_segment_until_uses_the_daily_boundary_and_the_final_stops():
    lt = time.localtime()
    noon = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 12, 0, 0, 0, 0, -1))
    nxt = ctl.next_boundary(noon, 6)
    assert time.localtime(nxt).tm_hour == 6 and 17 * 3600 <= nxt - noon <= 19 * 3600
    five = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 5, 0, 0, 0, 0, -1))
    assert ctl.next_boundary(five, 6) - five >= 24 * 3600  # 06:00 today is too close


# ---- the watchdog


def _beat(state, **kw):
    (state / "heartbeat.json").write_text(json.dumps({"time": time.time(), "pid": os.getpid(),
                                                      "boot_id": ctl.boot_id(), **kw}))


def test_watchdog_leaves_a_fresh_controller_alone_and_starts_a_missing_one(campaign):
    make, main, state, _ = campaign
    _beat(state)
    assert wd.watchdog(main, starter=lambda: pytest.fail("must not start")) == "ok"
    (state / "heartbeat.json").write_text(json.dumps({"time": time.time() - 900, "pid": 1999999,
                                                      "boot_id": ctl.boot_id()}))
    started = []
    assert wd.watchdog(main, starter=lambda: started.append(1) or True) == "started"
    assert started == [1]


def test_after_a_reboot_the_watchdog_resumes_only_when_configured_and_preflighted(campaign,
                                                                                  monkeypatch):
    make, main, state, _ = campaign
    (state / "heartbeat.json").write_text(json.dumps({"time": time.time() - 900, "pid": 1999999,
                                                      "boot_id": "another-boot"}))
    no = lambda: pytest.fail("must not start")  # noqa: E731
    assert wd.watchdog(main, starter=no) == "rebooted: resume disabled"
    assert (state / "reboot-seen").exists()
    cfg = json.loads((state / "campaign.json").read_text())
    cfg["resume_after_reboot"] = True
    (state / "campaign.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(wd, "_available_gib", lambda: 60.0)
    assert wd.watchdog(main, starter=no) == "rebooted: preflight failed"
    monkeypatch.setattr(wd, "_available_gib", lambda: 115.0)
    monkeypatch.setattr(wd, "_model_servers", lambda: [])
    monkeypatch.setattr(wd, "_free_disk_gib", lambda _main: 500.0)
    assert wd.watchdog(main, starter=lambda: True) == "started"
    lines = [json.loads(x)["action"] for x in (state / "watchdog.jsonl").read_text().splitlines()]
    assert lines[-2:] == ["reboot_resume", "controller_started"]


def test_claude_tick_conditions(campaign):
    make, main, state, _ = campaign
    launched = []

    def go():
        launched.append(1)
        return True

    assert wd.claude_tick(main, launcher=go) == "no tick instructions"
    (state / "CLAUDE_TICK.md").write_text("continue the campaign")
    (state / "claude-heartbeat.json").write_text(json.dumps({"time": time.time()}))
    assert wd.claude_tick(main, launcher=go) == "claude is active"
    (state / "claude-heartbeat.json").write_text(json.dumps({"time": time.time() - 4 * 3600}))
    assert wd.claude_tick(main, launcher=go) == "started" and launched == [1]
    assert wd.claude_tick(main, launcher=go) == "a tick started recently"
    store = CampaignStore(state / "campaign.db")
    assert [a["what"] for a in store.acts()] == ["claude_tick"]
    store.close()
    cfg = json.loads((state / "campaign.json").read_text())
    cfg["deadline"] = time.time() + 3600
    (state / "campaign.json").write_text(json.dumps(cfg))
    assert wd.claude_tick(main, launcher=go) == "too close to the deadline"


def test_a_job_cancelled_while_running_is_stopped_and_never_requeued(campaign):
    make, main, state, _ = campaign
    store = CampaignStore(state / "campaign.db")
    job = store.add_job("download", [sys.executable, "-c", "import time; time.sleep(30)"])
    store.close()
    c = make()
    assert _until(c, lambda: c.store.job(job)["state"] == "running")
    c.store.finish_job(job, "cancelled", {"why": "test"})
    assert _until(c, lambda: job not in c.jobs)
    for _ in range(5):
        c.step()
    assert c.store.job(job)["state"] == "cancelled"
    assert "job_cancelled_while_running" in kinds(c.store)
    _end(c)


def test_flash_windows_are_attributed_once_a_minute(campaign, monkeypatch):
    make, main, state, _ = campaign
    c = make()
    monkeypatch.setattr(c, "_flash_running", lambda: True)
    c._memory()
    c._memory()  # within the minute: no second row
    rows = [json.loads(x) for x in (state / "flash-attribution.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["top"] and "MemAvailable" in rows[0]["meminfo_gib"]
    assert c.governor.mode == "flash"


def test_a_maintenance_request_stops_the_segment_as_planned_and_runs_exclusive_jobs(campaign):
    make, main, state, mem = campaign
    mem.gib = 110.0
    c = make()
    c.step()
    assert c._running()
    store = CampaignStore(state / "campaign.db")
    job = store.add_job("bench", [sys.executable, "-c", "print('smoke')"], exclusive=True)
    store.close()
    (state / "MAINTENANCE").write_text("candidate smoke tests")
    assert _until(c, lambda: c.store.job(job)["state"] == "done", steps=600)
    assert c.store.segments()[0]["ended"] is not None
    assert not [i for i in c.store.incidents() if i["kind"].startswith("segment_")]
    assert _until(c, lambda: c.store.current_segment() is not None)  # development resumes
    _end(c)


def test_a_running_non_exclusive_job_never_holds_a_segment_back(campaign):
    make, main, state, mem = campaign
    mem.gib = 110.0
    store = CampaignStore(state / "campaign.db")
    slow = store.add_job("download", [sys.executable, "-c", "import time; time.sleep(30)"])
    store.add_job("bench", [sys.executable, "-c", "pass"], exclusive=True)
    store.close()
    c = make()
    assert _until(c, lambda: c.store.job(slow)["state"] == "running")
    assert _until(c, lambda: c.store.current_segment() is not None)  # development starts
    c.store.finish_job(slow, "cancelled", {"why": "test"})
    _end(c)


def test_a_flash_window_is_detected_from_the_strategic_runtime_record(campaign, monkeypatch):
    make, main, state, _ = campaign
    c = make()
    record = main / "runs" / "strategic" / "server.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"server_pid": os.getpid(), "guard_pid": 1, "session": "s"}))
    monkeypatch.setattr(ctl, "cmdline", lambda pid: "/x/llama-server -m flash.gguf")
    assert c._flash_running()
    monkeypatch.setattr(ctl, "cmdline", lambda pid: "python something")
    assert not c._flash_running()
    record.write_text(json.dumps({"server_pid": 1999999}))
    assert not c._flash_running()


def test_the_segment_gets_the_worker_slots_in_its_environment(campaign, monkeypatch):
    make, main, state, _ = campaign
    cfg = json.loads((state / "campaign.json").read_text())
    cfg["session_args"] = ["--worker-slots", "6", "--idle", "1"]
    (state / "campaign.json").write_text(json.dumps(cfg))
    seen = {}
    real = ctl.subprocess.Popen

    def spy(cmd, **kw):
        seen.update(kw.get("env") or {})
        return real(cmd, **kw)

    monkeypatch.setattr(ctl.subprocess, "Popen", spy)
    c = make()
    c.step()
    assert seen.get("PIPELINE_WORKER_SLOTS") == "6"
    _end(c)


def test_a_running_job_survives_a_controller_restart_and_is_adopted(campaign):
    # D222 (found live 11-21: a controller restart killed the ornith baseline, job 25)
    make, main, state, mem = campaign
    store = CampaignStore(state / "campaign.db")
    job = store.add_job("bench", [sys.executable, "-c", "import time; time.sleep(1.5)"],
                        max_attempts=1)  # fmt: skip
    bad = store.add_job("bench", [sys.executable, "-c", "import time; time.sleep(1.5); "
                                  "raise SystemExit(3)"], max_attempts=1, deps=[job])
    store.close()
    c1 = make()
    c1.cfg.dispatch_stop = time.time()  # no segment: only the jobs matter here
    assert _until(c1, lambda: c1.store.job(job)["state"] == "running")
    pid = c1.store.job(job)["pid"]
    c1.store.close()  # the controller restarts (its children keep running)
    c2 = make()
    c2.cfg.dispatch_stop = time.time()
    c2._adopt()
    assert "job_adopted" in kinds(c2.store) and alive_pid(pid)
    assert _until(c2, lambda: c2.store.job(job)["state"] == "done")
    assert _until(c2, lambda: c2.store.job(bad)["state"] == "failed")
    assert c2.store.job(bad)["result"]["exit"] == 3


def alive_pid(pid):
    return ctl.alive(pid)


def test_a_light_job_is_not_stopped_at_the_critical_level(campaign):
    # D226 (found live 11-21: the ornith baseline on the live server was stopped at critical)
    make, main, state, mem = campaign
    store = CampaignStore(state / "campaign.db")
    light = store.add_job("bench", [sys.executable, "-c", "import time; time.sleep(30)",
                                    "--live-server"])  # fmt: skip
    heavy = store.add_job("convert", [sys.executable, "-c", "import time; time.sleep(30)"])
    store.close()
    c = make()
    c.cfg.dispatch_stop = time.time()
    assert _until(c, lambda: c.store.job(light)["state"] == "running")
    mem.gib = 24.0  # critical
    assert _until(c, lambda: c.store.job(light)["state"] == "running" and any(
        e["kind"] == "memory_level" for e in c.store.events()))
    assert not any(e["kind"] == "job_stopped_for_memory" for e in c.store.events())
    c.store.finish_job(light, "cancelled", {"why": "test"})
    c.store.finish_job(heavy, "cancelled", {"why": "test"})
    c.step()


def test_gpu_memory_is_read_per_process():
    # A16: the compute-apps query; an unavailable or failing query gives None, never an error
    from types import SimpleNamespace

    from pipeline_agents.campaign.controller import gpu_memory

    ok = SimpleNamespace(returncode=0, stdout="2870658, 17941\n123, 512\nbad line\n")
    assert gpu_memory(lambda *a, **k: ok) == {"2870658": 17.52, "123": 0.5}
    assert gpu_memory(lambda *a, **k: SimpleNamespace(returncode=9, stdout="")) is None

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    assert gpu_memory(missing) is None


def test_a_conversion_is_always_an_exclusive_job(tmp_path):
    # D237 (live 11-21: a conversion beside the pool caused a memory emergency)
    store = CampaignStore(tmp_path / "campaign.db")
    j = store.add_job("convert", ["true"], exclusive=False)
    k = store.add_job("download", ["true"], exclusive=False)
    assert store.job(j)["exclusive"] and not store.job(k)["exclusive"]
    store.close()
