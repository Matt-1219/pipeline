"""A native, checkpointed tool-calling loop for local models (ADR-044).

The OpenHands SDK runner drives the original bounded sessions (six calls, complete files).
An engineering session is a different shape: many small steps (search, view, edit, run
tests) over a working tree, on a 9B or 27B model with a 16-32K context. This loop is the
minimum that shape needs, written against the pool's OpenAI-compatible endpoint with the
standard library only (mini-SWE-agent's observation: the loop itself should be simple):

- **Durable transcript.** Every model answer and tool result is appended to ``events.jsonl``
  before the next step. A session killed at any point resumes from the transcript: completed
  steps are never re-run and their model calls are not paid for again.
- **Bounded context.** Old tool results are elided (first lines kept) once the prompt
  exceeds its budget, oldest first, in batches so the cached prompt prefix stays stable
  between compactions (SWE-agent's last-n-observations processor, with its "polling" fix).
  The budget is calibrated from the server's own token counts, not a guessed ratio.
- **Stuck detection** on what the model *did*, not on its prose: the same call with the
  same result, the same failing call, or two calls alternating (OpenHands' stuck-detector
  scenarios, compared on normalized arguments). One nudge, then the session ends.
- **Accounting.** Steps, wall time and tokens are bounded; every tool result ends with what
  is left (D57: a small model plans its calls when it can see the budget).

The loop knows nothing about repositories. Tools are plain callables; a tool ends the
session by returning ``ToolResult(finish=...)``.
"""

import json
import re
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from .. import deadlines
from ..contracts import InfrastructureFailure


class ContextOverflow(RuntimeError):
    """The server refused the prompt as larger than the slot's context."""


@dataclass
class ToolResult:
    text: str
    error: bool = False
    finish: dict | None = None  # ends the session with this result


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema of the arguments object
    handler: Callable[[dict], ToolResult]

    def schema(self):
        return {"type": "function", "function": {"name": self.name,
                                                 "description": self.description,
                                                 "parameters": self.parameters}}  # fmt: skip


@dataclass
class Limits:
    max_steps: int = 30  # tool calls
    max_seconds: float = 1500.0
    max_tokens: int = 4096  # per model answer
    call_timeout: float = 900.0
    context_tokens: int = 14_000  # prompt budget (slot context minus answer and margin)
    keep_recent: int = 4  # tool results never elided
    observation_chars: int = 7000  # one tool result, as shown to the model
    stuck_repeats: int = 3
    max_silent: int = 2  # consecutive answers without a tool call
    # The tool that hands in the session's result. With one call left the model is offered
    # this tool alone and told so (run eng-1112-a: a 27B review used all 14 calls reading
    # and never gave a verdict, although every result showed the calls left).
    final_tool: str | None = None
    # Tools that commit work (a planner's add_item). If none has succeeded once
    # ``commit_at`` of the calls are used, the model is told to stop reading; halfway through
    # the rest it is offered only these tools and the final tool (2026-11-13: a 27B planner
    # used 44 of 45 calls re-reading three files and added no item).
    commit_tools: tuple = ()
    commit_at: float = 0.0
    commit_offer: tuple = ()  # further tools still offered in the commit phase
    # D198 (2026-11-20): when a call's result is elided, also shorten its long argument values
    # (window 5 of 2026-11-19 ended with "prompt cannot be reduced further": every try_code call
    # resent whole files as arguments, which compaction never elided). Opt-in (Flash windows).
    elide_arguments: bool = False
    # D110: the model's uncontended decode rate (tok/s). A call is charged at most its prefill
    # plus its output at this rate; slower decoding is other models sharing the GPU
    # (2026-11-14: Ornith at ~7 tok/s instead of 15-20 while the 27B decoded) and is not
    # charged, like queueing. None: charge the server's time as measured.
    rate_floor: float | None = None
    # D158 (experimental, off by default): the reasoning budget of a turn that follows only
    # navigation results (view/search/references without an error). 2026-11-17: every
    # reading turn of a 27B implementer reached the 2,048-token cap (about 210 charged
    # seconds each) to choose the next file to view; diagnosis after tests keeps the full
    # budget. None: every turn has the client's budget.
    navigation_reasoning: int | None = None
    navigation_tools: tuple = ("search", "view", "references")


OUTPUT_BOOST = 2  # output budget factor after a cut-off or unparsable answer (D108)
FINAL_GRACE = 2  # extra steps for correcting refused final submissions (D108)
MAX_RESERVED = 3  # refused non-final calls at the last step before the session ends
FINAL_TIME = 0.85  # D139: share of the charged time after which a judging session must decide


RETRY_BACKOFF = (20.0, 60.0, 180.0)  # D108: seconds between retries of a failed server call
SERVED_SECONDS = 30.0  # D150: an attempt this long reached a working server
MAX_SERVER_FAILURES = 8  # D150: bound on all failed attempts of one call


class PoolClient:
    """Chat completions with tools on a platform-owned llama.cpp server (loopback only)."""

    def __init__(self, endpoint, key, temperature=0.2, reasoning_budget=None, extra=None,
                 ctx_per_slot=None):  # fmt: skip
        from ..pool_host import EXTERNAL_MODELS

        self.model = EXTERNAL_MODELS.get(endpoint)  # external pools: "url#server" -> model
        endpoint = endpoint.split("#", 1)[0]
        if not re.match(r"^http://(127\.0\.0\.1|localhost)(:\d+)?$", endpoint.rstrip("/")):
            from ..config import CONFIG

            pool_cfg = CONFIG["pool"]
            remote_ok = (pool_cfg["mode"] == "external" and pool_cfg.get("allow_remote")
                         and re.match(r"^https://[^\s/]+(/[^\s]*)?$", endpoint.rstrip("/")))
            if not remote_ok:
                raise PermissionError("model endpoints must be loopback (remote endpoints need "
                                      "pool.mode = 'external', pool.allow_remote and https)")
        self.endpoint, self.key = endpoint.rstrip("/"), key
        self.ctx_per_slot = ctx_per_slot  # D149: the server's context per slot, when known
        self.options = {"temperature": temperature, **(extra or {})}
        if reasoning_budget is not None:
            self.options["reasoning_budget_tokens"] = reasoning_budget

    def chat(self, messages, tools, max_tokens, timeout):
        """One chat completion. D108: an unreachable server or a 5xx is retried with a bounded
        backoff (a completion is stateless, so a retry is safe): a pool restart or a server
        that died and was brought back no longer ends the session or the driver (live
        2026-11-14: a 70 s pool restart killed the planning driver)."""
        backoff = getattr(self, "retry_backoff", RETRY_BACKOFF)
        pause = getattr(self, "sleep", time.sleep)
        clock = getattr(self, "clock", time.monotonic)
        streak, failures = 0, 0
        while True:
            started = clock()
            try:
                return self._chat_once(messages, tools, max_tokens, timeout)
            except InfrastructureFailure:
                failures += 1
                # D150: a failure after an attempt the server was clearly serving (it ran for
                # SERVED_SECONDS or more) is a new outage, with the full backoff again. Live
                # 2026-11-16: a planner call used its three retries during a 3.5-minute pool
                # outage, was then being answered, and the next pool restart ended the driver.
                if clock() - started >= SERVED_SECONDS:
                    streak = 0
                if streak >= len(backoff) or failures > MAX_SERVER_FAILURES:
                    raise
                pause(backoff[streak])
                streak += 1

    def _chat_once(self, messages, tools, max_tokens, timeout):
        body = {"messages": messages, "max_tokens": max_tokens, **self.options}
        if getattr(self, "model", None):  # external OpenAI-compatible servers route by model
            body["model"] = self.model
        if tools:
            body.update(tools=tools, tool_choice="auto")
        request = urllib.request.Request(
            self.endpoint + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")[:600]
            if exc.code == 400 and re.search(r"context|too large|exceed", detail, re.I):
                raise ContextOverflow(detail) from exc
            if exc.code >= 500 and "parse tool call arguments" in detail:
                # The server could not parse the model's own tool call (2026-11-14: a planner's
                # add_item argument string cut off without its closing quote). A model-output
                # error, not infrastructure: the loop tells the model (bounded like an answer
                # without a tool call) instead of the run dying.
                return {"content": "", "reasoning": "", "tool_calls": [], "usage": {},
                        "finish_reason": "malformed_tool_call", "error": detail[:300]}
            if exc.code >= 500:
                raise InfrastructureFailure(f"model server error {exc.code}: {detail}") from exc
            raise RuntimeError(f"model request rejected ({exc.code}): {detail}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise TimeoutError("model call timed out") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            if isinstance(getattr(exc, "reason", None), (TimeoutError, socket.timeout)):
                raise TimeoutError("model call timed out") from exc
            raise InfrastructureFailure(f"model server unreachable: {exc}") from exc
        choice = data["choices"][0]
        message = choice.get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            calls.append({"id": call.get("id") or f"call_{len(calls)}",
                          "name": function.get("name", ""),
                          "arguments": function.get("arguments", "")})  # fmt: skip
        return {"content": message.get("content") or "",
                "reasoning": message.get("reasoning_content") or "",
                "tool_calls": calls, "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage") or {}, "timings": data.get("timings") or {}}


# D110: a call's wall time minus the server's own prefill and decode time is time spent
# waiting for a slot (less this allowance for transfer and parsing); the session budget does
# not count it, and a session stops at WALL_FACTOR times its budget of wall time.
QUEUE_SLACK = 2.0
WALL_FACTOR = 3.0
QUEUE_ALLOWANCE = 900.0  # extra HTTP time a call may spend queued

_EMBEDDED = (
    re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S),
    re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S),
)


def embedded_call(content, names):
    """A tool call a model wrote into its answer text instead of the tool-call channel:
    ``{"name": ..., "arguments": {...}}`` inside a tag or a JSON fence. None if absent."""
    for pattern in _EMBEDDED:
        for raw in pattern.findall(content or ""):
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if isinstance(data, dict) and data.get("name") in names and isinstance(
                    data.get("arguments", data.get("parameters")), dict):  # fmt: skip
                return {"id": "embedded_0", "name": data["name"],
                        "arguments": data.get("arguments", data.get("parameters"))}
    return None


def parse_arguments(raw):
    """(arguments dict, error text). Model output is untrusted: anything but a JSON object
    is an error the model is told about, never an exception."""
    if isinstance(raw, dict):
        return raw, None
    try:
        value = json.loads(raw) if (raw or "").strip() else {}
    except ValueError as exc:
        return None, f"arguments are not valid JSON ({exc.msg} at character {exc.pos})"
    if not isinstance(value, dict):
        return None, "arguments must be a JSON object"
    return value, None


_TYPES = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict,
          "number": (int, float)}  # fmt: skip


def validate_arguments(schema, args):
    """Arguments reduced to the declared properties, or an error text. Undeclared keys are
    dropped (small models add ``security_risk`` and the like); a missing required key or a
    wrong type is reported with the expected form."""
    properties = schema.get("properties", {})
    clean = {}
    for key, spec in properties.items():
        if key not in args or args[key] is None:
            continue
        value, expected = args[key], _TYPES.get(spec.get("type"))
        if spec.get("type") == "integer" and isinstance(value, str) and value.strip().lstrip(
                "-").isdigit():  # fmt: skip
            value = int(value)
        if spec.get("type") == "integer" and isinstance(value, bool):
            return None, f"{key!r} must be an integer"
        if expected and not isinstance(value, expected):
            return None, f"{key!r} must be of type {spec.get('type')}"
        clean[key] = value
    missing = [k for k in schema.get("required", ()) if k not in clean]
    if missing:
        return None, (f"missing required argument{'s' if len(missing) > 1 else ''} "
                      f"{', '.join(missing)}; expected {{{', '.join(properties)}}}")
    return clean, None


def signature(name, args):
    return name + ":" + json.dumps(args, sort_keys=True, default=str)


@dataclass
class Outcome:
    status: str  # finished, steps, timeout, stuck, silent, context, error, deadline
    result: dict | None = None
    steps: int = 0
    seconds: float = 0.0
    model_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    detail: str = ""

    def as_record(self):
        return {k: (round(v, 2) if isinstance(v, float) else v)
                for k, v in self.__dict__.items()}  # fmt: skip


BASE_SLOT_CONTEXT = 32768  # the slot context the session limits were sized for


def fit_limits(limits: "Limits", client) -> "Limits":
    """D149: session limits for the client's server. The limits were sized for 32K-token
    slots (22K prompt + 6K answer for a 27B implementer); on a larger slot the prompt budget
    and the size of one tool result grow in proportion (2026-11-16: 27B sessions whose context
    was compacted submitted 2 of 33 times, uncompacted ones 36 of 46). Never shrinks."""
    ctx = getattr(client, "ctx_per_slot", None)
    if not isinstance(ctx, int) or ctx <= BASE_SLOT_CONTEXT:
        return limits
    scale = ctx / BASE_SLOT_CONTEXT
    return replace(limits, context_tokens=int(limits.context_tokens * scale),
                   observation_chars=int(limits.observation_chars * scale))


ARGUMENT_KEEP = 300  # D198: characters of a long argument value kept once its call is elided


def _sendable(raw) -> str:
    """D259 (live 11-23: a cut-off add_item kept its broken arguments in the history, and the
    server, which parses every tool call it is sent, refused each following request within
    milliseconds until the session ended silent): arguments that are not a JSON object are sent
    as a valid stand-in; the raw text stays in the session's events, and the model was already
    told the call was not valid."""
    if not isinstance(raw, str):
        return json.dumps(raw)
    args, problem = parse_arguments(raw)
    if problem is None and isinstance(args, dict):
        return raw
    return json.dumps({"_invalid": f"these arguments were not valid JSON ({len(raw)} characters, "
                                   "probably cut off); the call was not run"})


def _short_arguments(raw) -> str:
    """The arguments of an elided call as valid JSON, long values shortened (D198). The full
    arguments stay in the session's events; only the prompt shows the short form."""
    args, problem = parse_arguments(raw) if isinstance(raw, str) else (raw, None)
    if problem is not None or not isinstance(args, dict):
        text = raw if isinstance(raw, str) else json.dumps(raw)
        return json.dumps({"_elided": f"arguments of an earlier call ({len(text)} chars)"})

    def short(v):
        text = v if isinstance(v, str) else json.dumps(v)
        if len(text) <= ARGUMENT_KEEP:
            return v
        return f"{text[:ARGUMENT_KEEP]}... [elided from the context: {len(text)} chars]"

    return json.dumps({k: short(v) for k, v in args.items()})


LARGE_CALL_CHARS = 4000  # D254: a cut-off call at least this long is told to write in parts


def _cut_at(error: str) -> int | None:
    """The character column a server's tool-call parse error names (where the call was cut)."""
    m = re.search(r"column (\d+)", error or "")
    return int(m.group(1)) if m else None


@dataclass
class ToolLoop:
    # D250: an optional callable returning what a commit still needs (appended to the commit
    # nudge, so a precondition is met while there are calls left)
    commit_hint = None

    def _commit_hint(self) -> str:
        try:
            text = self.commit_hint() if self.commit_hint else ""
        except Exception:  # noqa: BLE001 - a hint never stops the loop
            return ""
        return f" {text}" if text else ""

    client: object
    tools: list
    system: str
    task: str
    log: Path  # session directory: events.jsonl lives here
    limits: Limits = field(default_factory=Limits)
    footer: Callable[[], str] | None = None  # session state appended to each tool result
    checkpoint: Callable[[int, dict], None] | None = None  # (tool index, tool event)
    recover: Callable[[], tuple] | None = None  # -> (tool index, tool event) last saved
    clock: Callable[[], float] = time.monotonic
    # sessions outside the scheduler (planning, plan review) observe the run's deadlines
    # (``deadlines.current()``): past the completion deadline they end at the next step
    # boundary with status "deadline" (uncharged; resumed from the transcript). Scheduler units
    # are bounded by the scheduler's own drain instead.
    deadline_aware: bool = False

    def __post_init__(self):
        self.limits = fit_limits(self.limits, self.client)  # D149
        self.log.mkdir(parents=True, exist_ok=True)
        self.events_path = self.log / "events.jsonl"
        self.by_name = {t.name: t for t in self.tools}
        self.events = []
        self.elided_upto = 0  # tool results with index <= this are shown elided
        self.chars_per_token = 3.2
        self.resumed = False
        if self.events_path.exists():
            self._load()

    # ---- transcript
    def _append(self, event):
        event = {"seq": len(self.events) + 1, "t": round(time.time(), 3), **event}
        with self.events_path.open("a") as f:
            f.write(json.dumps(event) + "\n")
            f.flush()
        self.events.append(event)
        return event

    def _load(self):
        lines = self.events_path.read_text().splitlines()
        events = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except ValueError:
                break  # a torn final line from a crash: everything before it is intact
        # an "end" event closes a session; a resumed session continues past a
        # non-terminal end (limits may have been raised) but never past "finished"
        self.events = events
        if len(events) != len(lines):
            self.events_path.write_text("".join(json.dumps(e) + "\n" for e in events))
        for e in events:
            if e["type"] == "compact":
                self.elided_upto = max(self.elided_upto, e["upto"])
        self.resumed = bool(events)

    def _tool_events(self):
        return [e for e in self.events if e["type"] == "tool"]

    def _max_steps(self):
        """The step limit, plus one step for each refused call of the final tool, at most
        FINAL_GRACE (D108: a session whose final submission was refused at its last step
        could not correct it; live 2026-11-14 twice: plan reviews refused by D105 and by
        D111 at the last call ended without a verdict)."""
        final = self.limits.final_tool
        refused = sum(1 for e in self._tool_events() if final and e.get("name") == final
                      and e.get("error") and not e.get("reserved"))  # fmt: skip
        return self.limits.max_steps + min(FINAL_GRACE, refused)

    def _large_call_advice(self, cut: int | None) -> str:
        """D254 (live 11-23: an evaluation author sent one 15,000-character create_file four
        times, cut at the same column each time, and ended silent): a large cut-off call is
        told its size, to send half of it per call, and that repeating it fails the same way."""
        if not cut:
            return ""
        before = [e.get("cut_at") for e in self.events
                  if e["type"] == "nudge" and e.get("cut_at")]  # fmt: skip (earlier cuts)
        # amendment (live 11-23, E3 planner: an add_item cut at column 939 three times running,
        # then the session ended silent): a repeat at the same place is named at any size
        again = (" The same call was cut at the same place again: sending it unchanged will "
                 "fail the same way. Write the arguments differently: shorter text, fewer "
                 "nested quotes and escapes." if cut in before else "")
        if cut < LARGE_CALL_CHARS:
            return again
        return (f" Your arguments were cut off after about {cut:,} characters, the output "
                f"limit of one call. Send at most {cut // 2:,} characters per call: write a "
                "large file in parts (create_file with the first part, then edit to add the "
                "rest)." + again)

    def _output_budget(self):
        """``max_tokens`` for the next call: doubled right after an answer that was cut off at
        the limit or whose tool call could not be parsed (D108; live 2026-11-14: a plan
        review's verdict with ten findings was cut mid-JSON three times at 4,096 tokens and
        the session ended without a verdict)."""
        last = next((e for e in reversed(self.events) if e["type"] in ("assistant", "tool")),
                    None)  # fmt: skip
        cut = last is not None and (
            (last["type"] == "assistant"
             and last.get("finish_reason") in ("length", "malformed_tool_call"))
            or (last["type"] == "tool" and last.get("error")
                and "not valid JSON" in str(last.get("text_key", ""))))  # fmt: skip
        return self.limits.max_tokens * (OUTPUT_BOOST if cut else 1)

    def _steps(self):
        """Tool calls that count against max_steps (a reserved refusal does not)."""
        return sum(1 for e in self._tool_events() if not e.get("reserved"))

    def _reserve(self, call, step):
        """Answer a call that would use the last step, which belongs to the final tool
        (found live 2026-11-13: a plan reviewer sent two calls in one answer at 14 of 16,
        so the turn that offers only the final tool never came and no verdict was given)."""
        text = (f"Not run: your last tool call is reserved for {self.limits.final_tool}. "
                f"Call {self.limits.final_tool} now, with what you have established.")
        return self._append({"type": "tool", "step": step, "call_id": call["id"],
                             "name": call["name"], "args": {}, "signature": "reserved",
                             "error": True, "text_key": text, "text": text, "seconds": 0.0,
                             "finish": None, "reserved": True})  # fmt: skip

    def _commit_phase(self, step):
        """(soft reached, hard reached, allowed tool names, hard step) while no commit tool
        has succeeded, else None. D131: by calls or by the charged time, whichever comes
        first (2026-11-15: 27B sessions under contention ended at their time limit after 16-24
        of 40 calls, before the call-based nudge at 20 could fire)."""
        lim = self.limits
        if not (lim.commit_tools and lim.commit_at) or any(
                e["type"] == "tool" and e.get("name") in lim.commit_tools and not e.get("error")
                for e in self.events):  # fmt: skip
            return None
        soft = int(lim.commit_at * lim.max_steps)
        hard = soft + (lim.max_steps - soft) // 2
        used = self._elapsed() / lim.max_seconds if lim.max_seconds else 0.0
        hard_at = lim.commit_at + (1 - lim.commit_at) / 2
        allowed = set(lim.commit_tools) | set(lim.commit_offer) | {lim.final_tool} - {None}
        return (step >= soft or used >= lim.commit_at, step >= hard or used >= hard_at,
                {a for a in allowed if a in self.by_name}, hard)

    def _pending_calls(self):
        """Tool calls of the last assistant event that have no result yet."""
        last = next((e for e in reversed(self.events) if e["type"] in ("assistant", "nudge")),
                    None)  # fmt: skip
        if last is None or last["type"] != "assistant":
            return []
        done = {e["call_id"] for e in self.events if e["type"] == "tool"
                and e["seq"] > last["seq"]}  # fmt: skip
        return [c for c in last["tool_calls"] if c["id"] not in done]

    # ---- prompt
    def _shown(self, event, index):
        text = event["text"]
        if index <= self.elided_upto:
            head = "\n".join(text.splitlines()[:3])[:240]
            return (f"{head}\n[earlier result elided: {len(text)} characters; call the tool "
                    "again if you need it]")
        return text

    def messages(self):
        out = [{"role": "system", "content": self.system},
               {"role": "user", "content": self.task}]  # fmt: skip
        index = 0
        elided = set()
        if self.limits.elide_arguments and self.elided_upto:
            elided = {t["call_id"] for t in self._tool_events()[:self.elided_upto]}
        for e in self.events:
            if e["type"] == "assistant":
                if not e["content"] and not e["tool_calls"]:
                    continue  # a call that timed out: nothing was said
                message = {"role": "assistant", "content": e["content"]}
                if e["tool_calls"]:
                    message["tool_calls"] = [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"],
                                      "arguments": _short_arguments(c["arguments"])
                                      if c["id"] in elided else _sendable(c["arguments"])}}
                        for c in e["tool_calls"]]  # fmt: skip
                out.append(message)
            elif e["type"] == "tool":
                index += 1
                out.append({"role": "tool", "tool_call_id": e["call_id"],
                            "content": self._shown(e, index)})  # fmt: skip
            elif e["type"] == "nudge":
                out.append({"role": "user", "content": e["text"]})
        return out

    def _size(self, messages):
        return sum(len(m.get("content") or "") + sum(len(json.dumps(c)) for c in
                                                     m.get("tool_calls", ()))
                   for m in messages)  # fmt: skip

    def _compact(self, force=False):
        """Elide old tool results when the prompt exceeds its budget. Returns False when
        nothing more can be elided."""
        budget = self.limits.context_tokens * self.chars_per_token
        total = len(self._tool_events())
        if not force and self._size(self.messages()) <= budget:
            return True
        target = budget * 0.7  # hysteresis: several turns pass before the next compaction
        upto = self.elided_upto
        while upto < total - self.limits.keep_recent:
            upto += 1
            self.elided_upto = upto
            if self._size(self.messages()) <= target:
                break
        changed = upto != next((e["upto"] for e in reversed(self.events)
                                if e["type"] == "compact"), 0)  # fmt: skip
        if changed:
            self._append({"type": "compact", "upto": upto})
        return self._size(self.messages()) <= budget or changed

    # ---- stuck detection
    def _stuck(self):
        """(reason or None) over the trailing tool calls."""
        tools = self._tool_events()
        n = self.limits.stuck_repeats
        if len(tools) >= n:
            tail = tools[-n:]
            if len({t["signature"] for t in tail}) == 1:
                if len({t["text_key"] for t in tail}) == 1:
                    return "the same call returned the same result"
                if all(t["error"] for t in tail):
                    return "the same call failed"
        if len(tools) >= 6:
            tail = [t["signature"] for t in tools[-6:]]
            if tail[0] == tail[2] == tail[4] and tail[1] == tail[3] == tail[5] and (
                    tail[0] != tail[1]):  # fmt: skip
                return "two calls alternated without progress"
        return None

    def _silent_streak(self):
        """Consecutive nudges for answers without a tool call (a tool call resets it)."""
        count = 0
        for e in reversed(self.events):
            if e["type"] == "nudge" and e.get("kind") == "silent":
                count += 1
            elif e["type"] == "tool":
                break
        return count

    # ---- execution
    def _execute(self, call, step):
        started = self.clock()
        name = call["name"]
        tool = self.by_name.get(name)
        args, finish, error = {}, None, False
        if tool is None:
            text, error = (f"Unknown tool {name!r}. Available tools: "
                           f"{', '.join(self.by_name)}."), True
        else:
            raw, problem = parse_arguments(call["arguments"])
            if problem is None:
                args, problem = validate_arguments(tool.parameters, raw)
            if problem is not None:
                text, error, args = f"Invalid call to {name}: {problem}.", True, {}
            else:
                try:
                    result = tool.handler(args)
                    text, error, finish = result.text, result.error, result.finish
                except Exception as exc:  # a tool bug must not end the session silently
                    text, error = f"Tool {name} failed: {type(exc).__name__}: {exc}", True
        limit = self.limits.observation_chars
        if len(text) > limit:
            head = limit * 2 // 3
            text = (text[:head] + f"\n...[{len(text) - limit} characters omitted]...\n"
                    + text[-(limit - head):])
        event = {"type": "tool", "step": step, "call_id": call["id"], "name": name,
                 "args": args, "signature": signature(name, args), "error": error,
                 "text_key": text[:2000], "seconds": round(self.clock() - started, 3),
                 "finish": finish}  # fmt: skip
        return event, text

    def _elapsed(self):
        """Time charged to the session's budget: tool time and model calls, minus the time a
        call waited for a server slot (D110: with more sessions than 27B slots, a queued
        session used to reach its time limit while others decoded)."""
        return sum(e.get("seconds", 0.0) - e.get("queued", 0.0) for e in self.events
                   if e["type"] in ("assistant", "tool"))  # fmt: skip

    def _wall(self):
        return sum(e.get("seconds", 0.0) for e in self.events
                   if e["type"] in ("assistant", "tool"))  # fmt: skip

    def _turn_reasoning(self):
        """D158: the reasoning budget for the next call: ``navigation_reasoning`` when the
        last answer called only navigation tools and none of them failed, else None (the
        client's own budget)."""
        if self.limits.navigation_reasoning is None:
            return None
        answers = [e for e in self.events if e["type"] == "assistant"]
        if not answers or not answers[-1].get("tool_calls"):
            return None
        ids = {c.get("id") for c in answers[-1]["tool_calls"]}
        results = [e for e in self.events if e["type"] == "tool" and e.get("call_id") in ids]
        if not results or any(e.get("error") for e in results):
            return None
        if all(e.get("name") in self.limits.navigation_tools for e in results):
            return self.limits.navigation_reasoning
        return None

    def _set_reasoning(self):
        """Apply the turn's budget to a pool client (one that carries the option); returns
        the budget sent, or None when the client has no reasoning budget."""
        options = getattr(self.client, "options", None)
        if not isinstance(options, dict) or "reasoning_budget_tokens" not in options:
            return None
        if getattr(self, "_full_reasoning", None) is None:
            self._full_reasoning = options["reasoning_budget_tokens"]
        turn = self._turn_reasoning()
        options["reasoning_budget_tokens"] = (min(turn, self._full_reasoning) if turn
                                              else self._full_reasoning)  # fmt: skip
        return options["reasoning_budget_tokens"]

    def _outcome(self, status, result=None, detail=""):
        assistants = [e for e in self.events if e["type"] == "assistant"]
        outcome = Outcome(
            status, result, self._steps(), self._elapsed(),
            sum(e["seconds"] for e in assistants),
            sum((e.get("usage") or {}).get("prompt_tokens", 0) for e in assistants),
            sum((e.get("usage") or {}).get("completion_tokens", 0) for e in assistants),
            detail)  # fmt: skip
        self._append({"type": "end", **outcome.as_record()})
        return outcome

    def _budget_line(self, step):
        left = self._max_steps() - step
        text = (f"[{left} tool call{'s' if left != 1 else ''} left; "
                f"{int(self._elapsed())} of {int(self.limits.max_seconds)} s used")
        if self.footer is not None:
            extra = self.footer()
            if extra:
                text += "; " + extra
        return text + "]"

    def _run_call(self, call, step):
        index = len(self._tool_events()) + 1
        event, text = self._execute(call, step)
        event["text"] = text + "\n" + self._budget_line(step)
        if self.checkpoint is not None:
            self.checkpoint(index, event)  # state first: the event is replayed from it
        return self._append(event)

    def run(self) -> Outcome:
        limits = self.limits
        if self.events and self.events[-1]["type"] == "end":
            last = self.events[-1]
            if last["status"] == "finished":
                return Outcome(**{k: last[k] for k in Outcome.__dataclass_fields__})
        elif not self.events:
            self._append({"type": "start", "system_chars": len(self.system),
                          "task_chars": len(self.task),
                          "tools": [t.name for t in self.tools]})  # fmt: skip
        # a crash between saving state and logging the tool result: replay the result
        if self.recover is not None:
            index, event = self.recover()
            if event is not None and index == len(self._tool_events()) + 1:
                self._append({k: v for k, v in event.items() if k not in ("seq", "t")})
        schemas = [t.schema() for t in self.tools]
        final = limits.final_tool if limits.final_tool in self.by_name else None
        while True:
            step = self._steps()
            for call in self._pending_calls():
                if step >= self._max_steps():
                    break
                if final and call["name"] != final and step == self._max_steps() - 1:
                    if sum(1 for e in self._tool_events() if e.get("reserved")) >= (
                            MAX_RESERVED):  # fmt: skip
                        # 2026-11-14: a model that keeps calling other tools when only the
                        # final tool is offered was refused forever without using a step
                        # (bounded only by the session's time limit)
                        return self._outcome("steps", detail=f"{limits.max_steps - 1} tool "
                                             f"calls used and {MAX_RESERVED} calls refused "
                                             f"instead of {final}")  # fmt: skip
                    self._reserve(call, step)
                    continue
                phase = self._commit_phase(step)
                if phase is not None and phase[1] and call["name"] not in phase[2]:
                    step += 1
                    text = (f"Not run: only {', '.join(sorted(phase[2]))} are available now. "
                            f"Commit your work with {' or '.join(limits.commit_tools)}.")
                    self._append({"type": "tool", "step": step, "call_id": call["id"],
                                  "name": call["name"], "args": {}, "signature": "commit-phase",
                                  "error": True, "text_key": text, "text": text,
                                  "seconds": 0.0, "finish": None})  # fmt: skip
                    continue
                step += 1
                event = self._run_call(call, step)
                if event["finish"] is not None:
                    return self._outcome("finished", event["finish"])
            nudged_at = next((e["at_tools"] for e in reversed(self.events)
                              if e["type"] == "nudge" and e.get("kind") == "stuck"), None)
            reason = self._stuck() if nudged_at != step else None  # judge new calls only
            if reason:
                if nudged_at is not None:
                    return self._outcome("stuck", detail=reason)
                self._append({"type": "nudge", "kind": "stuck", "at_tools": step, "text": (
                    f"You are repeating yourself: {reason} {limits.stuck_repeats} times. "
                    "Do not send that call again. Re-read the last result, then take a "
                    "different step (view the code involved, change the edit, or run the "
                    "tests).")})  # fmt: skip
            if step >= self._max_steps():
                return self._outcome("steps", detail=f"{self._max_steps()} tool calls used")
            if self.deadline_aware and deadlines.finished():
                return self._outcome("deadline", detail="the run's completion deadline")
            remaining = limits.max_seconds - self._elapsed()
            if remaining < 20:
                return self._outcome("timeout", detail="session time limit")
            if self._wall() >= WALL_FACTOR * limits.max_seconds:
                return self._outcome("timeout", detail="wall-clock ceiling (slots were busy)")
            if not self._compact():
                return self._outcome("context", detail="prompt cannot be reduced further")
            offered = schemas
            phase = self._commit_phase(step)
            if phase is not None:
                soft_hit, hard_hit, allowed, hard = phase
                if soft_hit and not any(e["type"] == "nudge" and e.get("kind") == "commit"
                                        for e in self.events):  # fmt: skip
                    self._append({"type": "nudge", "kind": "commit", "text": (
                        f"You have used {step} of {limits.max_steps} tool calls and "
                        f"{int(self._elapsed())} of {int(limits.max_seconds)} s, and have not "
                        f"called {' or '.join(limits.commit_tools)} yet. Stop reading: what "
                        "you have read is enough to start. Commit your work now; from call "
                        f"{hard} on, or three quarters of your time, only "
                        f"{', '.join(sorted(allowed))} are available."
                        + self._commit_hint())})  # fmt: skip
                if hard_hit:
                    offered = [t.schema() for name, t in self.by_name.items() if name in allowed]
            if limits.final_tool in self.by_name and step >= self._max_steps() - 1:
                offered = [self.by_name[limits.final_tool].schema()]
                if not any(e["type"] == "nudge" and e.get("kind") == "final"
                           for e in self.events):  # fmt: skip
                    self._append({"type": "nudge", "kind": "final", "text": (
                        f"You have one tool call left. Call {limits.final_tool} now, with "
                        "what you have established so far.")})  # fmt: skip
            elif (limits.final_tool in self.by_name and not limits.commit_tools
                  and limits.max_seconds and self._elapsed() >= FINAL_TIME * limits.max_seconds):
                # D139 (2026-11-16): a judging session (review, plan review, adjudication)
                # reached the right conclusion and ran out of time before deciding; its last
                # calls are its verdict, by time as well as by steps
                offered = [self.by_name[limits.final_tool].schema()]
                if not any(e["type"] == "nudge" and e.get("kind") == "final_time"
                           for e in self.events):  # fmt: skip
                    self._append({"type": "nudge", "kind": "final_time", "text": (
                        f"Your time is almost used ({int(self._elapsed())} of "
                        f"{int(limits.max_seconds)} s). Call {limits.final_tool} now, with what "
                        "you have established so far.")})  # fmt: skip
            started = self.clock()
            # D110: the HTTP timeout leaves room for waiting in the server's queue (not
            # charged); the charged budget is enforced after the call from its timings
            wall_left = WALL_FACTOR * limits.max_seconds - self._wall()
            timeout = max(20.0, min(limits.call_timeout, remaining) + min(
                QUEUE_ALLOWANCE, max(0.0, wall_left - min(limits.call_timeout, remaining))))
            if self.deadline_aware:  # a call in flight never outlives the hard deadline
                timeout = max(1.0, min(timeout, deadlines.hard_left()))
            budget = self._set_reasoning()  # D158: per-turn reasoning budget (when enabled)
            try:
                answer = self.client.chat(self.messages(), offered, self._output_budget(),
                                          timeout)  # fmt: skip
            except ContextOverflow:
                if not self._compact(force=True):
                    return self._outcome("context", detail="server refused the prompt size")
                self.chars_per_token *= 0.8
                continue
            except TimeoutError:
                self._append({"type": "assistant", "content": "", "tool_calls": [],
                              "seconds": round(self.clock() - started, 3),
                              "finish_reason": "timeout", "usage": {}})  # fmt: skip
                return self._outcome("timeout", detail="a model call exceeded its time limit")
            seconds = self.clock() - started
            timings = answer.get("timings") or {}
            served = ((timings.get("prompt_ms") or 0) + (timings.get("predicted_ms") or 0)) / 1000
            queued = round(seconds - served - QUEUE_SLACK, 3) if served else 0.0
            if served and limits.rate_floor and timings.get("predicted_n"):
                fair = ((timings.get("prompt_ms") or 0) / 1000
                        + timings["predicted_n"] / limits.rate_floor)
                if served > fair:  # contention: decoding slower than the model can alone
                    queued = round(max(queued, 0.0) + served - fair, 3)
            usage = answer.get("usage") or {}
            if usage.get("prompt_tokens"):
                measured = self._size(self.messages()) / usage["prompt_tokens"]
                self.chars_per_token = min(4.5, max(1.8, measured))
            calls = answer["tool_calls"]
            if not calls:
                found = embedded_call(answer["content"], self.by_name)
                calls = [found] if found else []
            self._append({"type": "assistant", "content": answer["content"],
                          "reasoning": answer["reasoning"][:4000], "tool_calls": calls,
                          "finish_reason": answer.get("finish_reason"), "usage": usage,
                          "timings": {k: timings.get(k) for k in
                                      ("prompt_n", "predicted_n", "predicted_per_second",
                                       "cache_n", "prompt_ms", "predicted_ms")},
                          "seconds": round(seconds, 3),
                          **({"queued": queued} if queued > 0 else {}),
                          **({"reasoning_budget": budget} if budget is not None
                             else {})})  # fmt: skip
            if not calls:
                if self._silent_streak() >= limits.max_silent:
                    return self._outcome("silent", detail="answers without a tool call")
                truncated = answer.get("finish_reason") == "length"
                if answer.get("finish_reason") == "malformed_tool_call":
                    error = str(answer.get("error", ""))
                    self._append({"type": "nudge", "kind": "silent", "cut_at": _cut_at(error),
                                  "text": (
                        "Your last tool call was not run: its arguments were not valid JSON ("
                        + error[:200] + "). It was probably cut off. "
                        "Call the tool again with valid JSON arguments and shorter text "
                        "fields." + self._large_call_advice(_cut_at(error)))})  # fmt: skip
                    continue
                self._append({"type": "nudge", "kind": "silent", "text": (
                    ("Your answer was cut off at the token limit before any tool call. "
                     "Reason briefly and " if truncated else "You answered without a tool "
                     "call. Nothing happens until you ") + "call a tool. When the work is "
                    "complete, call the tool that submits it.")})  # fmt: skip
