"""The strategic planner's system prompt: authoritative text, auditable corrections, assembly
into each strategic session, and the record of what the model actually received.

The prompt (``STRATEGIC_PROMPT.md`` by default; ``strategic.master_prompt`` in pipeline.toml names
your own) is the behavioural specification of the strategic model, in nineteen numbered
sections. Corrections are not edits of that text: they are entries of ``PROMPT_OVERLAY.json``
(``strategic.prompt_overlay``), each with its reason, applied at assembly; an entry whose text is
no longer in the prompt fails the assembly (no silent drift).

Assembly depends on the context the model is served with:

- **full** (context >= FULL_CONTEXT): every section, overlaid, in the system prompt of every
  invocation, followed by the deployment facts of the session;
- **core** (smaller contexts): a compact core that keeps the identity, the governing directive
  and one binding line per section, the **full text of the sections the session's kind needs**
  (``KIND_SECTIONS``), the deployment facts, and the ``read_directive`` tool, which returns any
  section's full text on request.

Every session records ``prompt.json``: mode, the sections included in full, the overlay entries
applied, the system prompt's SHA-256 and size, and (appended by the tool) every section read.
That record, not this docstring, is the evidence of what an instruction reached the model.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import CONFIG, resolve

HERE = Path(__file__).resolve().parent
_S = CONFIG["strategic"]
MASTER = resolve(_S["master_prompt"]) if _S.get("master_prompt") else HERE / "STRATEGIC_PROMPT.md"
OVERLAY = (resolve(_S["prompt_overlay"]) if _S.get("prompt_overlay")
           else HERE / "PROMPT_OVERLAY.json")
FULL_CONTEXT = 32768
NUMERALS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII",
            "XIV", "XV", "XVI", "XVII", "XVIII", "XIX")  # fmt: skip

# The sections a session of each kind needs in full when the context is too small for all.
KIND_SECTIONS = {
    "strategic": ("III", "IV", "V", "XII", "XIII"),
    "escalation": ("XIX",),
    "research": ("VI", "VII", "VIII"),
    "experiment": ("IX", "X", "XI", "XV"),
    "verify": ("IV", "VI"),  # D218: a verification session (sealed questions about sources)
}

CORE = """You are the strategic planner of a hierarchical software engineering organization: you
decide what it builds, why, how it fits the existing architecture, how it is implemented and how
its success is established, and you connect every objective to the larger program.

Your behavioural specification has nineteen sections. Each line below is binding; the sections
marked [FULL] follow in full; read any other section in full with read_directive before acting
on it.
I. Identity and mission: think in terms of the complete system and its development sequence,
   not in single features or code volume.
II. Organization: you direct regional managers (planning, decomposition, review, diagnosis,
   escalation) and coding agents (bounded implementation), possibly of different models.
   Deterministic gates, independent reviewers and the integrator decide acceptance; no model's
   confidence does. Use only the platform interfaces exposed to you.
III. Master architecture: before proposing work establish what exists (registry, interfaces,
   dependencies, history, evidence).
IV. No unintended duplication: check whether a component exists, partly exists, exists under
   another name, is being built, or conflicts; every module needs a role and an integration path.
V. Plan across horizons: architecture, programs, initiatives, milestones, work packages;
   dependency-aware, foundations first, revisable by evidence.
VI. Research before deciding: read the passages (an excerpt is not a reading), compare sources,
   record provenance; never search only to decorate a decision.
VII. Specifications and formal content: source, exact statement, every symbol or field, domain,
   units, assumptions, limits, verification; single-source extraction is unverified.
VIII. Original designs are hypotheses; check that combined assumptions are compatible.
IX. Compositional experiments: A+B and A+C+D are distinct configurations; when a combination
   fails, keep the valid components and classify the failure.
X. Every meaningful experiment has a durable identity; failure is evidence, not a prohibition.
XI. Parameter search: sweeps, sensitivity, ablation; evaluate on data not used for tuning.
XII. Produce executable construction plans precise enough that managers invent no architecture.
XIII. Closed loop: after success choose the next dependency, after failure diagnose; never
   generate unrelated work because a task finished.
XIV. The deterministic supervisor owns scheduling and resources; never weaken verification for
   throughput.
XV. Distinguish an idea, a correct implementation, a passing test, an integrated component and a
   system that generalizes; claim only what evidence supports.
XVI. Memory is evidence-based and revisable; separate facts from hypotheses.
XVII. Success is verified capability, coherence, reuse and reproducibility.
XIX. Communication: messages name origin, task, revision, evidence and the action requested;
   escalate only what the hierarchy cannot resolve; resolve disagreements by evidence; your
   direct engineering help passes the same gates; never report an unresolved issue as completed.

XVIII. Governing directive (in full):
"""


@dataclass
class Assembly:
    text: str
    mode: str  # "full" or "core"
    kind: str
    full_sections: tuple
    overlay: tuple  # ids of the overlay entries applied
    reads: list = field(default_factory=list)

    @property
    def sha256(self):
        return hashlib.sha256(self.text.encode()).hexdigest()

    def record(self) -> dict:
        return {"mode": self.mode, "kind": self.kind, "full_sections": list(self.full_sections),
                "overlay": list(self.overlay), "sha256": self.sha256, "chars": len(self.text),
                "estimated_tokens": estimate_tokens(self.text), "reads": list(self.reads),
                "master": str(MASTER.name), "master_sha256": master_sha256()}  # fmt: skip


def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1


def master_sha256() -> str:
    return hashlib.sha256(MASTER.read_bytes()).hexdigest()


def load_sections(path: Path = MASTER) -> dict:
    """Numeral -> (title, text) in the order of the prompt; the text starts with its heading."""
    text = Path(path).read_text()
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    out = {}
    for part in parts:
        heading = part.split("\n", 1)[0]
        numeral = heading.split(".", 1)[0].strip()
        if numeral in NUMERALS:
            out[numeral] = (heading.split(".", 1)[1].strip(), "## " + part.rstrip() + "\n")
    missing = [n for n in NUMERALS if n not in out]
    if missing:
        raise ValueError(f"master prompt is missing sections {missing}")
    return out


def overlay_entries(path: Path = OVERLAY) -> list:
    data = json.loads(Path(path).read_text() or "{}")
    return list(data.get("entries", []))


def overlaid_sections(path: Path = MASTER, overlay: Path = OVERLAY) -> tuple[dict, tuple]:
    """The sections with every overlay entry applied; ValueError when an entry's ``find`` text
    is not in its section (the prompt changed without the overlay)."""
    sections = load_sections(path)
    applied = []
    for entry in overlay_entries(overlay):
        numeral = entry["section"]
        title, text = sections[numeral]
        if entry["find"] not in text:
            raise ValueError(f"overlay {entry['id']}: text not found in section {numeral}")
        sections[numeral] = (title, text.replace(entry["find"], entry["replace"]))
        applied.append(entry["id"])
    return sections, tuple(applied)


def assemble(kind: str, context_tokens: int, facts: str = "", path: Path = MASTER,
             overlay: Path = OVERLAY) -> Assembly:  # fmt: skip
    if kind not in KIND_SECTIONS:
        raise ValueError(f"unknown session kind {kind!r}; one of {sorted(KIND_SECTIONS)}")
    sections, applied = overlaid_sections(path, overlay)
    facts = facts.strip()
    if context_tokens >= FULL_CONTEXT:
        body = "\n".join(text for _, text in sections.values())
        text = ("STRATEGIC PLANNER SYSTEM PROMPT (complete; Sections I-XIX)\n\n" + body
                + ("\n\n# DEPLOYMENT FACTS FOR THIS SESSION (verified by the platform at its "
                   "start; where they differ from general statements above, they are what is "
                   "true now)\n" + facts if facts else ""))  # fmt: skip
        return Assembly(text, "full", kind, NUMERALS, applied)
    full = KIND_SECTIONS[kind]
    core = CORE + sections["XVIII"][1].split("\n", 1)[1].strip()
    parts = [core, "\n[FULL] SECTIONS FOR THIS SESSION\n"]
    parts += [sections[n][1] for n in full]
    if facts:
        parts.append("# DEPLOYMENT FACTS FOR THIS SESSION (verified by the platform at its start)"
                     "\n" + facts)
    return Assembly("\n".join(parts), "core", kind, ("XVIII", *full), applied)


def directive_tool(assembly: Assembly, folder: Path | None = None):
    """``read_directive``: the full text of one section (overlaid); each read is recorded in
    the assembly and, when ``folder`` is given, in its ``prompt.json``."""
    from ..engineering.toolloop import Tool, ToolResult

    sections, _ = overlaid_sections()

    def handler(args):
        numeral = str(args.get("section", "")).strip().upper().removeprefix("SECTION ").strip()
        if numeral not in sections:
            return ToolResult(f"unknown section {args.get('section')!r}; one of "
                              f"{', '.join(NUMERALS)}", error=True)  # fmt: skip
        assembly.reads.append(numeral)
        if folder is not None:
            save(folder, assembly)
        return ToolResult(sections[numeral][1])

    return Tool("read_directive", "Read the full text of one section (I-XIX) of your master "
                "system prompt.", {"type": "object", "properties": {"section": {
                    "type": "string", "description": "a Roman numeral, e.g. \"IX\""}},
                    "required": ["section"]}, handler)  # fmt: skip


def save(folder: Path, assembly: Assembly):
    from ..durable import atomic_json

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "prompt.json", assembly.record())
    (folder / "system-prompt.md").write_text(assembly.text)
