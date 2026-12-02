"""Repository engineering (ADR-044): changing an existing multi-module repository.

The original hierarchy adds small new modules to a growing library. This package lets the
same hierarchy (coordinator, scheduler, sandbox, integrator: all unchanged authorities) take a
change request against an existing codebase:

- ``codegraph``: symbol-level definitions, resolved references and tests of a tree;
- ``impact``: what a change touches, which tests reach it, and cross-module consistency
  diagnostics (call compatibility, dangling references);
- ``edits``: an edit protocol (search/replace, symbol replacement) with a syntax gate;
- ``workspace``: a session's working tree over a base commit;
- ``localize``: ranked candidate locations for an issue;
- ``toolloop`` and ``session``: a native, checkpointed tool-calling session for local models;
- ``objectives``: durable engineering objectives and their work-item graph;
- ``driver``: objectives to scheduled tasks to verified integrations.

Nothing here imports an agent framework.
"""
