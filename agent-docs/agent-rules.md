# Agent rules — an extension of AGENTS.md

This file extends [AGENTS.md](../AGENTS.md); read both together. Add and change
project rules here, never in `AGENTS.md`.

## Documentation has one canonical home per fact

- Write each fact, status, hash and verification result in exactly one canonical
  place. Elsewhere, link to it; do not duplicate it in prose, tables, comments
  or skills. If no existing page owns it, create a focused page rather than
  copying the fact.
- Skills contain reusable procedures and knowledge only—no current state,
  inventories, counts, outcomes or verification tallies.
- Historical handoffs and their archives are snapshots, not places to update
  current state. Never edit an archive to keep it current.

## Shell

### `rm` with expanded paths

Write the path out in full, expanded by you rather than the shell:
`/private/.../x`, not `$TMP/x` or `~/x`. Apply the same caution to other
destructive commands (`git clean`, `git reset --hard`, `git checkout -- .`).

## Delegation

### The subagent skills are required reading

Before **any** subagent delegation, read
[subagents.md](../.agents/skills/subagents.md) and every applicable local
subagent skill, discovered as `$REPO_ROOT/.agents/skills/local-*-subagents.md`.
This applies to coding, reviews, inventories, tests, follow-ups and resumed
sessions, and before choosing models or changing fan-out. Their routing,
concurrency limits, license boundaries and low-level-code restrictions are
binding; a model being available in the harness does not make it eligible. Local
skills are machine-specific: do not hard-code one machine's local skill name
into portable rules or procedures.

## Tests

Procedure: [testing.md](../.agents/skills/testing.md).

### Test time is a requirement

- The ceiling is **20 seconds of execution per test scenario**, excluding a
  shared build completed once before fan-out. Set and enforce the timeout; a
  guess is not a timeout. The ceiling is not a target: investigate a duration
  that is disproportionate, regresses, or does not make sense, and record the
  evidence.
- On an overrun, stop and optimize. If the hot spot is outside your scope,
  report the measured overrun and hot spot to the main agent; do not edit
  outside scope or silently accept the delay.
- A test that stays long after optimization must be marked **`LONG TEST`** in
  the recipe and procedure, with its measured time, execution budget, and why it
  cannot be shortened. Split independent strict or exhaustive cases out of the
  default suite.

### Independent tests run in parallel

- Never run independent tests serially (`just test-foo`, then `just test-bar`).
  Use parallel tool calls, background jobs, or a runner that reports every
  result and fails if any branch fails.
- Build shared artifacts once; fan out only tests that do not mutate them or
  share mutable state. Isolate each branch's working files and enforce its
  timeout.
- Use `max(1, CPU count - 2)` workers, with no arbitrary cap. Lower it only for
  a measured constraint, never a hard-coded machine size. Tests that share
  mutable state are not independent; document why they are serialized.
- Report wall-clock time as well as per-scenario time.

### Larger check groups use free subagents

When several independent checks, inventories or validation runs are needed, give
the group a brief list and delegate it to the free subagent tier named in the
local subagent skill. A single focused command may stay local. Each group keeps
a bounded brief, per-scenario timeouts and the license boundary. Review the
report and the primary evidence; a subagent's say-so is not proof.

### Always-run checks are recipe prerequisites

A check that must pass before the same kind of operation every time belongs in
the project runner's recipe as a prerequisite, or inside the tool that performs
the operation—not in a manual checklist or a repeated command. Do not repeat a
preflight the recipe already owns. Separate state-changing preparation from
read-only preflight, so repeated operations re-run the checks but never the
mutation. Keep the operation in one body; variants supply only its parameters.

## Structural data

### Structural data is written by a validating tool

Never create or manually edit structural data with a text editor or ad-hoc
replacement. This includes JSON, JSONC, TOML, YAML, lockfiles, manifests,
registries, evidence records, and other data derived from files, hashes, sizes,
counts or several sources. Use the tool that owns the structure. Tool output is
allowed; manual post-processing is not.

### Validation lives in the writing tool

The writing tool loads and validates the whole object before writing, writes
canonical deterministic bytes (atomically where practical), re-reads and
validates the result, and proves its refusals in its own selftest. A read-only
checker may exist, but it must not become a second hand-maintained rule set.
Always-run selftests belong in the check recipe or the relevant prerequisites.

Hand-authored static manifests and archived evidence are snapshots: do not
mass-migrate them or claim they were tool-generated. These rules apply when a
structural file is created or changed; read-only validation of historical files
is allowed without rewriting them.

## Commits

Never create a git commit automatically, and never ask the principal to commit
or for permission. The principal alone decides. Otherwise leave changes
uncommitted—including at milestones, after tests, before a handoff, and at
session end. This applies to the main agent and subagents in every branch and
worktree.

## Handoffs

Procedure: [handoff.md](../.agents/skills/handoff.md).

### Write a handoff only when asked

Write, update or archive a handoff only when the principal explicitly asks for
it in the conversation. Never write one automatically at session end, at a
milestone, or on committing work.

### Only the main agent writes handoffs

Only the main agent creates, changes or archives files under
`agent-docs/handoffs/`. Subagents may report facts or propose handoff text, but
must never edit a handoff themselves.

### Archive the old handoff

Archive the previous handoff before replacing `agent-docs/handoffs/current.md`.
Never overwrite an existing archive.

## Skills

### Skills live in `.agents/skills`

A procedure is a skill, written under `.agents/skills/`. Pages under
`agent-docs/` hold the facts; a skill cites its page.

### A skill that relies on a local setup is named `local-…-…`

Prefix a skill `local-` when it relies on what is installed or configured on the
principal's machine, not on the repository alone, so nobody takes it for a
procedure that holds anywhere.

## Reading of the rules

The rules above are binding. The notes below record how agents currently apply
them; they are **[open]** until the principal confirms them.

### Tool admission

When a tool or dependency is not exempt under
[AGENTS.md](../AGENTS.md#security-audit), read its source before building or
running it—including build scripts, proc-macros, install scripts and runtime
host-access code—and verify its integrity and known advisories.

### Attribution

Referenced code carries a comment where it is used—what was taken, project,
version or commit, author, and license—and an entry in `THIRD_PARTY.md`. Facts
taken from documentation are cited by link or path in `agent-docs/`.

### Personal information

Beyond what [AGENTS.md](../AGENTS.md#privacy) permits, record no machine
specifications, paths outside the repository, or host names. Keep what a setup
needs and the tool versions a build was verified with.

### Binary files in the repository

Binary files that must be tracked in git use git LFS, with their patterns in
`.gitattributes`. Agents never run `git lfs install` or alter git configuration.
