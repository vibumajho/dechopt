# Skill: delegating to subagents

**Use it** when delegating coding tasks, codebase reading, inventories, audits,
or independent parallel units of work. Under [AGENTS.md](../../AGENTS.md), the
main agent acts as tech lead (planning, coordination, evaluation) and delegates
coding tasks to subagents unless the principal explicitly restricts editing to
the main agent.

Read `$REPO_ROOT/.agents/skills/local-*-subagents.md`, if present, for the
agents available on this machine.

## Low-level code restriction (principal's direction, 2026-11-27)

DeepSeek 4.1 Flash may review low-level code but must not **write** it.
Low-level code means assembly, MMIO/register/ABI/hardware-driver code,
C/C++/Zig/unsafe Rust, and memory/concurrency-ordering primitives. **Safe Rust
counts as high-level code and is permitted.**

A subagent's model and provider are read from OpenCode's configuration,
`~/.config/opencode/opencode.jsonc`, where each agent's `model` is
`provider/model`. Not guessed. Any commit incorporating subagent work includes a
`Co-authored-by:` trailer following [AGENTS.md](../../AGENTS.md#git).

## The brief

A subagent starts with none of this conversation. Give it everything: the
repository's path, the commit in use, the goal, who will read the report,
what to skip. And then:

- **Read-only, said plainly.** No edits, no builds, no scripts run, no network,
  no `git submodule`.
- **Excluded paths, by path.** Which directories and files are not to be opened,
  and why.
- **Evidence or nothing.** Every claim with `path:line`, and labelled—read in
  source, stated in a document, or inferred. "Not found" over a guess.
- **What to skip.** Generated files, build output and archived snapshots.

## While they run

In the background, several at once—**including more than one instance of the
same agent type**. Independent tasks get independent sessions; a model or agent
name is not a reason to serialize the work. Do not read what they are reading.
Do what does not depend on them: build, test, read the primary documents, verify
a tool.

## After

**A report is a lead, not a fact.** Before any of it goes into `agent-docs/` or
into code, open the lines it cites and see for yourself. A raw report does not
go into the repository. What survives of it goes into the pages, cited to the
source.
