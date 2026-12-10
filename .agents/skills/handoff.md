# Skill: write and archive a handoff

**Use it** only when the principal explicitly asks for a handoff, and then only
from the main agent. The binding rules are in
[agent-rules.md](../../agent-docs/agent-rules.md#handoffs).

## Ownership

Only the main agent writes files under `agent-docs/handoffs/`. Do not delegate
any handoff edit, including an archive or a mechanical status update. A subagent
may return facts or proposed wording; the main agent checks it and writes the
handoff.

## Replace `current.md`

1. Read `agent-docs/handoffs/current.md` if it exists.
2. If it exists, **before editing it**, save the old handoff under
   `agent-docs/handoffs/archive/YYYY-MM-DD-HHMMSSZ-<short-description>.md`:
   - `YYYY-MM-DD-HHMMSSZ` is the archiving time in UTC, to seconds. It makes
     filenames sort chronologically, including multiple handoffs on one day; do
     not use a commit hash for ordering.
   - `<short-description>` is lowercase words separated by hyphens, identifying
     the state or next task.
   - Never overwrite an existing archive; make the description more specific if
     the name is taken.
3. Keep any old text as a snapshot. Add a short archive note with its origin and
   archiving date, and adjust relative links for the extra directory depth; make
   no substantive edits to the historical content.
4. Write `agent-docs/handoffs/current.md` as the new current handoff. Name the
   current HEAD (or say there is none) and say what is uncommitted; do not imply
   that new work is in a commit when it is not.
5. Read the new file, and any archive you wrote, after writing and check their
   relative links explicitly.
