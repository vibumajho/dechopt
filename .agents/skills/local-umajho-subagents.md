# Skill (local): delegating to subagents

This extends `$REPO_ROOT/.agents/skills/subagents.md`; read that skill as well.
Only **which agents exist** is local configuration.

## Which

The principal's word for this machine:

- `x-flash-free-200k` — DeepSeek 4.1 Flash, first choice for a bounded job
  that fits its 200K context: inventories, focused reviews, small
  implementations and tests. Bulk independent checks fan out here before any
  paid tier.
- `x-flash-fast` — DeepSeek 4.1 Flash, larger-context choice for extraction
  and implementation: dependencies, workflows, endpoints, lists, and work that
  will not fit 200K.
- `x-flash-capable` — GLM 5.3 Flash, for bounded implementation and test work.
  At most 2 in parallel.
- `x-smart` — GLM 5.3, architecture and judgement: how a system is put
  together, what an API offers. At most 2 in parallel.

Anywhere else, use whatever agents that machine's configuration offers.
