# Skill: run and optimize tests

**Read this before running, writing, or delegating tests.** The binding rules
are in [agent-rules.md](../../agent-docs/agent-rules.md#tests); this is the
procedure.

For a group of independent expected-pass checks, present a brief checklist and
follow
[the free-subagent rule](../../agent-docs/agent-rules.md#larger-check-groups-use-free-subagents).
Always-run checks belong in recipe prerequisites; do not repeat them manually
around the same operation.

## Time is evidence

The default is **20 seconds of execution per scenario**, after a shared build.
That is a ceiling, not a target. A four-second test whose work should take 50 ms
still needs an explanation. Investigate disproportionate times, unexpected
regressions, and results that do not make sense even when they fit the budget.

Set an actual timeout for every scenario. On an overrun, optimize the scenario
or its fan-out. If the hot spot is outside your assigned files, stop and report
the measured time and evidence to the main agent; do not edit outside scope or
silently accept the delay. Report per-scenario time and total wall time.

Use **`LONG TEST`** only for irreducible work. Mark it in the recipe and
procedure with a measured time, an explicit larger budget, and the reason.
Strict and exhaustive cases belong outside the default suite unless they are
short enough for routine use.

## Build once, then fan out

Build shared artifacts once. Branches must not invoke package managers, build
tools, or compilers: those serialize on locks and race on shared output. Invoke
the built artifact directly in each branch.

Independent scenarios run in parallel. Do not run `test-foo` and then `test-bar`
when they are independent. A data dependency or shared mutable state can justify
an ordering; write that reason down.

The default worker count is **`max(1, CPU count - 2)`**, with no upper cap. A
runner override applies only for a measured resource constraint. Branch timeouts
still apply, so raising parallelism also means watching for CPU-contention
regressions.

## Runner

If the project has a test runner, it must run every branch even after a sibling
fails, and fail the run if any branch fails. It refuses to start when a required
build input is missing. It isolates each branch's working files and logs,
enforces its timeout, kills the timed-out process group, and retains the log. A
branch passes only on exit zero plus a complete expected summary; a missing
summary is a failure. Report per-branch results and total wall time.

## Writing parallel-ready scenarios

Keep an ordinary run for compatibility, but let the runner select one
independent scenario. Do not pass information between independent scenarios
through a previous test. Derive it from authoritative input or run a tiny
independent discovery step. Every branch must validate the facts it relies on.

Replace fixed dwells with bounded polling only when the wait is not itself
evidence. Keep timeouts and other timing assertions intact. Never trade away a
check for speed; pin the branch's exact check count.

## Long and serial exceptions

A timeout above 20 seconds requires a recorded `long` reason, and that reason is
reported with the branch. Keep the measured reason current. A long mark on a
shared recipe is informational, not permission to make the default run slow.

Some phases are deliberately serial because one creates the state the next
depends on. Explain that dependency rather than splitting it into vacuous
independent processes. Golden-file updates are serial.
