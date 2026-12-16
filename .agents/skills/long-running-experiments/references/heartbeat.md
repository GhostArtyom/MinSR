# Read-only heartbeat

With explicit authorization for delegation and heartbeats, check provider availability and prefer `codex/gpt-6.2-sol` at low reasoning effort. Reuse one monitor across this parent’s queues and devices for the same plan. Check its active context before reuse per `AGENTS.md`. Give it a unique manifest path, parent ID, task-specific reporting units, deadline and time zone. Do not point unrelated plans to the same manifest.

Use the requested cadence first. Otherwise choose by how soon a completed stage needs attention, not total queue duration:

| Minutes | Cron | Typical use |
|---:|---|---|
| 10 | `*/10 * * * *` | Short trials with timely decisions |
| 15 | `*/15 * * * *` | Short stages or closely spaced handoffs |
| 30 | `*/30 * * * *` | Routine unattended runs |
| 60 | `0 * * * *` | Slow stages with infrequent decisions |

For a one-off job likely to finish before the first tick, prefer a completion callback or foreground verification. Cadence is independent of memory sampling and notification granularity. Do not change existing heartbeats merely because a new option is available.

Have the monitor create its own bounded heartbeat. Verify the returned next fire, time zone, run count and expiry. Arrange a single final check if requested. Update the manifest for successors; renew only if still authorized. Keep only one active heartbeat for this plan. Disable routine turn callbacks, not explicit result messages.

## Standing prompt

Substitute the actual parent, manifest and deadline. Include the reporting units for each task.

> Check active context, not cumulative usage, before reading logs. At 240k tokens or before a read could reach 272k, compact in place and verify in the same session. If unavailable, stop expanding context and request manual compaction. Never replace the session or restart jobs for context management.
>
> Read `<manifest>` each tick. Inspect only named queues, workers, successors and recent relevant log lines. Keep routine progress local. Check all newly completed stages since the last report. Apply each task's reporting unit: `stage` even if a successor started, `lane` only when no worker or successor remains, `queue` when all lanes finish. Verify exits, terminal markers and artifacts. Verify suspected stalls twice with live process or scheduler evidence.
>
> Send each due result or confirmed exception once to `<parent>` via `send_agent_prompt` with `notifyOnFinish=false`. Include status, key metrics, evidence path, successor and any recommendation. Deduplicate by queue, run and stage; combine simultaneous events without dropping results. Do not repeat a final stage as a queue completion. Do not change files, jobs, Goals, settings, drivers or other monitors. Stop at completion or `<deadline>` and remove only your own heartbeat.
