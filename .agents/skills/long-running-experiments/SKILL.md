---
name: long-running-experiments
description: Use before MinSR CPU or GPU experiments expected to take at least 30 minutes in total, run unattended, or need queued transitions, checkpoint handoffs or deadlines. Covers training, measurement, SDP, ED and benchmarks. Also use for requested short-job monitoring, stalls, recovery, deadline changes and result handoffs. Skip quick foreground tests, estimates and static analysis.
---

# MinSR experiment lifecycle

## Run contract

Read `AGENTS.md`. Confirm scope, resource availability, absolute deadline and time zone, stages, acceptance criteria and authorized actions. Treat execution, delegation, heartbeat creation, recovery and Goal changes as separate permissions. Record the user's reporting unit per task in a plan-specific manifest under `runs/.tmp/`:

- `stage`: report each verified result, even after automatic handoff. Default for independent SDP variants and individually requested experiments.
- `lane`: report when a device's batch ends with no worker or successor. Default for continuous GPU sweeps.
- `queue`: report once all lanes finish. Use for aggregate-only requests.

Preserve task-specific instructions. Record actual dependencies separately from priority order. On a confirmed exception, report the evidence and decision needed immediately. Hold the affected stage and its dependents for review, but proceed with the next authorized independent stage without waiting for a reply. Before handoff, check shared risks, resources, deadlines and explicit stops. Arrange independent handoffs before unattended runs; read-only monitors only report. A planned dependency wait is not completion.

## Launch and verification

Record command, revision, local changes, device assignments, stage inputs, expected artifacts and exit markers. Use fresh processes per configuration; check physical GPU identities or CPU affinity and memory limits. Use a supported independent runner with a deadline, allowing time for final measurements and shutdown. Version launchers instead of editing live scripts. Let the queue validate each exit and artifact before advancing; isolate failed lanes.

Record start time, queue and worker IDs, console and stage paths. Share logs per `AGENTS.md`. Verify the live queue, configuration and two advancing finite steps after warmup. For silent SDP assembly, verify worker identity, CPU time and memory samples; check solver iterations once available. On extensions reconcile watchdogs, stops, heartbeat expiry and final reminders.

## Monitoring and handoff

When authorized, use [the heartbeat instructions](references/heartbeat.md) for one read-only monitor per independent plan. Choose 10 or 15 minutes for short monitored stages, 30 for normal runs, 60 for slow runs. Do not run a parallel main-agent polling loop. Without monitoring support, provide job ID, deadline, logs and a manual check. Disclose if a job cannot survive disconnect.

Verify notifications against current artifacts and worker identity. Relay new results and successor log links to the user at the agreed granularity. Use the host's Goal Manager; pause after verified startup only when requested. Leave a paused Goal paused unless the user authorizes resumption. Manual stops override earlier automation.

## Recovery

Check exit status, traceback, child processes and recent step times. Account for compilation, thermalization, model assembly and checkpoint writes. A timeout or quiet log alone is not failure. For WSL GPU incidents consult [GPU recovery](references/wsl-gpu-recovery.md).

Preserve failures. Before an authorized retry, rule out active writers, check device health and validate checkpoint identity and finite parameters. Use documented resume paths only. Distinguish rethermalization from exact replay. Retry at most once per failure unless explicitly directed otherwise.

## Completion

Verify every requested stage and downstream artifact. For measurements check seeds, sample counts, symmetry and proposals; recompute mean and centered variance, separating statistical error and drift. Distinguish retraining from repeated measurements and separate device timings. For SDP report termination code, solution status, residuals, gap, reference error and peak memory. Report partial results as partial. Retire only this plan's monitor and reminders.
