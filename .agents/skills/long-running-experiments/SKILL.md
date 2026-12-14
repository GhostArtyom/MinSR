---
name: long-running-experiments
description: Launch, monitor, recover and verify long MinSR training, measurement and benchmark queues on one or more GPUs, with optional Paseo monitoring. Use for unattended runs, stalls, deadline changes and result handoffs, not quick tests or static analysis.
---

# Long-running MinSR experiments

## Establish the run contract

- Read the checkout's `AGENTS.md`. Record the absolute deadline and time zone, assigned devices, seed matrix, stage lengths, measurement protocol and expected artifacts. Separate permission to run jobs, delegate monitoring, recover failed jobs and change Goal state. A paused Goal is not permission to resume it.
- Check actual device visibility and current jobs. Start one process per assigned GPU with explicit device selection; log the physical device name. Do not infer the card from the remapped CUDA ordinal. Keep each configuration in a fresh process.
- Use the repository's run layout. Keep a unique queue manifest under `runs/.tmp/` with the command, revision and local changes, PID or job ID, start time, console and stage paths, deadline, expected terminal marker and exit status. Distinguish a queue from a worker or one stage. Never edit a running shell script in place; version the next launcher instead.

## Start and verify

Use the host's supported background runner or scheduler. Enforce the deadline independently of the agent, reserve time for measurement and shutdown, and do not start a stage that cannot reasonably finish. When extending a deadline, check existing watchdogs, queued stop commands, monitor expiry and final reminders; do not assume a changed Goal changes any timer. Do not kill a process group to edit a deadline.

Share absolute Markdown links to the console and current stage file in chat as soon as available. Use a file index for a directory. Confirm the device and configuration from the log, at least two advancing finite steps after warmup, and live workers and queue. Treat severe persistent divergence as an exception even if values are finite. Keep successful stage messages distinct from final queue completion.

## Select monitoring by capability

**Paseo with delegation and heartbeat authorization.** Check available providers and models. Prefer one read-only `codex/gpt-6.2-sol` monitor at low reasoning effort for all devices. Reuse it. Have it create its own 30-minute heartbeat (60 minutes for slower jobs or as requested), bounded by expiry and run count. Check the returned schedule, time zone and next fire. Do not run a second main-agent polling loop. If a final report was requested, arrange a single supported follow-up before the deadline. Replace obsolete reminders on extensions.

Include these details in the heartbeat itself, not just the first conversation turn:

```text
Read only the named queue manifests, console logs, current stage logs and job status. Follow stage transitions and check the entire queue, including validation, benchmarks and repeats. Ignore superseded runs. Verify a suspected stall with a second observation and a live process or scheduler check. Notify the main agent only for a new exception or requested completion, once per event, with queue ID, timestamp, last step, evidence and file paths. Do not change jobs, Goals, settings or drivers. Stop at the stated deadline.
```

**Paseo without a monitor, or a host without Paseo.** Use only capabilities actually available. Without heartbeats, skip scheduling and do not simulate heartbeats with repeated main-agent wakeups. Without Paseo, skip Paseo tools, Goal transitions and agent messaging; do not install services. Keep the local job independent of the chat when supported. Provide the job ID, deadline, logs and a manual check, and say that inspection is on request. If background execution cannot survive disconnect, disclose this before starting unattended work.

```bash
# Linux or WSL: substitute the recorded job identity and actual paths.
ps -p "$pid" -o pid,ppid,stat,etime,time,comm
tail -n 5 "$queue_log" "$console_log" "$stage_log"
```

On Windows use `Get-Process -Id $jobPid` and `Get-Content -LiteralPath $stageLog -Tail 5`. For a cluster, use the scheduler's job status and log paths instead of local PIDs.

## Goal and recovery

- With Paseo, use the injected Goal Manager as directed by the host. Read first. Only pause after healthy startup if the user requested it. Goal pause does not suspend the jobs or stop independent reminders. Keep a deliberate pause unless the user requested continuation or explicitly authorized recovery on a verified exception. If authorized, resume before recovery, confirm new progress, update the monitor's targets, then pause again as requested. Never let the monitor change the main Goal.
- Compare timestamps and step counts against recent step times, thermalization, compilation, plotting and checkpoint writes. A live PID, low GPU utilization, an observation timeout or a status file alone is insufficient. Inspect the queue exit status, child processes and last traceback. A failed validation can leave an idle GPU after a successful stage.
- For simultaneous WSL stalls, preserve timestamps, device mapping, process status, relevant Windows System events and any existing WPR capture. Correlate `nvlddmkm` event 153 with the last steps; it does not establish a root cause. A PowerShell window is not proof of recording. Check the named WPR instance with appropriate permissions, recording interval, lost events and actual ETL output. Never elevate, change security settings, restart drivers or enable tracing without authorization.
- Before retrying, check for active writers, validate checkpoint metadata and finite parameters, and confirm device health in a fresh process. Stop only verified owned jobs with permission. Preserve failed artifacts. Use a documented resume path only if its preconditions hold; distinguish a rethermalized continuation from an exact replay. Otherwise start a fresh run if budget permits. Limit automatic recovery to one attempt per failure unless explicitly directed; escalate repeated failures instead of looping.

## Finish

Verify all requested stages and final markers, including downstream jobs. Match checkpoint identities, seeds, sample counts, steps, symmetry and proposal counts. Recompute the mean and centered variance from measurement rows; separate block error estimates from variance and flag drift. Report same-device timings separately from cross-device runs, and distinguish fixed-weight repeats from retraining. Include failures, limitations and absolute file links. Retire owned monitoring and redundant reminders when the work is done. Never mark a partial queue complete.
