# MinSR

MinSR is the reproduction repository for *Empowering deep neural quantum states through efficient optimization*. The importable packages are `quantax` for JAX and `quantax_torch` for PyTorch. `MinSR` is the optimizer. Use the APIs in this checkout.

## Global Preferences

### Editing

- Search with `rg`/`rg --files`; make manual edits with `apply_patch`, not Python replacement scripts.
- Keep changes scoped, preserve unrelated user edits, run appropriate checks, and review the final diff.
- In chat, link to an existing file using its absolute local path in a Markdown link so Paseo and Codex can preview it. Resolve the current checkout path, not a hardcoded machine path. For a directory, link to a useful file or create a small Markdown index in the run directory. Keep links inside repository documentation relative.
- Use f-strings for Python log messages that interpolate values. Use plain strings for literal messages.

### Writing and Mathematics

- Preserve substantive research analyses in the relevant project document, not only in chat. Integrate the evidence, mathematical reasoning, conclusions and open questions into the existing narrative. Distinguish measured results from proposed explanations.

- In research prose and result tables, refer to the Chen and Heyl paper as MinSR. For two-author citations in prose, use `Baumgratz & Plenio`. For abbreviated citations with three or more authors, use `Wang et al.` rather than `Wang 等`. Preserve author names in formal references, source titles, paths and exact quotations.

- Omit time zone names, abbreviations and UTC offsets in user-facing time reports, including progress updates, heartbeats and estimated completion times, unless the user explicitly requests them. Keep time zones in scheduling settings and raw logs.
- Use ResNet for the default network in documentation and user-facing explanations. Use concise versioned labels such as `both v2` and `a1 v1` for experimental variants. Preserve the exact spelling of code identifiers, CLI options, paths, and quoted source material.
- Keep prose paragraphs on one physical line. Leave one space after a bold label ending in punctuation.
- Prefer table headers without units. State the units in the surrounding text, and prefer halfwidth punctuation and symbols in table headers and cells.
- In documentation, round durations under one hour to whole minutes. For durations of at least one hour, round hours to one decimal place. Above 24 hours, also show days rounded to one decimal place in ASCII parentheses. Omit the trailing `.0` from rounded hours and days. Use seconds for per-step or per-round rates.
- Use ASCII `/` (U+002F) for all forward slashes you write, including in Chinese prose, headings, tables, chat replies, paths, links, URLs, commands, and code. Do not use the fullwidth slash (U+FF0F). Preserve exact quotations and verbatim source text.
- Add one space between Chinese characters and adjacent English letters or numbers, never between Chinese characters, beside Chinese punctuation, or at line boundaries. Check both boundaries of edited Markdown links using the adjacent visible characters, ignoring link markup.
- Use `$...$` and `$$...$$` for math, not `\(...\)` or `\[...\]`. Leave standalone numbers in prose, tables, and time ranges as plain text; use math delimiters for variables and operations.
- Use `\ket{...}` and `\bra{...}` for bra-ket notation; include `\usepackage{braket}` in LaTeX preambles.
- In Markdown math, use `\mathrm{...}` for upright Roman text. It controls font style, not operator semantics; do not mechanically replace LaTeX `\operatorname{...}` with it.

## Repository guide

- The JAX implementation is in [`quantax/`](quantax/) and the PyTorch port is in [`quantax_torch/`](quantax_torch/). Start with the [JAX MinSR code](quantax/optimizer/minsr.py), the [JAX TDVP code](quantax/optimizer/tdvp.py), or the [PyTorch MinSR code](quantax_torch/optimizer/minsr.py).
- Both pipelines run ordinary training, symmetry training, and fixed-weight measurement. Edit the configuration block in [`examples_torch/run_pipeline.py`](examples_torch/run_pipeline.py) and run `.venv/bin/python -m examples_torch.run_pipeline` for PyTorch. For JAX, edit [`examples/run_pipeline.py`](examples/run_pipeline.py) and run `environments/py311-jax062/.venv/bin/python -m examples.run_pipeline`. When running symmetry training separately, pass `--param-file` and match the network configuration to the checkpoint.
- [`params/`](params/), [`data/`](data/), and [`images/`](images/) contain bundled checkpoints, data, and figures. Keep generated logs, plots, and checkpoints under the ignored `runs/` directory rather than overwriting these assets.
- See the [PyTorch migration guide](docs/pytorch-migration-plan.md) and [JAX project overview](docs/project-overview.md) for the workflows. Start with the [tutorial guide](docs/tutorial-guide.md) for smaller systems. Update the relevant guide when commands, inputs, or outputs change. Link file names in documentation to the actual file, an archived example, or the code that generates it.

## Run directories and Git

- Reuse the existing subagent and preserve its ongoing jobs.
- Write each commit message as a single concise sentence on one line. Omit the body.
- Keep ordinary training, symmetry training, and the final fixed-weight measurement of each formal reproduction together under `runs/<system>/`, with a separate `<timestamp>/` directory for each stage. Use this layout for both JAX and PyTorch results already archived or intended for archival. Put any pipeline console log and PID file in the first stage's run directory.
- Use `runs/measurements/<system>/<timestamp>/` for standalone measurements, such as evaluations of published checkpoints. Set the output root explicitly for benchmarks and diagnostics, using `runs/benchmarks/` and `runs/diagnostics/`, respectively. Store reusable initial checkpoints in `runs/initial-weights/<system>/`. Use a dot-prefixed directory for temporary work, with smoke tests and scratch results under `runs/.tmp/`.
- Name new experiment directories directly under `runs/benchmarks/` by experiment or system, without a date in the name. Add a short unique suffix only when the experiment name would collide.
- When a run or pipeline stage starts, the main agent or reporting subagent must share an absolute Markdown link to that stage's log as soon as it exists: `training.log` for ordinary training, `training_symm.log` for symmetry training, `measurement.log` for measurement, and `solver.log` for SDP solves. If a stage uses a different filename, link its actual log. Share the pipeline console log separately; it does not replace stage logs.
- Load [long-running-experiments](.agents/skills/long-running-experiments/SKILL.md) before launching CPU or GPU experiments expected to take 30 minutes or more in total, run unattended, or require queued handoffs, checkpoints or deadlines. Also load it for monitoring (including short jobs), recovery, deadline changes and result handoffs. Skip ordinary quick checks, static analysis and estimates. If a quick run grows into a long one, adopt it without restarting it.
- Use Goal tracking for sustained, multi-stage work that needs progress across turns. Do not create or resume a Goal for a simple question, a small edit, or a single-stage result update. Keep a paused Goal paused unless the user resumes that goal or a required stage result arrives.
- For a long-running job, complete the handoff before returning to the user. Use one durable queue, one read-only monitor, a manifest with job and log paths, and one live-process check. Then stop main-agent polling, pause the Goal while waiting, and resume it only for an exception or a verified stage or queue completion.
- Reuse one monitoring subagent and one heartbeat per plan across all agent interfaces. Only that subagent may create, renew or delete its heartbeat. It must receive ticks directly. If direct delivery is unavailable, report the limitation and skip heartbeat setup.
- Do not restart after a stale snapshot or one timeout. Recheck the same process or unit and preserve its logs. Report completion only after the declared artifact and validation record exist.
- Follow the user's per-task reporting policy. Keep independent plans and their monitors separate. A running job does not authorize delegation or retries.
- The subagent's own SDP heartbeat output lists each running solve with its documented experiment name, latest iteration, and active solver log link. Routine heartbeat output stays within the subagent and is not sent to the main agent. The subagent sends the main agent only confirmed exceptions that need action.
- When a task needs user review, report it promptly and hold only that task and its dependents. Continue already authorized, independent work in priority order without waiting for a reply. Respect explicit stops, resource limits and shared failure risks.
- Keep `runs/` ignored by default. When asked to commit results from completed runs, force-add the final checkpoint from each selected training stage in its native format (`.eqx` for JAX, `.pt` for PyTorch), the stage log, and the PDF plots. For completed measurements, include `measurement.log`, `measurement.csv`, `summary.json`, and any PDFs. The input checkpoint belongs in its training archive.
- Leave launcher logs, PID files, intermediate checkpoints, other CSV/JSON outputs, and smoke or benchmark runs untracked. Add files by explicit path, not the entire run directory.

## Environments and checks

- Run commands from the repository root. Follow the [README installation instructions](README.md#installation) to set up PyTorch in the root `.venv/`. The [Python 3.9 / JAX 0.4.25](environments/py39-jax0425/) and [Python 3.11 / JAX 0.6.2](environments/py311-jax062/) projects each have a local `.venv/` and an independent lockfile. Update only the lockfile affected by a dependency change.
- For JAX numerical changes, run `JAX_PLATFORMS=cpu environments/py311-jax062/.venv/bin/python -m scripts.check_jax`. Use `JAX_PLATFORMS=cuda` for CUDA checks. The script checks JAX kernels and performs two small MinSR updates. [`scripts/check_jax.py`](scripts/check_jax.py)
- For PyTorch numerical changes, use the fixed-input JAX comparison or CUDA checks as appropriate. Use a small targeted run for example changes. [CPU comparison commands](docs/pytorch-migration-plan.md#数值验收) · [CUDA check command](docs/implementation-improvements.md#验证命令) · [`scripts/check_torch.py`](scripts/check_torch.py)

## Numerical conventions

- For reproduction and implementation optimizations, preserve the reference MinSR centering, pseudoinverse, fixed step size, and sampling rules. Compare changes on fixed weights and spin configurations when checking numerical agreement.
- In both MinSR implementations, promote derivative blocks before Gram multiplication. Construct the Gram, solve, and multiply by the adjoint Jacobian in float64 for real matrices or complex128 for complex matrices. Keep this precision independent of network, state, and sample dtypes.
- `Heisenberg` uses Pauli matrices. At identical couplings, its energy scale is four times that of the corresponding spin-operator convention. Check this normalization and distinguish total energy from energy per site before comparing results. `msr=True` flips the transverse exchange on first-neighbor bonds only.
- `optimizer.VarE` is a centered local-energy variance estimate. The second value from `H.expectation(..., return_var=True)` is the uncentered second moment, not the variance. Neither is the standard error of the energy estimate.
- The active lattice and numerical defaults are process-wide. Use a fresh process or restart the notebook kernel when switching systems or numerical configurations. `max_parallel` limits forward batch size, not all memory used for derivatives and MinSR solves.

## Paper references

Paper materials are in [`docs/Chen-2024-MinSR/`](docs/Chen-2024-MinSR/), [`docs/Wang-2024-SDP/`](docs/Wang-2024-SDP/), and [`docs/Rende-2024-SR-Identity/`](docs/Rende-2024-SR-Identity/). Use the published PDFs to verify equations, figures, and reproduction details. The Markdown is useful for searching, and each Chinese analysis is a reading guide.

- [Published paper (PDF)](docs/Rende-2024-SR-Identity/paper.pdf)
- [Searchable full text (Markdown)](docs/Rende-2024-SR-Identity/paper.md)
- [Chinese paper analysis](docs/Rende-2024-SR-Identity/analysis.md)

- [Published paper (PDF)](docs/Chen-2024-MinSR/paper.pdf)
- [Searchable full text (Markdown)](docs/Chen-2024-MinSR/paper.md)
- [Chinese paper analysis](docs/Chen-2024-MinSR/analysis.md)

When citing a paper figure in repository documentation, use the existing assets in [`docs/Chen-2024-MinSR/images/`](docs/Chen-2024-MinSR/images/) when available. Embed or link the relevant image with a relative path and identify the original figure or panel in the caption.

The [README](README.md) also links to the publisher's version.
