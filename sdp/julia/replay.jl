using Mosek, TOML
include("solver_log.jl")

"""Re-optimize a saved GSB or Fourier task without rebuilding the Pauli basis."""
function replay(path, threads, refinement, dual_unscaled)
    isfile(path) || error("Missing model: $path")
    basename(path) in ("gsb.task.gz", "fourier.task.gz") || error("Expected gsb.task.gz or fourier.task.gz")
    threads >= 0 || error("Expected nonnegative thread count")
    isnothing(refinement) || refinement >= 0 || error("Expected nonnegative refinement limit")
    supports_refinement = isdefined(Mosek, :MSK_IPAR_INTPNT_MAX_NUM_REFINEMENT_STEPS)
    !supports_refinement && !isnothing(refinement) && error("Refinement limit requires --mosek10")
    out = mktempdir(dirname(path); prefix="replay-", cleanup=false)
    log = joinpath(out, "solver.log")
    memory = joinpath(out, "memory.csv")
    println("Solver log: $log\nMemory samples: $memory")
    flush(stdout)
    sampler = joinpath(@__DIR__, "..", "memory.py")
    watcher = run(`python3 $sampler $(getpid()) $memory`; wait=false)
    try
        result = open(log, "w") do io
            maketask() do task
                putstreamfunc(task, MSK_STREAM_LOG, SolverLog.stream(io))
                readdata(task, path)
                fourier = basename(path) == "fourier.task.gz"
                expected = fourier ? MSK_OBJECTIVE_SENSE_MINIMIZE : MSK_OBJECTIVE_SENSE_MAXIMIZE
                getobjsense(task) == expected || error("Task name and objective sense disagree")
                if dual_unscaled
                    putintparam(task, MSK_IPAR_INTPNT_SOLVE_FORM, MSK_SOLVE_DUAL.value)
                    putintparam(task, MSK_IPAR_INTPNT_SCALING, MSK_SCALING_NONE.value)
                end
                tolerances = [getdouparam(task, p) for p in (MSK_DPAR_INTPNT_CO_TOL_PFEAS,
                    MSK_DPAR_INTPNT_CO_TOL_DFEAS, MSK_DPAR_INTPNT_CO_TOL_REL_GAP)]
                SolverLog.line("Requested dual/unscaled=$dual_unscaled, PFEAS/DFEAS/REL_GAP=$tolerances", io)
                flush(io)
                threads > 0 && putintparam(task, MSK_IPAR_NUM_THREADS, threads)
                if supports_refinement
                    limit = Mosek.MSK_IPAR_INTPNT_MAX_NUM_REFINEMENT_STEPS
                    isnothing(refinement) || putintparam(task, limit, refinement)
                end
                started = time_ns()
                code = optimize(task)
                data = Dict{String,Any}("source"=>basename(path), "return_code"=>Mosek.tostr(code),
                    "normal_termination"=>code == MSK_RES_OK, "optimal"=>false,
                    "dual_unscaled_requested"=>dual_unscaled, "tolerances"=>tolerances,
                    "solver_seconds"=>(time_ns()-started)/1e9,
                    "threads_parameter"=>getintparam(task, MSK_IPAR_NUM_THREADS),
                    "constraints"=>getnumcon(task), "blocks"=>getnumbarvar(task),
                    "peak_rss_bytes"=>Int(Sys.maxrss()), "mosek"=>join(Mosek.getversion(), "."))
                supports_refinement && (data["max_refinement_steps"] = getintparam(task, limit))
                if solutiondef(task, MSK_SOL_ITR)
                    status = getsolsta(task, MSK_SOL_ITR)
                    info = getsolutioninfo(task, MSK_SOL_ITR)
                    SolverLog.objectives(info, io; fourier)
                    data["status"] = Mosek.tostr(status)
                    data["primal"] = info[1]
                    data["dual"] = info[7]
                    data["numerical_spin_per_site"] = fourier ? -info[1] : info[1]
                    data["gap"] = abs(info[1]-info[7])
                    data["primal_violation"] = maximum(info[2:6])
                    data["dual_violation"] = maximum(info[8:end])
                    data["optimal"] = status == MSK_SOL_STA_OPTIMAL && all(isfinite, info)
                end
                TOML.print(io, data)
                data
            end
        end
        open(io -> TOML.print(io, result), joinpath(out, "status.toml"), "w")
        TOML.print(result)
        get(result, "optimal", false) || error("Replay did not attain OPTIMAL")
    finally
        process_running(watcher) && kill(watcher)
        wait(watcher)
    end
end

dual_unscaled = !isempty(ARGS) && last(ARGS) == "--dual-unscaled"
dual_unscaled && pop!(ARGS)
length(ARGS) in 1:3 || error("Usage: replay.jl path/to/model.task.gz [threads [max_refinement_steps]] [--dual-unscaled]")
replay(abspath(first(ARGS)), length(ARGS) >= 2 ? parse(Int, ARGS[2]) : parse(Int, get(ENV, "MINSR_SDP_THREADS", "0")),
       length(ARGS) == 3 ? parse(Int, ARGS[3]) : nothing, dual_unscaled)
