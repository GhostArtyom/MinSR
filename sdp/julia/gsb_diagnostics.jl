"""Run the pinned GSB model with a checkpoint at the JuMP/MOSEK boundary."""
module GSBDiagnostics
include("solver_log.jl")

using Dates, LinearAlgebra, TOML
import QMBCertify

# Bind only the solve call locally. Load the original sources verbatim, without
# editing the package or overriding any JuMP method in other modules.
function optimize! end
using JuMP, MosekTools
const src = dirname(pathof(QMBCertify))
include(joinpath(src, "basicfunction.jl"))
include(joinpath(src, "positivity.jl"))
include(joinpath(src, "sos.jl"))

function optimize!(model)
    println("Attaching solver at $(now())")
    flush(stdout)
    MOI.Utilities.attach_optimizer(backend(model))
    task = unsafe_backend(model).task
    dest = joinpath(out, "gsb.task.gz")
    Mosek.writedata(task, dest)
    println("Saved $dest at $(now())")
    Mosek.putintparam(task, Mosek.MSK_IPAR_NUM_THREADS, threads)
    Mosek.putintparam(task, Mosek.MSK_IPAR_INTPNT_MAX_NUM_REFINEMENT_STEPS, 8)
    Mosek.putstreamfunc(task, Mosek.MSK_STREAM_LOG, SolverLog.stream())
    for p in (Mosek.MSK_DPAR_INTPNT_CO_TOL_PFEAS, Mosek.MSK_DPAR_INTPNT_CO_TOL_DFEAS,
              Mosek.MSK_DPAR_INTPNT_CO_TOL_REL_GAP, Mosek.MSK_DPAR_INTPNT_CO_TOL_NEAR_REL)
        println("$p = $(Mosek.getdouparam(task, p))")
    end
    flush(stdout)
    JuMP.optimize!(model)
    @assert unsafe_backend(model).task === task
    status = termination_status(model)
    result = Dict{String,Any}("L"=>L, "threads"=>threads, "termination"=>string(status),
        "raw_status"=>raw_status(model), "return_code"=>Mosek.tostr(unsafe_backend(model).trm),
        "solver_seconds"=>solve_time(model), "peak_rss_bytes"=>Int(Sys.maxrss()),
        "constraints"=>Mosek.getnumcon(task), "blocks"=>Mosek.getnumbarvar(task))
    if Mosek.solutiondef(task, Mosek.MSK_SOL_ITR)
        info = Mosek.getsolutioninfo(task, Mosek.MSK_SOL_ITR)
        SolverLog.objectives(info)
        result["primal"] = info[1]
        result["dual"] = info[7]
        result["primal_violation"] = maximum(info[2:6])
        result["dual_violation"] = maximum(info[8:end])
        result["gap"] = abs(info[1] - info[7])
        L == 6 && (result["table_xi_error"] = abs(info[1] + 0.51495867))
    end
    TOML.print(result)
    open(io -> TOML.print(io, result), joinpath(out, "status.toml"), "w")
    status == MOI.OPTIMAL || error("GSB did not attain OPTIMAL")
    L == 6 && result["table_xi_error"] > 1e-5 && error("Outside Table XI tolerance")
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("Usage: gsb_diagnostics.jl 4|6 threads output_dir")
    const L = parse(Int, ARGS[1])
    const threads = parse(Int, ARGS[2])
    const out = abspath(ARGS[3])
    @assert L in (4,6) && threads > 0
    @assert !ispath(joinpath(out, "gsb.task.gz"))
    mkpath(out)
    BLAS.set_num_threads(1)
    println("GSB L=$L J1=1 J2=0.5 degree=4 extra=true threads=$threads at $(now())")
    flush(stdout)
    sampler = joinpath(@__DIR__, "..", "memory.py")
    watcher = run(`python3 $sampler $(getpid()) $(joinpath(out, "memory.csv"))`; wait=false)
    try
        GSB([UInt16[1,4], UInt16[1,7]], [1.5,0.75], L, 4; lattice="square", extra=true, QUIET=false)
    finally
        process_running(watcher) && kill(watcher)
        wait(watcher)
    end
end
end
