"""Use the pinned GSB source, intercepting only its unqualified optimize! call."""
module CheckpointGSB
include("solver_log.jl")

import JuMP, QMBCertify
using JuMP: @constraint, @objective, @variable, MOI, AffExpr, Model, VariableRef,
    add_to_expression!, dual, objective_value, optimizer_with_attributes, primal_status,
    set_optimizer_attribute, termination_status, value
using LinearAlgebra, MosekTools

function optimize!(model)
    flush(stdout)
    MOI.Utilities.attach_optimizer(JuMP.backend(model))
    solver = JuMP.unsafe_backend(model)
    task_local_storage(:gsb_before_solve)(solver.task)
    JuMP.optimize!(model)
    @assert solver === JuMP.unsafe_backend(model)
    SolverLog.line("MOSEK: $(Mosek.tostr(solver.trm)), $(JuMP.raw_status(model))")
    SolverLog.line("JuMP: $(termination_status(model))")
    flush(stdout)
    # JuMP can report SLOW_PROGRESS while the native iterate is OPTIMAL.
    Mosek.solutiondef(solver.task, Mosek.MSK_SOL_ITR) || error("Missing interior-point solution")
    state = Mosek.getsolsta(solver.task, Mosek.MSK_SOL_ITR)
    info = Mosek.getsolutioninfo(solver.task, Mosek.MSK_SOL_ITR)
    SolverLog.objectives(info)
    state == Mosek.MSK_SOL_STA_OPTIMAL && all(isfinite, info) || error("No finite optimal solution")
    merge!(task_local_storage(:gsb_status), Dict(
        "return_code"=>Mosek.tostr(solver.trm), "status"=>Mosek.tostr(state),
        "normal_termination"=>solver.trm == Mosek.MSK_RES_OK, "optimal"=>true,
        "primal"=>info[1], "dual"=>info[7],
        "gap"=>abs(info[1]-info[7]), "primal_violation"=>maximum(info[2:6]),
        "dual_violation"=>maximum(info[8:end])))
end

const src = dirname(pathof(QMBCertify))
include(joinpath(src, "basicfunction.jl"))
include(joinpath(src, "positivity.jl"))
include(joinpath(src, "sos.jl"))

function solve(before_solve, args...; diagnostics=Dict{String,Any}(), kwargs...)
    task_local_storage(:gsb_before_solve, before_solve) do
        task_local_storage(:gsb_status, diagnostics) do
            GSB(args...; kwargs...)
        end
    end
end
end
