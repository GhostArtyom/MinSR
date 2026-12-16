"""Use the pinned GSB source, intercepting only its unqualified optimize! call."""
module CheckpointGSB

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
    println("MOSEK: $(Mosek.tostr(solver.trm)), $(JuMP.raw_status(model))")
    println("JuMP: $(termination_status(model))")
    flush(stdout)
end

const src = dirname(pathof(QMBCertify))
include(joinpath(src, "basicfunction.jl"))
include(joinpath(src, "positivity.jl"))
include(joinpath(src, "sos.jl"))

function solve(before_solve, args...; kwargs...)
    task_local_storage(:gsb_before_solve, before_solve) do
        GSB(args...; kwargs...)
    end
end
end
