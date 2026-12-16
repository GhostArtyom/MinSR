"""Wang et al., PRX 14, 031006: periodic square, J1=1 and J2=1/2, with a J2=0 control."""
module WangSquare

using Dates, JuMP, LinearAlgebra, MosekTools, QMBCertify, TOML

include("fourier.jl")
include("gsb_checkpoint.jl")

function checkpoint(task, out, compact)
    if haskey(ENV, "MINSR_SDP_THREADS")
        Mosek.putintparam(task, Mosek.MSK_IPAR_NUM_THREADS, parse(Int, ENV["MINSR_SDP_THREADS"]))
    end
    file = compact ? "fourier.task.gz" : "gsb.task.gz"
    path = joinpath(out, file)
    # Publish only complete files. A failed write must not start a long solve.
    tmp = joinpath(out, "partial-$file")
    Mosek.writedata(task, tmp)
    mv(tmp, path)
    println("Saved $path at $(now())")
    flush(stdout)
    Mosek.putstreamfunc(task, Mosek.MSK_STREAM_LOG, msg -> (print(msg); flush(stdout)))
end

const references = Dict(6 => -0.51495867, 8 => -0.51398956, 10 => -0.51462802)
const table_ix = Dict(4 => -0.70305078, 6 => -0.68317181, 8 => -0.67967080, 10 => -0.68003093)

function configuration(L, variant="baseline")
    L in (4, 6, 8, 10) || error("Expected L=4 (smoke), 6, 8 or 10")
    # Use canonical representatives, not the chain's distance-two convention.
    function bond(x, y)
        word = UInt16[1, 3 * (slabel(x, y; L=L) - 1) + 1]
        reduced, phase = QMBCertify.reduce!(word; L=L, lattice="square")
        @assert phase == 1
        return reduced
    end
    supp = [bond(2, 1), bond(2, 2)]
    @assert supp == [[1, 4], [1, 7]]
    degree = L == 10 || variant == "no-plaquettes" ? 3 : 4
    extra = variant != "short-pairs"
    sizes = [length(QMBCertify.split_basis(L, degree, i; lattice="square", extra=extra)) for i in 0:3]
    if variant in ("baseline", "corner", "table-ix")
        @assert sum(sizes) == Dict(4=>5377, 6=>15661, 8=>29569, 10=>38101)[L]
    end
    println("L=$L variant=$variant degree=$degree sectors=$sizes rows=$(sum(sizes))")
    return supp, degree, sizes, extra
end

function check_license()
    model = Model(MosekTools.Optimizer)
    set_silent(model)
    @variable(model, X[1:2, 1:2], PSD)
    @constraint(model, X[1, 2] == 1)
    @objective(model, Min, tr(X))
    optimize!(model)
    @assert termination_status(model) == MOI.OPTIMAL
    @assert isapprox(objective_value(model), 2; atol=1e-6)
    println("MOSEK PSD test passed")
end

function main(args)
    BLAS.set_num_threads(1)
    println("Julia $VERSION, QMBCertify $(pkgversion(QMBCertify)), MOSEK $(Mosek.getversion())")
    if args == ["check"]
        foreach(configuration, (4, 6, 8, 10))
        return
    end
    compact = length(args) in (2,3) && args[2] == "--fourier"
    length(args) == 1 || compact || error("Usage: reproduce_wang.jl check|license|4|6|8|10 [--fourier [witness|corner|no-plaquettes|short-pairs|table-ix]]")
    args == ["license"] && return check_license()
    L = parse(Int, first(args))
    variant = length(args) == 3 ? args[3] : "baseline"
    variant in ("baseline", "witness", "corner", "no-plaquettes", "short-pairs", "table-ix") || error("Unknown variant")
    J2 = variant == "table-ix" ? 0.0 : 0.5
    supp, degree, sizes, extra = configuration(L, variant == "witness" ? "baseline" : variant)
    check_license()  # Fail before allocating the full moment basis products.
    root = abspath(joinpath(@__DIR__, "..", "..", "runs", "diagnostics", "sdp"))
    method = !compact ? "wang" : variant == "baseline" ? "fourier" : "fourier-$variant"
    out = mktempdir(mkpath(root); prefix="$method-L$L-$(Dates.format(now(), "yyyymmdd_HHMMSS"))-", cleanup=false)
    log = abspath(joinpath(out, "solver.log"))
    memory = abspath(joinpath(out, "memory.csv"))
    witness = variant in ("witness", "corner") ? joinpath(out, "witness.toml") : nothing
    println("Solver log: $log")
    println("Memory samples: $memory")
    save_model = task -> checkpoint(task, out, compact)
    flush(stdout)
    # An external process keeps sampling during native MOSEK calls and Julia GC.
    sampler = joinpath(@__DIR__, "..", "memory.py")
    watcher = run(`python3 $sampler $(getpid()) $memory`; wait=false)
    result = try
        open(log, "w") do io
            redirect_stdout(io) do
                println("Assembling $method L=$L J2=$J2 degree=$degree sectors=$sizes at $(now())")
                flush(stdout)
                if compact
                    @timed Fourier.solve(L, degree, supp; before_solve=save_model, extra=extra, corner=variant == "corner", J2=J2, witness=witness)
                else
                    @timed CheckpointGSB.solve(save_model, supp, [1.5, 0.75], L, degree; lattice="square", extra=true, QUIET=false)
                end
            end
        end
    finally
        process_running(watcher) && kill(watcher)
        wait(watcher)
        isfile(memory) || @warn "No memory samples recorded"
    end
    # GSB 0.1.0 prints non-optimal status but still returns the objective.
    occursin("termination status:", read(log, String)) && error("Non-optimal solve: see $log")
    e = compact ? result.value["numerical_spin_per_site"] : first(result.value)
    isfinite(e) || error("Non-finite objective")
    summary = Dict{String,Any}("method"=>method, "L"=>L, "J1"=>1.0, "J2"=>J2, "degree"=>degree,
        "sectors"=>sizes, "numerical_spin_per_site"=>e, "numerical_pauli_total"=>4*L^2*e,
        "seconds"=>result.time, "peak_rss_bytes"=>Int(Sys.maxrss()), "mosek"=>join(Mosek.getversion(), "."))
    compact && merge!(summary, result.value)
    target = variant == "table-ix" ? table_ix : references
    if haskey(target, L) && variant in ("baseline", "witness", "table-ix")
        summary["reference"] = target[L]
        summary["absolute_error"] = abs(e - target[L])
    end
    open(io -> TOML.print(io, summary), joinpath(out, "summary.toml"), "w")
    TOML.print(summary)
    if !compact && get(summary, "absolute_error", 0) > 1e-5
        error("Outside Wang reproduction tolerance")
    end
end

main(ARGS)
end
