# Exchange sparse coefficients and packed Gram blocks, never solver tasks.
using LinearAlgebra, SparseArrays, QMBCertify, TOML
include("fourier.jl")

function main(action, size, variant, out, basis="standard")
    BLAS.set_num_threads(1)
    L = parse(Int, size)
    @assert L in (4,6,8,10)
    degree = L == 10 ? 3 : 4
    if action in ("build", "build-joint")
        ids = Dict{Fourier.Word,Int32}(Fourier.Word() => 1)
        sectors, rdms, rhs = Fourier.prepare(L, degree, [UInt16[1,4], UInt16[1,7]]; region=variant, ids, basis)
        if action == "build-joint"
            open(joinpath(out,"words.txt"), "w") do io
                for w in sort!(collect(keys(ids)); by=w->ids[w])
                    codes = map(w) do p
                        x, y = QMBCertify.location(cld(Int(p), 3)) .- 1
                        3*(x*L+y) + mod(Int(p)-1, 3)
                    end
                    println(io, join(codes, " "))
                end
            end
        end
        sizes = open(joinpath(out, "coefficients.bin"), "w") do io
            write(io, rhs)
            Fourier.foreach_block(L, sectors, rdms, length(rhs)+1) do _, n, block
                # Native-endian CSC, zero-based for the Python API.
                write(io, Int64.(block.colptr) .- 1, Int32.(rowvals(block) .- 1), nonzeros(block))
            end
        end
        open(joinpath(out,"model.toml"),"w") do io
            TOML.print(io, Dict("L"=>L, "variant"=>variant, "basis"=>basis, "blocks"=>sizes,
                                "moments"=>length(rhs)))
        end
    elseif action == "export"
        model = TOML.parsefile(joinpath(out,"model.toml"))
        @assert model["L"] == L && model["variant"] == variant
        @assert get(model, "basis", "standard") == basis
        sectors = [(Fourier.orbits(Fourier.global_basis(L,degree,s; basis),L),
                    nothing) for s in 0:1]
        sizes = get(model,"original_blocks",model["blocks"])
        open(joinpath(out,haskey(model,"original_blocks") ? "lifted.bin" : "gram.bin")) do io
            function read_gram(id,n)
                @assert sizes[id] == n
                return read!(io, Vector{Float64}(undef,n*(n+1)÷2))
            end
            Fourier.export_witness(joinpath(out,"witness.toml"),L,sectors,false,read_gram;
                                   region=variant, su2_local=get(model,"su2_local",false))
            @assert eof(io)
        end
    else
        error("Expected build or export")
    end
end
main(ARGS...)
