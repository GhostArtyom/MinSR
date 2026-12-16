# Exchange sparse coefficients and packed Gram blocks, never solver tasks.
using LinearAlgebra, SparseArrays, QMBCertify, TOML
include("fourier.jl")

function main(action, size, variant, out)
    BLAS.set_num_threads(1)
    L = parse(Int, size)
    @assert L in (4,6,8,10) && variant in ("baseline", "corner")
    corner = variant == "corner"
    degree = L == 10 ? 3 : 4
    if action == "build"
        sectors, rdms, rhs = Fourier.prepare(L, degree, [UInt16[1,4], UInt16[1,7]]; corner)
        sizes = open(joinpath(out, "coefficients.bin"), "w") do io
            write(io, rhs)
            Fourier.foreach_block(L, sectors, rdms, length(rhs)+1) do _, n, block
                # Native-endian CSC, zero-based for the Python API.
                write(io, Int64.(block.colptr) .- 1, Int32.(rowvals(block) .- 1), nonzeros(block))
            end
        end
        open(joinpath(out,"model.toml"),"w") do io
            TOML.print(io, Dict("L"=>L, "variant"=>variant, "blocks"=>sizes,
                                "moments"=>length(rhs)))
        end
    elseif action == "export"
        model = TOML.parsefile(joinpath(out,"model.toml"))
        @assert model["L"] == L && model["variant"] == variant
        sectors = [(Fourier.orbits(QMBCertify.split_basis(L,degree,s;lattice="square",extra=true),L),
                    nothing) for s in 0:1]
        open(joinpath(out,"gram.bin")) do io
            function read_gram(id,n)
                @assert model["blocks"][id] == n
                return read!(io, Vector{Float64}(undef,n*(n+1)÷2))
            end
            Fourier.export_witness(joinpath(out,"witness.toml"),L,sectors,corner,read_gram)
            @assert eof(io)
        end
    else
        error("Expected build or export")
    end
end
main(ARGS...)
