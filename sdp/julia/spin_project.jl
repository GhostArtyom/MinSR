# One m_x=0 component per global operator-spin multiplet on the L=10 torus.
using LinearAlgebra, TOML
include("fourier.jl")

# Cartesian infinitesimal rotations on the tensor factors of a Pauli string.
function generator(w, axis)
    result = Tuple{Fourier.Word,Int}[]
    for (i,p) in enumerate(w)
        a = mod1(Int(p),3)
        a == axis && continue
        q = copy(w)
        q[i] = Int(p) - a + (6-axis-a)
        push!(result, (q, mod(a-axis,3) == 1 ? 1 : -1))
    end
    result
end

function rotations(o, L)
    lookup = Dict(Fourier.transform(w,L,r) => (i,r) for (i,w) in enumerate(o.reps) for r in o.shifts)
    terms = Tuple{Int,Int,Fourier.Offset,Int,Int}[]
    for (i,w) in enumerate(o.reps), axis in 1:3, (q,a) in generator(w,axis), (p,b) in generator(q,axis)
        j,r = lookup[p]
        push!(terms,(j,i,r,axis,-a*b))
    end
    terms
end

function project(o, terms, L, k, label)
    rows,n = Fourier.real_basis(o,L,k)
    u = zeros(ComplexF64,length(rows),n)
    for i in eachindex(rows), (j,x) in rows[i]
        u[i,j] = x
    end
    # J² + 32 J_x² isolates m_x=0 since j<=4.
    h = zeros(ComplexF64,length(rows),length(rows))
    for (j,i,r,axis,c) in terms
        # Each translated target has |Stab(j)| representatives. The Fourier
        # change of basis divides by sqrt(|Stab(i)| |Stab(j)|).
        h[j,i] += length(o.stabilizers[j])*(axis==1 ? 33 : 1)*c*cispi(-2*Fourier.wave(k,r)/L)
    end
    h = u'*h*u
    @assert norm(imag(h)) < 1e-9 && norm(h-h') < 1e-9 (k,label,norm(imag(h)),norm(h-h'))
    d,v = eigen(Symmetric(real(h)))
    parts = Matrix{Float64}[]
    for j in label:2:4
        a = v[:,abs.(d .- j*(j+1)) .< 1e-8]
        # Orthonormalize coordinate projections to avoid dense mixing of supports.
        q = zeros(n,0)
        for x in eachcol(a*a')
            z = x - q*(q'*x)
            norm(z) > 1e-8 && (q = hcat(q,normalize(z)))
        end
        @assert size(q)==size(a) && norm(q*q'-a*a') < 1e-9
        push!(parts,q)
    end
    parts
end

function main(src)
    BLAS.set_num_threads(1)
    model = TOML.parsefile(joinpath(src,"model.toml"))
    L = model["L"]
    @assert L == 10 && model["pair_reduced"]
    open(joinpath(src,"spin.bin"),"w") do io
        id = 0
        for label in 0:1
            o = Fourier.orbits(Fourier.global_basis(L,3,label; basis=model["basis"]),L)
            terms = rotations(o,L)
            for x in 0:L÷2, y in 0:x
                id += 1
                @assert model["blocks"][id] == last(Fourier.real_basis(o,L,(x,y)))
                for a in project(o,terms,L,(x,y),label)
                    write(io, Int64(size(a,2)), a)
                end
            end
        end
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
