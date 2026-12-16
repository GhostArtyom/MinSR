"""Two-dimensional translation reduction of the pinned QMBCertify square word list."""
module Fourier

using LinearAlgebra, Mosek, QMBCertify, SparseArrays, TOML

const Word = Vector{UInt16}
const Offset = Tuple{Int,Int}

function transform(word, L, shift, sign=1)
    out = Word()
    for p in word
        x, y = QMBCertify.location(cld(Int(p), 3))
        site = slabel(1 + sign*(x-1) + shift[1], 1 + sign*(y-1) + shift[2]; L=L)
        push!(out, 3*(site-1) + mod1(p, 3))
    end
    return sort!(out)
end

function orbits(words, L)
    shifts = [(x,y) for x in 0:L-1 for y in 0:L-1]
    lookup = Dict{Word,Tuple{Int,Offset}}()
    reps = Word[]
    stabilizers = Vector{Offset}[]
    for word in words
        w = sort(word)
        haskey(lookup, w) && continue
        push!(reps, w)
        fixed = Offset[]
        for r in shifts
            t = transform(w, L, r)
            t == w && push!(fixed, r)
            get!(lookup, t, (length(reps), r))
        end
        push!(stabilizers, fixed)
    end
    @assert length(lookup) == length(Set(sort.(words)))
    # Reducing to the momentum wedge requires closure under D4.
    for w in reps, sx in (1,-1), sy in (1,-1), swap in (true, false)
        image = Word()
        for p in w
            x, y = QMBCertify.location(cld(Int(p), 3)) .- 1
            a, b = swap ? (y, x) : (x, y)
            push!(image, 3*(slabel(1+sx*a, 1+sy*b; L=L)-1) + mod1(p, 3))
        end
        @assert haskey(lookup, sort!(image))
    end
    inversion = [lookup[transform(w, L, (0,0), -1)] for w in reps]
    return (; reps, shifts, stabilizers, inversion)
end

function products(orbits, L, ids)
    (; reps, shifts) = orbits
    n = length(reps)
    # Signed moment index. Multiplying each row by i^degree makes every
    # nonzero real-space moment real under the Pauli parity selection rule.
    terms = zeros(Int32, length(shifts), n, n)
    for j in 1:n
        for (r, shift) in enumerate(shifts)
            translated = transform(reps[j], L, shift)
            for i in 1:j
                word, phase = QMBCertify.reduce!([reps[i]; translated]; L=L, lattice="square")
                iszero(phase) && continue
                sign = phase * im^mod(length(reps[j])-length(reps[i]), 4)
                @assert isreal(sign)
                id = get!(ids, word, length(ids)+1)
                terms[r,i,j] = Int32(real(sign))*id
                back = 1 + mod(-shift[1], L)*L + mod(-shift[2], L)
                terms[back,j,i] = terms[r,i,j]
            end
        end
        if j % 20 == 0 || j == n
            println("Relative products: $j/$n, moments=$(length(ids))")
            flush(stdout)
        end
    end
    return terms
end

wave(k, r) = k[1]*r[1] + k[2]*r[2]

function real_basis(orbits, L, k)
    (; reps, inversion, stabilizers) = orbits
    # Rows fixed under a nontrivial translation vanish outside its annihilator.
    active = [i for i in eachindex(reps) if all(r -> wave(k,r) % L == 0, stabilizers[i])]
    index = Dict(i => col for (col,i) in enumerate(active))
    rows = [Pair{Int,ComplexF64}[] for _ in reps]
    for i in active
        j, shift = inversion[i]
        j < i && continue
        # I w_i = T_shift w_j. A half-shift phase makes inversion swap
        # i,j without phases; its even and i-times-odd combinations give
        # a real symmetric block, rather than a doubled realification.
        phase = cispi(-wave(k,shift)/L) / sqrt(length(stabilizers[i]))
        a, b = index[i], index[j]
        if i == j
            push!(rows[i], a => phase)
        else
            push!(rows[i], a => phase/sqrt(2), b => im*phase/sqrt(2))
            push!(rows[j], a => phase/sqrt(2), b => -im*phase/sqrt(2))
        end
    end
    return rows, length(active)
end

function coefficients(orbits, terms, L, k, moments)
    rows, n = real_basis(orbits, L, k)
    phases = [cispi(2*wave(k,r)/L) for r in orbits.shifts]
    # Assemble only one momentum block at a time. Columns correspond to
    # Pauli moments; each column is a sparse lower triangular matrix.
    positions = Int32[]
    columns = Int32[]
    values = ComplexF64[]
    for j in eachindex(rows), i in eachindex(rows)
        for (a, u) in rows[i], (b, v) in rows[j]
            a < b && continue
            for r in eachindex(phases)
                t = terms[r,i,j]
                t == 0 && continue
                push!(positions, a + n*(b-1))
                push!(columns, abs(t))
                push!(values, sign(t)*conj(u)*v*phases[r])
            end
        end
    end
    block = sparse(positions, columns, values, n*n, moments)
    @assert maximum(abs ∘ imag, nonzeros(block)) < 1e-10
    return n, droptol!(real(block), 1e-12)
end

function add_block(task, blockid, n, block)
    appendbarvars(task, [n])
    for col in axes(block, 2)
        nz = nzrange(block, col)
        isempty(nz) && continue
        rows = rowvals(block)[nz] .- 1
        sym = appendsparsesymmat(task, n, rows .% n .+ 1, rows .÷ n .+ 1, nonzeros(block)[nz])
        if col == 1
            putbarcj(task, blockid, [sym], [1.0])
        else
            putbaraij(task, col-1, blockid, [sym], [1.0])
        end
    end
end

function corner_blocks(L, ids)
    # 128 rho_R for two plaquettes sharing one spin. Pauli strings with
    # even X,Y,Z counts preserve Z parity and have real matrix elements.
    sites = [slabel(x,y; L=L) for (x,y) in ((1,1),(1,2),(2,1),(2,2),(2,3),(3,2),(3,3))]
    positions = [Int32[], Int32[]]
    columns = [Int32[], Int32[]]
    values = [Float64[], Float64[]]
    for axes in Iterators.product(ntuple(_ -> 0:3, 7)...)
        any(a -> isodd(count(==(a), axes)), 1:3) && continue
        word = UInt16[3*(sites[i]-1)+a for (i,a) in enumerate(axes) if a != 0]
        reduced, sign = QMBCertify.reduce!(word; L=L, lattice="square")
        @assert sign == 1
        col = get!(ids, reduced, length(ids)+1)
        flip = sum(1 << (i-1) for (i,a) in enumerate(axes) if a in (1,2); init=0)
        phase = sum(1 << (i-1) for (i,a) in enumerate(axes) if a in (2,3); init=0)
        for src in 0:127
            dst = src ⊻ flip
            dst < src && continue
            p = 1 + isodd(count_ones(src))
            push!(positions[p], 1 + (dst >> 1) + 64*(src >> 1))
            push!(columns[p], col)
            push!(values[p], (-1)^(count_ones(src & phase) + count(==(2), axes)÷2))
        end
    end
    return [dropzeros!(sparse(positions[p], columns[p], values[p], 64^2, length(ids))) for p in 1:2]
end

# Save a sum of squares in the *original* Pauli coordinates. The verifier
# treats these rounded factors as arbitrary integers, not as exact eigenvectors.
function export_witness(path, L, sectors, corner, read_gram)
    function encode(p)
        x, y = QMBCertify.location(cld(Int(p), 3)) .- 1
        return 3*(x*L+y) + mod(Int(p)-1, 3)
    end
    scale = 1 << 38
    quantize(a) = round.(Int64, scale .* vec(a))
    function gram_root(id, n)
        z = zeros(n,n)
        z[tril!(trues(n,n))] = read_gram(id, n)
        all(isfinite, z) || error("Nonfinite Gram block $id")
        d, v = eigen(Symmetric(z, :L))
        return v * Diagonal(sqrt.(max.(0, d)))
    end
    groups = Dict[]
    id = 0
    for (o, _) in sectors
        blocks = Dict[]
        for x in 0:L÷2, y in 0:x
            id += 1
            k = (x,y)
            rows, n = real_basis(o, L, k)
            root = gram_root(id, n)
            factors = zeros(ComplexF64, length(rows), n)
            for (i,row) in enumerate(rows), (j,u) in row
                factors[i,:] .+= im^length(o.reps[i]) * u .* root[j,:]
            end
            waves = [cispi(2*wave(k,r)/L) for r in o.shifts]
            push!(blocks, Dict("factor_re"=>quantize(real(factors)), "factor_im"=>quantize(imag(factors)),
                               "wave_re"=>quantize(real(waves)), "wave_im"=>quantize(imag(waves))))
        end
        push!(groups, Dict("words"=>[Int[encode(p) for p in w] for w in o.reps], "blocks"=>blocks))
    end
    data = Dict{String,Any}("L"=>L, "scale"=>scale, "groups"=>groups)
    if corner
        data["corner"] = [quantize(gram_root(id+p, 64)) for p in 1:2]
    end
    open(io -> TOML.print(io, data), path, "w")
end

function prepare(L, degree, supp; extra=true, corner=false, J2=0.5)
    ids = Dict{Word,Int32}(Word() => 1)
    # The three nontrivial sign sectors differ only by cyclic axis relabeling.
    sectors = map(0:1) do label
        words = QMBCertify.split_basis(L, degree, label; lattice="square", extra=extra)
        o = orbits(words, L)
        println("Sector $label: $(length(words)) rows, $(length(o.reps)) translation orbits")
        flush(stdout)
        (o, products(o, L, ids))
    end
    rdms = corner ? corner_blocks(L, ids) : ()
    rhs = zeros(length(ids)-1)
    rhs[ids[supp[1]]-1] = 1.5
    rhs[ids[supp[2]]-1] = 1.5 * J2
    return sectors, rdms, rhs
end

function foreach_block(emit, L, sectors, rdms, moments)
    sizes = Int[]
    for (o, terms) in sectors, x in 0:L÷2, y in 0:x
        n, block = coefficients(o, terms, L, (x,y), moments)
        push!(sizes, n)
        emit(length(sizes), n, block)
        println("Block $(length(sizes)): k=($x,$y) n=$n nnz=$(nnz(block))")
        flush(stdout)
    end
    for block in rdms
        push!(sizes, 64)
        emit(length(sizes), 64, block)
    end
    return sizes
end

function solve(L, degree, supp; before_solve, extra=true, corner=false, J2=0.5, witness=nothing)
    witness !== nothing && J2 != 0.5 && error("Witness requires J2=0.5")
    sectors, rdms, rhs = prepare(L, degree, supp; extra, corner, J2)
    # For M(y)=M0+sum(y_j Mj), the SOS dual is max -<M0,Z>
    # subject to <Mj,Z>=c_j and Z >= 0. MOSEK minimizes <M0,Z> here.
    return maketask() do task
        putstreamfunc(task, MSK_STREAM_LOG, msg -> (print(msg); flush(stdout)))
        appendcons(task, length(rhs))
        putconboundslice(task, 1, length(rhs)+1, fill(MSK_BK_FX, length(rhs)), rhs, rhs)
        sizes = foreach_block(L, sectors, rdms, length(rhs)+1) do id, n, block
            add_block(task, id, n, block)
        end
        putobjsense(task, MSK_OBJECTIVE_SENSE_MINIMIZE)
        GC.gc()
        before_solve(task)
        code = optimize(task)
        termination = Mosek.tostr(code)
        solutiondef(task, MSK_SOL_ITR) || error("No interior-point solution: $termination")
        status = getsolsta(task, MSK_SOL_ITR)
        info = getsolutioninfo(task, MSK_SOL_ITR)
        optimal = code == MSK_RES_OK && status == MSK_SOL_STA_OPTIMAL && all(isfinite, info)
        state = Mosek.tostr(status)
        println("Termination=$termination, solution=$state, optimal=$optimal, numerical=$(-info[1])")
        witness === nothing && !optimal && error("MOSEK returned $termination, $state")
        witness === nothing || export_witness(witness, L, sectors, corner,
            (id, n) -> getbarxj(task, MSK_SOL_ITR, id))
        Dict("return_code" => termination, "status" => state, "optimal" => optimal,
             "numerical_spin_per_site" => -info[1], "moment_primal" => -info[7],
             "gap" => info[1]-info[7], "sos_violation" => maximum(info[2:6]),
             "moment_violation" => maximum(info[8:end]), "blocks" => sizes,
             "moments" => length(rhs))
    end
end

end
