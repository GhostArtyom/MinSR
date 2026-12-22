"""Two-dimensional translation reduction of the pinned QMBCertify square word list."""
module Fourier
include("solver_log.jl")

using LinearAlgebra, Mosek, QMBCertify, SparseArrays, TOML

const Word = Vector{UInt16}
const Offset = Tuple{Int,Int}

# Seeds on the infinite square lattice. Each separated-bond family uses one
# specified separation; the D4 orbit, not an arbitrary orientation, is added.
const FOUR_SITES = Dict(
    "plaquette" => [(0,0),(1,0),(0,1),(1,1)],
    "line4" => [(0,0),(1,0),(2,0),(3,0)],
    "tee" => [(0,0),(1,0),(2,0),(1,1)],
    "zigzag" => [(0,0),(1,0),(1,1),(2,1)],
    "ell" => [(0,0),(0,1),(0,2),(1,2)],
    "diagonal" => [(0,0),(1,1),(2,2),(3,3)],
    "diamond" => [(0,1),(1,0),(2,1),(1,2)],
    "diagbend" => [(0,0),(1,1),(2,2),(3,1)],
    "parallel" => [(0,0),(1,0),(0,2),(1,2)],
    "diagpair" => [(0,0),(1,1),(2,-2),(3,-1)],
    "mixed" => [(0,0),(1,0),(0,2),(1,3)],
)

const FOUR_COMBINATIONS = Dict(
    "oi" => ("plaquette", "line4"),
    "ot" => ("plaquette", "tee"),
    "it" => ("line4", "tee"),
    "oit" => ("plaquette", "line4", "tee"),
    "oil" => ("plaquette", "line4", "ell"),
    "otl" => ("plaquette", "tee", "ell"),
    "itl" => ("line4", "tee", "ell"),
    "oitl" => ("plaquette", "line4", "tee", "ell"),
    "all5" => ("plaquette", "line4", "tee", "zigzag", "ell"),
)

function four_shapes(basis)
    names = get(FOUR_COMBINATIONS, basis, (basis,))
    shapes = Set{NTuple{4,Offset}}()
    for name in names, sx in (-1,1), sy in (-1,1), flip in (false,true)
        points = [flip ? (sx*y,sy*x) : (sx*x,sy*y) for (x,y) in FOUR_SITES[name]]
        a, b = minimum(first,points), minimum(last,points)
        push!(shapes, Tuple(sort([(x-a,y-b) for (x,y) in points])))
    end
    return sort!(collect(shapes))
end

function global_basis(L, degree, label; extra=true, basis="standard")
    standard(d) = QMBCertify.split_basis(L, d, label; lattice="square", extra=extra)
    if first(split(basis, ':')) == "interaction"
        words = filter(standard(2)) do w
            length(w) < 2 && return true
            p, q = [QMBCertify.location(cld(Int(i), 3)) for i in w]
            all(d -> min(abs(d), L-abs(d)) <= 1, p .- q)
        end
        @assert length(words) == (label == 0 ? 1+12L^2 : 9L^2)
        basis == "interaction" && return words
        # Each suffix encodes a single Pauli row by zero-based site*3+axis.
        # Complete its space-group orbit and the six axis permutations.
        for codes in split(basis, ':')[2:end]
            sites = [divrem(p,3) for p in parse.(Int,split(codes,','))]
            @assert all(x -> 0 <= x[1] < L^2, sites) && allunique(first.(sites))
            for a in 0:2, b in 0:2
                a == b && continue
                perm = (a,b,3-a-b)
                mask = foldl(xor, (1 << perm[t+1] for (_,t) in sites); init=0)
                mask in (label,7-label) || continue
                for sx in (-1,1), sy in (-1,1), flip in (false,true)
                    seed = Word()
                    for (i,t) in sites
                        x,y = divrem(i,L)
                        u,v = flip ? (y,x) : (x,y)
                        push!(seed, 3*(slabel(1+sx*u,1+sy*v;L=L)-1)+1+perm[t+1])
                    end
                    for i in 0:L-1, j in 0:L-1
                        push!(words,transform(seed,L,(i,j)))
                    end
                end
            end
        end
        sort!.(words)
        return unique!(words)
    end
    basis == "standard" && return standard(degree)
    L == 10 && degree == 3 && extra || error("Extensions require the L=10 standard basis")
    if basis in ("manhattan4", "manhattan4-paths", "manhattan5", "manhattan5-paths", "axis4", "axis4-paths")
        manhattan = startswith(basis, "manhattan")
        radius = startswith(basis, "manhattan5") ? 5 : 4
        pair_basis = radius == 5 ? "oit-pairs" : "oit-axis4"
        pairs = filter(global_basis(L, degree, label; basis=pair_basis)) do w
            length(w) == 2 || return false
            manhattan || return true
            p, q = [QMBCertify.location(cld(Int(i), 3)) for i in w]
            sum(d -> min(abs(d), L-abs(d)), p .- q) <= radius
        end
        neighbors = !manhattan ? 52 : radius == 5 ? 58 : 40
        @assert length(pairs) == (L^2 * neighbors ÷ 2) * (label == 0 ? 3 : 2)
        source = endswith(basis, "-paths") ? "paths7" : "standard"
        words = global_basis(L, degree, label; basis=source)
        return append!(filter(w -> length(w) != 2, words), pairs)
    end
    if basis in ("manhattan3", "manhattan3-paths", "square5", "square5-paths")
        source = endswith(basis, "-paths") ? "paths7" : "standard"
        square = startswith(basis, "square5")
        return filter(global_basis(L, degree, label; basis=source)) do w
            length(w) == 2 || return true
            p, q = [QMBCertify.location(cld(Int(i), 3)) for i in w]
            dx, dy = map(d -> min(abs(d), L - abs(d)), p .- q)
            square ? max(dx,dy) <= 2 : dx + dy <= 3
        end
    end
    basis == "plaquette" && return standard(4)
    words = standard(3)
    if basis == "oit-connected"
        # Keep the original prefix once, then append all distant pairs and
        # all missing connected triples, including every Cartesian component.
        pairs = global_basis(L, degree, label; basis="oit-pairs")
        triples = global_basis(L, degree, label; basis="oit-comm")
        append!(pairs, filter(w -> length(w)==3, triples))
        return unique!(pairs)
    end
    if basis in ("oit-products", "oit-comm", "paths7")
        old = basis == "paths7" ? words : global_basis(L, degree, label; basis="oit")
        # All zigzag placements, or all paths of two interaction bonds.
        other = basis == "oit-products" ? "zigzag" : "interaction:" * join(
            (join(3 .* collect(s) .+ collect(a), ",") for s in ((0,1,12),(0,2,11),(0,11,22))
             for a in ((0,0,0),(0,0,1),(0,1,0),(0,1,1),(0,1,2))), ":")
        extra_rows = global_basis(L, degree, label; basis=other)
        append!(old, filter(w -> length(w)==(basis=="oit-products" ? 4 : 3),extra_rows))
        return unique!(sort!.(old))
    end
    if basis in ("oit-path", "oit-pairs", "oit-axis4", "oit-diag3")
        words = global_basis(L, degree, label; basis="oit")
        axes = unique([mod1.(w, 3) for w in words if length(w)==2])
        if basis in ("oit-path", "oit-diag3")
            append!(words, filter(w -> length(w)==3, global_basis(L, degree, label; basis="diag3")))
        end
        if basis == "oit-diag3"
            sort!.(words)
            return unique!(words)
        end
        for x in 0:9, y in 0:9
            dx,dy = min(x,10-x),min(y,10-y)
            max(dx,dy)>3 || continue
            basis != "oit-pairs" && dx+dy != 4 && continue
            for a in axes, i in 0:9, j in 0:9
                seed = UInt16[a[1], 3*(slabel(1+x,1+y; L=L)-1)+a[2]]
                push!(words,transform(seed,L,(i,j)))
            end
        end
        sort!.(words)
        unique!(words)
        @assert count(w->length(w)==2,words) == (basis=="oit-pairs" ? 4950 : 2600)*(label==0 ? 3 : 2)
        return words
    end
    if basis in ("diag3", "diag34")
        axes3 = unique([mod1.(w, 3) for w in words if length(w) == 3])
        for a in axes3, dy in (-1,1)
            seed = UInt16[3*(slabel(1+i,1+dy*i; L=L)-1)+a[i+1] for i in 0:2]
            for x in 0:L-1, y in 0:L-1
                push!(words, transform(seed, L, (x,y)))
            end
        end
        basis == "diag3" && return words
        basis = "diagonal"
    end
    if basis == "line4"
        axes = unique([mod1.(w, 3) for w in standard(4) if length(w) == 4])
        for a in axes, (x,y) in ((1,0),(0,1))
            seed = UInt16[3*(slabel(1+x*i,1+y*i; L=L)-1)+a[i+1] for i in 0:3]
            for i in 0:L-1, j in 0:L-1
                push!(words, transform(seed, L, (i,j)))
            end
        end
    elseif haskey(FOUR_SITES,basis) || haskey(FOUR_COMBINATIONS,basis)
        axes = unique([mod1.(w, 3) for w in standard(4) if length(w) == 4])
        for points in four_shapes(basis), a in axes
            seed = UInt16[3*(slabel(1+x,1+y; L=L)-1)+a[i] for (i,(x,y)) in enumerate(points)]
            for r in 0:L-1, s in 0:L-1
                push!(words, transform(seed, L, (r,s)))
            end
        end
    elseif basis == "radius4"
        axes = unique([mod1.(w, 3) for w in words if length(w) == 2])
        for a in axes, x in 0:4, y in -4:4
            max(x,abs(y)) == 4 && (x > 0 || y > 0) || continue
            seed = UInt16[a[1], 3*(slabel(1+x,1+y; L=L)-1)+a[2]]
            for i in 0:L-1, j in 0:L-1
                push!(words, transform(seed, L, (i,j)))
            end
        end
    else
        error("Unknown basis: $basis")
    end
    return words
end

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

function products(orbits, L, ids; workers=Threads.nthreads())
    (; reps, shifts) = orbits
    n = length(reps)
    # Signed moment index. Multiplying each row by i^degree makes every
    # nonzero real-space moment real under the Pauli parity selection rule.
    terms = zeros(Int32, length(shifts), n, n)
    # Each column has a private dictionary. Merge in serial traversal order
    # so the same moment is assigned the same ID at every thread count.
    function column(j, index)
        for (r, shift) in enumerate(shifts)
            translated = transform(reps[j], L, shift)
            for i in 1:j
                word, phase = QMBCertify.reduce!([reps[i]; translated]; L=L, lattice="square")
                iszero(phase) && continue
                sign = phase * im^mod(length(reps[j])-length(reps[i]), 4)
                @assert isreal(sign)
                id = get!(index, word, length(index)+1)
                terms[r,i,j] = Int32(real(sign))*id
                back = 1 + mod(-shift[1], L)*L + mod(-shift[2], L)
                terms[back,j,i] = terms[r,i,j]
            end
        end
        return index
    end
    width = clamp(workers, 1, Threads.nthreads())
    for start in 1:width:n
        batch = start:min(n,start+width-1)
        if width == 1
            column(start, ids)
        else
            localids = Vector{Dict{Word,Int32}}(undef,length(batch))
            Threads.@threads for t in eachindex(batch)
                localids[t] = column(batch[t], Dict{Word,Int32}())
            end
            for (j, index) in zip(batch, localids)
                mapping = zeros(Int32, length(index))
                ordered = Vector{Word}(undef, length(index))
                for (w,k) in index
                    ordered[k] = w
                end
                for (k,w) in enumerate(ordered)
                    mapping[k] = get!(ids, w, length(ids)+1)
                end
                for i in 1:j, (r,shift) in enumerate(shifts)
                    v = terms[r,i,j]
                    iszero(v) && continue
                    terms[r,i,j] = sign(v)*mapping[abs(v)]
                    if i != j
                        back = 1 + mod(-shift[1], L)*L + mod(-shift[2], L)
                        terms[back,j,i] = terms[r,i,j]
                    end
                end
            end
        end
        if div(last(batch),20) > div(start-1,20) || last(batch)==n
            SolverLog.line("Relative products: $(last(batch))/$n, moments=$(length(ids)), workers=$width")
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

function region_points(name)
    rectangle(h,w) = [(x,y) for x in 1:h for y in 1:w]
    name == "2x2" && return rectangle(2,2)
    name == "2x3" && return rectangle(2,3)
    name == "2x4" && return rectangle(2,4)
    name == "corner" && return filter(p -> p != (1,3) && p != (3,1), rectangle(3,3))
    name == "notch" && return filter(!=((1,3)), rectangle(3,3))
    name == "disjoint" && return vcat(rectangle(2,2), [(x+2,y+2) for (x,y) in rectangle(2,2)])
    name == "3x3" && return rectangle(3,3)
    error("Unknown region $name")
end

function corner_blocks(L, ids, name="corner")
    # 2^k rho_R for k sites. Pauli strings with
    # even X,Y,Z counts preserve Z parity and have real matrix elements.
    sites = [slabel(x,y; L=L) for (x,y) in region_points(name)]
    k = length(sites)
    n = 1 << (k-1)
    @assert allunique(sites)
    positions = [Int32[], Int32[]]
    columns = [Int32[], Int32[]]
    values = [Float64[], Float64[]]
    for axes in Iterators.product(ntuple(_ -> 0:3, k)...)
        any(a -> isodd(count(==(a), axes)), 1:3) && continue
        word = UInt16[3*(sites[i]-1)+a for (i,a) in enumerate(axes) if a != 0]
        reduced, sign = QMBCertify.reduce!(word; L=L, lattice="square")
        @assert sign == 1
        col = get!(ids, reduced, length(ids)+1)
        flip = sum(1 << (i-1) for (i,a) in enumerate(axes) if a in (1,2); init=0)
        phase = sum(1 << (i-1) for (i,a) in enumerate(axes) if a in (2,3); init=0)
        for src in 0:2n-1
            dst = src ⊻ flip
            dst < src && continue
            p = 1 + isodd(count_ones(src))
            push!(positions[p], 1 + (dst >> 1) + n*(src >> 1))
            push!(columns[p], col)
            push!(values[p], (-1)^(count_ones(src & phase) + count(==(2), axes)÷2))
        end
    end
    return [dropzeros!(sparse(positions[p], columns[p], values[p], n^2, length(ids))) for p in 1:2]
end

# Save a sum of squares in the *original* Pauli coordinates. The verifier
# treats these rounded factors as arbitrary integers, not as exact eigenvectors.
function export_witness(path, L, sectors, corner, read_gram; region=corner ? "corner" : "baseline", su2_local=false)
    function encode(p)
        x, y = QMBCertify.location(cld(Int(p), 3)) .- 1
        return 3*(x*L+y) + mod(Int(p)-1, 3)
    end
    scale = 1 << 46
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
    su2_local && (data["su2_local"] = true)
    if region != "baseline"
        n = 1 << (length(region_points(region))-1)
        data["region"] = region
        data["rdm"] = [quantize(gram_root(id+p, n)) for p in 1:2]
    end
    open(io -> TOML.print(io, data), path, "w")
end

function prepare(L, degree, supp; extra=true, basis="standard", corner=false, J2=0.5, region=corner ? "corner" : "baseline",
                 ids=Dict{Word,Int32}(Word() => 1))
    # The three nontrivial sign sectors differ only by cyclic axis relabeling.
    sectors = map(0:1) do label
        words = global_basis(L, degree, label; extra, basis)
        o = orbits(words, L)
        SolverLog.line("Sector $label: $(length(words)) rows, $(length(o.reps)) translation orbits")
        flush(stdout)
        (o, products(o, L, ids))
    end
    rdms = region == "baseline" ? () : corner_blocks(L, ids, region)
    rhs = zeros(length(ids)-1)
    rhs[ids[supp[1]]-1] = 1.5
    rhs[ids[supp[2]]-1] = 1.5 * J2
    return sectors, rdms, rhs
end

function foreach_block(emit, L, sectors, rdms, moments)
    sizes = Int[]
    waves = [(x,y) for x in 0:L÷2 for y in 0:x]
    # Bound the number of concurrent sparse assemblies independently of CPU count.
    width = clamp(parse(Int, get(ENV,"SDP_BLOCK_WORKERS","2")),1,Threads.nthreads())
    for (o, terms) in sectors, batch in Iterators.partition(waves,width)
        blocks = Vector{Tuple{Int,SparseMatrixCSC{Float64,Int}}}(undef,length(batch))
        Threads.@threads for i in eachindex(batch)
            blocks[i] = coefficients(o, terms, L, batch[i], moments)
        end
        for ((x,y),(n,block)) in zip(batch,blocks)
            push!(sizes, n)
            emit(length(sizes), n, block)
            SolverLog.line("Block $(length(sizes)): k=($x,$y) n=$n nnz=$(nnz(block))")
            flush(stdout)
        end
    end
    for block in rdms
        n = isqrt(size(block, 1))
        push!(sizes, n)
        emit(length(sizes), n, block)
    end
    return sizes
end

function solve(L, degree, supp; before_solve, extra=true, corner=false, J2=0.5, witness=nothing)
    witness !== nothing && J2 != 0.5 && error("Witness requires J2=0.5")
    sectors, rdms, rhs = prepare(L, degree, supp; extra, corner, J2)
    # For M(y)=M0+sum(y_j Mj), the SOS dual is max -<M0,Z>
    # subject to <Mj,Z>=c_j and Z >= 0. MOSEK minimizes <M0,Z> here.
    return maketask() do task
        putstreamfunc(task, MSK_STREAM_LOG, SolverLog.stream())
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
        optimal = status == MSK_SOL_STA_OPTIMAL && all(isfinite, info)
        state = Mosek.tostr(status)
        SolverLog.line("Termination=$termination, solution=$state, optimal=$optimal, numerical=$(-info[1])")
        SolverLog.objectives(info; fourier=true)
        witness === nothing && !optimal && error("MOSEK returned $termination, $state")
        witness === nothing || export_witness(witness, L, sectors, corner,
            (id, n) -> getbarxj(task, MSK_SOL_ITR, id))
        Dict("return_code" => termination, "status" => state, "optimal" => optimal,
             "normal_termination" => code == MSK_RES_OK, "primal" => info[1], "dual" => info[7],
             "numerical_spin_per_site" => -info[1], "moment_primal" => -info[7],
             "gap" => info[1]-info[7], "sos_violation" => maximum(info[2:6]),
             "moment_violation" => maximum(info[8:end]), "blocks" => sizes,
             "moments" => length(rhs))
    end
end

end
