# Check the reduced cones against the full Pauli matrix without invoking a solver.
using LinearAlgebra, QMBCertify, Random, Test

include("spin_project.jl")
using .Fourier: Word, orbits, products, coefficients

@testset "Periodic pair cutoffs" begin
    for shape in ("manhattan3", "square5", "manhattan5"), (suffix, triples) in (("", 16200), ("-paths", 54000))
        basis = shape * suffix
        counts = zeros(Int,4)
        for label in 0:1
            rows = Fourier.global_basis(10,3,label; basis)
            for w in rows
                counts[1+length(w)] += 1+2label
            end
            pairs = Set(Tuple(sort([QMBCertify.location(cld(Int(i),3)) for i in w])) for w in rows if length(w)==2)
            @test length(pairs) == (shape == "manhattan5" ? 2900 : 1200)
            @test ((1,1),(3,10)) in pairs
            @test (((1,1),(1,8)) in pairs) == (shape != "square5")
            @test (((1,1),(3,3)) in pairs) == (shape != "manhattan3")
            @test (((1,1),(4,3)) in pairs) == (shape == "manhattan5")
            @test (((1,1),(1,6)) in pairs) == (shape == "manhattan5")
            @test (((1,1),(6,1)) in pairs) == (shape == "manhattan5")
            @test ((1,1),(6,2)) ∉ pairs
            orbits(rows,10)
        end
        @test counts == [1,300,(shape == "manhattan5" ? 26100 : 10800),triples]
    end
end

@testset "Interaction graph and selected row orbits" begin
    for (L, basis, count) in [(4,"interaction",625), (10,"interaction",3901),
                              (10,"interaction:0,3,31:0,4,32:0,3,6",11701)]
        total = 0
        for label in 0:1
            rows = Fourier.global_basis(L,3,label; basis)
            @test length(unique(sort.(rows))) == length(rows)
            orbits(rows,L)
            total += (1+2label)*length(rows)
        end
        @test total == count
    end
end

@testset "All pairs and connected triples on the 10x10 torus" begin
    counts = zeros(Int,5)
    for label in 0:1
        rows = Fourier.global_basis(10,3,label; basis="oit-connected")
        old = sort!.(Fourier.global_basis(10,3,label; basis="oit"))
        @test rows[1:length(old)] == old
        @test length(Set(rows)) == length(rows)
        for w in rows
            counts[length(w)+1] += 1+2label
        end
        o = orbits(rows,10)
        terms = rotations(o,10)
        for k in ((0,0),(1,0),(1,1))
            q = reduce(hcat,project(o,terms,10,k,label))
            @test q'*q ≈ I atol=1e-10
        end
    end
    @test counts == [1,300,4950*9,2000*27,700*81]
end

@testset "Matched diagonal triples and quadruples" begin
    total = 0
    for label in 0:1
        rows(b) = Fourier.global_basis(10,3,label; basis=b)
        a, b, c, d = rows.(("standard","diagonal","diag3","diag34"))
        @test d == vcat(c, b[length(a)+1:end])
        @test c[1:length(a)] == a
        @test length(Set(sort.(d))) == length(d)
        orbits(d,10)
        total += (1+2label)*(length(c)-length(a))
    end
    @test total == 5400
end

@testset "D4 orbits of four-site supports" begin
    counts = Dict("plaquette"=>1, "line4"=>2, "tee"=>4, "zigzag"=>4, "ell"=>8,
                  "diagonal"=>2, "diamond"=>1, "diagbend"=>8, "parallel"=>2,
                  "diagpair"=>2, "mixed"=>8, "oi"=>3, "ot"=>5, "it"=>6, "oit"=>7,
                  "oil"=>11, "otl"=>13, "itl"=>14, "oitl"=>15, "all5"=>19)
    @test length(Set(Iterators.flatten(Fourier.four_shapes(b) for b in keys(Fourier.FOUR_SITES)))) == 42
    for (basis, count) in counts
        @test length(Fourier.four_shapes(basis)) == count
        total = 0
        assignments = Dict{NTuple{4,Int},Set{NTuple{4,Int}}}()
        for label in 0:1
            words = Fourier.global_basis(10,3,label; basis)
            # Recover the two omitted sign sectors by cyclic axis relabeling.
            for w in words
                length(w) == 4 || continue
                v = sort(Int.(w) .- 1)
                axes = get!(assignments, Tuple(v .÷ 3)) do
                    Set{NTuple{4,Int}}()
                end
                for shift in 0:2label
                    push!(axes, Tuple(mod.(v .+ shift,3)))
                end
            end
            o = orbits(words,10) # checks closure under translations and D4
            @test length(Set(sort.(words))) == length(words)
            @test all(length(s)==1 for (w,s) in zip(o.reps,o.stabilizers) if !isempty(w))
            total += (label == 0 ? 1 : 3)*length(words)
            if haskey(Fourier.FOUR_COMBINATIONS, basis)
                combined = Set(sort.(words))
                parts = Fourier.FOUR_COMBINATIONS[basis]
                for part in parts
                    @test issubset(Set(sort.(Fourier.global_basis(10,3,label;basis=part))),combined)
                end
            end
        end
        @test total == 38101+8100count
        @test length(assignments) == 100count
        @test all(length(a) == 81 for a in values(assignments))
    end
end

@testset "L=10 global operator-spin sectors" begin
    for (basis, count) in [("plaquette",46201), ("line4",54301), ("radius4",52501)]
        total = 0
        for label in 0:1
            words = Fourier.global_basis(10,3,label; basis)
            @test length(Set(sort.(words))) == length(words)
            @test issubset(Set(sort.(Fourier.global_basis(10,3,label))),Set(sort.(words)))
            total += (label == 0 ? 1 : 3)*length(words)
            o = orbits(words,10)
            terms = rotations(o,10)
            for k in ((0,0),(3,1))
                q = reduce(hcat,project(o,terms,10,k,label))
                @test q'*q ≈ I atol=1e-10
            end
        end
        @test total == count
    end
end

function direct_matrix(words, L, ids, moments)
    matrix = zeros(ComplexF64, length(words), length(words))
    for j in eachindex(words), i in 1:j
        word, sign = QMBCertify.reduce!([words[i]; words[j]]; L=L, lattice="square")
        if !iszero(sign)
            matrix[i,j] = sign * moments[ids[word]]
        end
    end
    return Hermitian(matrix, :U)
end

function spectrum(o, terms, L, k, moments)
    n, block = coefficients(o, terms, L, k, length(moments))
    return eigvals(Symmetric(reshape(block * moments, n, n), :L))
end

BLAS.set_num_threads(1)
@testset "Full versus momentum-space moments" begin
    L = 4
    rng = MersenneTwister(2347)
    for label in 0:1
        basis = QMBCertify.split_basis(L, 2, label; lattice="square", extra=true)
        words = unique(sort.(basis))
        o = orbits(words, L)
        ids = Dict{Word,Int32}(Word() => 1)
        terms = products(o, L, ids)
        moments = randn(rng, length(ids))
        moments[1] = 1
        direct = eigvals(direct_matrix(words, L, ids, moments))
        combined = Float64[]
        for x in 0:L-1, y in 0:L-1
            values = spectrum(o, terms, L, (x,y), moments)
            a, b = min(x,L-x), min(y,L-y)
            @test values ≈ spectrum(o, terms, L, (max(a,b), min(a,b)), moments) atol=1e-10
            append!(combined, values)
        end
        @test length(combined) == length(words)
        @test sort(combined) ≈ direct atol=1e-9
    end
end

@testset "Upstream GSB: distinct arrays versus commuting Pauli words" begin
    for (L, expected) in ((4,360), (6,1134), (8,0), (10,0))
        raw = vcat([QMBCertify.split_basis(L, L == 10 ? 3 : 4, label;
                    lattice="square", extra=true) for label in 0:3]...)
        @test allunique(raw)
        @test all(w -> allunique(cld.(w,3)), raw)
        canonical = sort.(raw)
        @test length(raw) - length(unique(canonical)) == expected
        @test allunique(filter(w -> length(w) != 2, canonical))
    end
end

@testset "Wang IV D/E: support and all axis assignments" begin
    for L in (6, 8, 10)
        # Build the paper's shapes in Cartesian coordinates, without the
        # upstream site-numbering or the Fourier orbit implementation.
        supports = Set{Vector{Int}}([Int[]])
        for x in 0:L-1, y in 0:L-1
            site(a,b) = mod(x+a,L)*L + mod(y+b,L)
            i = site(0,0)
            push!(supports, [i])
            for a in -3:3, b in -3:3
                (a,b) == (0,0) || push!(supports, sort([i,site(a,b)]))
            end
            for a in (-1,1), b in (-1,1)
                push!(supports, sort([i,site(a,0),site(0,b)]))
            end
            push!(supports, sort([i,site(1,0),site(-1,0)]), sort([i,site(0,1),site(0,-1)]))
            L == 10 || push!(supports, sort([i,site(1,0),site(0,1),site(1,1)]))
        end
        words = Set{Word}()
        counts = Dict{Vector{Int},Int}()
        for label in 0:3
            for word in QMBCertify.split_basis(L, L == 10 ? 3 : 4, label; lattice="square", extra=true)
                key = sort(word)
                key in words && continue
                push!(words, key)
                sites = Int[]
                for p in key
                    x,y = QMBCertify.location(cld(Int(p),3))
                    push!(sites, (x-1)*L+y-1)
                end
                sort!(sites)
                counts[sites] = get(counts, sites, 0) + 1
            end
        end
        @test Set(keys(counts)) == supports
        @test all(n == 3^length(s) for (s,n) in counts)
        println("L=$L: $(length(supports)) supports, $(length(words)) distinct Pauli words")
    end
end

@testset "Wang sector equivalences" begin
    for L in (4,6,8,10)
        degree = L == 10 ? 3 : 4
        sector(i) = QMBCertify.split_basis(L, degree, i; lattice="square", extra=true)
        for label in (2,3)
            rotate(p) = UInt16(3*div(p-1,3) + mod1(p+label-1,3))
            @test Set(sort(rotate.(w)) for w in sector(1)) == Set(sort.(sector(label)))
        end
    end
end

@testset "Local positivity $name" for name in ("2x2","2x3","corner","disjoint","2x4","notch","3x3")
    # Axis-averaged ferromagnetic product states, mixed over opposite signs.
    # Only same-axis strings of even length survive, with expectation 1/3.
    ids = Dict{Word,Int32}(Word() => 1)
    blocks = Fourier.corner_blocks(6, ids, name)
    k = length(Fourier.region_points(name))
    n = 1 << (k-1)
    y = zeros(length(ids))
    for (word, col) in ids
        y[col] = isempty(word) ? 1 : all(p -> p % 3 == first(word) % 3, word) ? 1/3 : 0
    end
    projected = [Symmetric(reshape(block * y, n, n), :L) / (2n) for block in blocks]
    rho = zeros(ComplexF64, 2n, 2n)
    for v in ([1,0], [0,1], [1,1], [1,-1], [1,im], [1,-im])
        state = foldl(kron, fill(normalize(v), k))
        rho += state * state' / 6
    end
    for p in 0:1
        states = [i+1 for i in 0:2n-1 if count_ones(i) % 2 == p]
        @test projected[p+1] ≈ rho[states,states] atol=1e-12
    end
end

if ARGS == ["--full"]
    @testset "L=$L: all momenta versus the real wedge" for L in (6, 8)
        # Independently evaluate complex Fourier sums of a generic moment
        # assignment. No real-basis transformation or spatial folding here.
        rng = MersenneTwister(L)
        for label in 0:1
            words = QMBCertify.split_basis(L, 4, label; lattice="square", extra=true)
            o = orbits(words, L)
            ids = Dict{Word,Int32}(Word() => 1)
            terms = products(o, L, ids)
            y = randn(rng, length(ids))
            y[1] = 1
            data = map(t -> t == 0 ? 0.0 : sign(t)*y[abs(t)], terms)
            folded = Dict((x,z) => spectrum(o, terms, L, (x,z), y) for x in 0:L÷2 for z in 0:x)
            # Group identical translated words explicitly. This computes the
            # norms of the Fourier rows without using real_basis or stabilizers.
            copies = map(o.reps) do w
                groups = Dict{Word,Vector{Int}}()
                for (i, r) in enumerate(o.shifts)
                    push!(get!(groups, Fourier.transform(w, L, r), Int[]), i)
                end
                collect(values(groups))
            end
            @test sum(length, copies) == length(Set(sort.(words)))
            if L == 6 && label == 0
                @test any(g -> length(g) == L^2÷2, copies)
            end
            for k in o.shifts
                phases = [exp(2π*im*dot(k,r)/L) for r in o.shifts]
                n = length(o.reps)
                matrix = reshape(transpose(phases) * reshape(data, L^2, n*n), n, n)
                norms = [sqrt(sum(abs2(sum(phases[idx])) for idx in g))/L for g in copies]
                keep = norms .> 1e-10
                @test norm(matrix[.!keep,:]) < 1e-9
                matrix = matrix[keep,keep] ./ (norms[keep] * norms[keep]')
                @test matrix ≈ matrix' atol=1e-9
                x, z = min.(k, L .- k)
                @test eigvals(Hermitian(matrix)) ≈ folded[max(x,z),min(x,z)] atol=1e-9
            end
        end
    end
end
