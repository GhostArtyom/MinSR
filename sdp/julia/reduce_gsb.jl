"""Restrict the saved square GSB Gram blocks to a principal submatrix.

Remove empty coordinates (B), exact signed copies (C), or signed copies
verified from the L=6 translation orbits (C2). If all
coefficient matrices have A = P A[keep,keep] P', the smaller Gram variable
is P' X P; conversely any smaller PSD matrix can be padded with zeros.
"""
module ReduceGSB
using Mosek, TOML, QMBCertify

# In exact arithmetic a shift by 3 in a six-site orbit has phase (-1)^m.
# Determine this using the original Pauli words, not a floating point cutoff.
function orbit_sign(b, dim, r, c, basis)
    sector, m = divrem(b-1,6)
    half = dim ÷ 2
    @assert div(r-1,half) == div(c-1,half)
    offset(x) = 6*(mod(x-1,half)-(b==1))+1+(sector==0)
    u, w = offset(r), offset(c)
    words = basis[sector+1]
    delta = only(h for h in 0:5 if sort(words[u]) == sort(words[w+h]))
    @assert delta in (0,3)
    return delta == 0 ? 1 : (-1)^m
end

function coordinates(dim, idx, i, k, l, v, mode, bidx, basis)
    keep = falses(dim)
    pairs = Tuple{Int,Int,Float64}[]
    for z in idx
        iszero(v[z]) && continue
        keep[k[z]] = keep[l[z]] = true
        # The identity coefficient suggests candidate dependencies only.
        if mode != "B" && i[z] == 1 && k[z] != l[z] && abs(v[z]) == 1
            push!(pairs, (k[z], l[z], v[z]))
        end
    end
    empty = count(!, keep)
    maxdiff = 0.0
    if !isempty(pairs)
        rows = [Tuple{Int32,Int32,Float64}[] for _ in 1:dim]
        for z in idx
            iszero(v[z]) && continue
            push!(rows[k[z]], (i[z], l[z], v[z]))
            k[z] == l[z] || push!(rows[l[z]], (i[z], k[z], v[z]))
        end
        for (a,b,s) in pairs
            keep[a] && keep[b] || continue
            left = sort!(rows[a])
            right = sort!([(p,q,s*x) for (p,q,x) in rows[b]])
            if mode == "C2"
                @assert s == orbit_sign(bidx, dim, a, b, basis)
                @assert length(left) == length(right)
                for (x,y) in zip(left,right)
                    @assert x[1:2] == y[1:2]
                    maxdiff = max(maxdiff, abs(x[3]-y[3]))
                end
                @assert maxdiff <= 32eps(Float64)
                keep[a] = false
            elseif left == right
                keep[a] = false
            end
        end
    end
    return keep, empty, maxdiff
end

function reduce_task(src, out, mode)
    mode in ("B", "C", "C2") || error("Expected B, C or C2")
    basis = mode == "C2" ? [QMBCertify.split_basis(6,4,s; lattice="square",extra=true) for s in 0:3] : nothing
    dest = joinpath(out, "gsb.task.gz")
    ispath(out) && error("Use a new output directory")
    mkpath(out)
    maketask() do t
        readdata(t, src)
        m, nb = getnumcon(t), getnumbarvar(t)
        @assert (m,nb) == (5839,24) && getnumvar(t) == 1
        @assert getnumbarcnz(t) == getnumcone(t) == getnumacc(t) == getnumdjc(t) == getnumintvar(t) == 0
        @assert getobjsense(t) == MSK_OBJECTIVE_SENSE_MAXIMIZE
        bounds = getconboundslice(t, 1, m+1)
        @assert all(==(MSK_BK_FX), first(bounds)) && getacol(t,1) == (1,[1],[1.0])
        n,i,j,k,l,v = getbarablocktriplet(t)
        @assert issorted(j) && n == length(v)
        masks = BitVector[]
        empty = 0
        maxdiff = 0.0
        for b in 1:nb
            mask, zeros, diff = coordinates(getdimbarvarj(t,b), searchsorted(j,b), i,k,l,v, mode, b, basis)
            maxdiff = max(maxdiff, diff)
            push!(masks, mask)
            empty += zeros
        end
        removed = sum(count(!, mask) for mask in masks)
        println("$mode: empty=$empty signed=$(removed-empty) removed=$removed")
        @assert empty == 108 && removed == Dict("B"=>108,"C"=>828,"C2"=>2268)[mode]
        println("max signed coefficient difference: $maxdiff")
        maps = [cumsum(Int32.(mask)) for mask in masks]
        w = 0
        for z in 1:n
            b,r,c = j[z],k[z],l[z]
            masks[b][r] && masks[b][c] || continue
            w += 1
            i[w],j[w],k[w],l[w],v[w] = i[z],b,maps[b][r],maps[b][c],v[z]
        end
        foreach(a -> resize!(a,w), (i,j,k,l,v))
        maketask() do reduced
            appendcons(reduced,m)
            appendvars(reduced,1)
            appendbarvars(reduced,count.(masks))
            putobjsense(reduced,getobjsense(t))
            putcj(reduced,1,getcj(t,1))
            putcfix(reduced,getcfix(t))
            putvarbound(reduced,1,getvarbound(t,1)...)
            putacol(reduced,1,[1],[1.0])
            putconboundslice(reduced,1,m+1,bounds...)
            putbarablocktriplet(reduced,i,j,k,l,v)
            @assert getnumbarablocktriplets(reduced) == w
            writedata(reduced, joinpath(out,"partial-gsb.task.gz"))
        end
        open(joinpath(out,"projection.toml"),"w") do io
            TOML.print(io,Dict("source"=>abspath(src),"mode"=>mode,"empty"=>empty,
                "max_signed_difference"=>maxdiff,"signed"=>removed-empty,"retained"=>findall.(masks),"triplets"=>w))
        end
        mv(joinpath(out,"partial-gsb.task.gz"),dest)
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && reduce_task(ARGS...)
end
