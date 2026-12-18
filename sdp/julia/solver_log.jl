module SolverLog

using Dates

stamp() = Dates.format(now(), dateformat"yyyy-mm-dd HH:MM:SS,sss") * " "

function line(msg, io=stdout)
    println(io, stamp(), msg)
    flush(io)
end

function stream(io=stdout)
    start = true
    function write_chunk(msg)
        for part in eachline(IOBuffer(msg); keep=true)
            start && !isempty(strip(part)) && print(io, stamp())
            print(io, part)
            start = endswith(part, '\n')
        end
        flush(io)
        return nothing
    end
end

function objectives(info, io=stdout; fourier=false)
    p, d = info[1], info[7]
    gap = abs(p-d)
    if fourier
        line("MOSEK raw: primal=$p dual=$d abs_gap=$gap", io)
        p, d = -p, -d
    end
    line("spin/site: primal=$p dual=$d abs_gap=$gap", io)
end

end
