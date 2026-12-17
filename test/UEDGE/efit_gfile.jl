# Minimal EFIT g-file (G-EQDSK) reader: scalars, q profile, boundary and limiter.
# psin is the uniform normalized-flux grid that the 1D profiles (qpsi etc.) use.
function read_gfile(path)
    lines = readlines(path)
    hdr = split(lines[1]); nw, nh = parse(Int, hdr[end-1]), parse(Int, hdr[end])
    nums = Float64[]
    for l in lines[2:end]
        for m in eachmatch(r"[-+]?\d*\.\d+[Ee][-+]\d+", l); push!(nums, parse(Float64, m.match)); end
    end
    # integers line (nbbbs limitr) is not float-formatted: find it by position
    k = 20
    take(n) = (v = nums[k+1:k+n]; k += n; v)
    rdim, zdim, rcentr, rleft, zmid, rmaxis, zmaxis, simag, sibry, bcentr = nums[1:10]
    fpol = take(nw); pres = take(nw); ffp = take(nw); pp = take(nw); psirz = take(nw*nh); qpsi = take(nw)
    # nbbbs/limitr line
    il = findfirst(l -> occursin(r"^\s*\d+\s+\d+\s*$", l), lines[2:end]) + 1
    nb, nl = parse.(Int, split(lines[il]))
    tail = Float64[]
    for l in lines[il+1:end], m in eachmatch(r"[-+]?\d*\.\d+[Ee][-+]\d+", l); push!(tail, parse(Float64, m.match)); end
    bbbs = reshape(tail[1:2nb], 2, nb); lim = reshape(tail[2nb+1:2nb+2nl], 2, nl)
    psin = range(0, 1, length=nw)
    return (; nw, nh, rcentr, rmaxis, zmaxis, bcentr, qpsi, psin, rbbbs=bbbs[1,:], zbbbs=bbbs[2,:], rlim=lim[1,:], zlim=lim[2,:])
end
