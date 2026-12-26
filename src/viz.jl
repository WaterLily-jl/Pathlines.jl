"""
    _pathlines_setup(sim; N, life, mem, bgcolor, fadetau, colormap, colorrange,
                          figsize, resolution, K, linewidth, sym, azimuth, elevation, kwargs...)

Called by `WaterLilyMakieExt.viz!` when Pathlines is loaded. Returns `(fig, ax, update_fn)`, where
`update_fn(sim)` advances the particles and draws their pathlines, mirrored by `sym` as `viz!` mirrors its arrays.
"""
function _pathlines_setup(sim;
        N=10_000, life=UInt(255), mem=Base.typename(typeof(sim.flow.σ)).wrapper,
        bgcolor=:black, fadetau=0.2,
        colormap=:plasma, colorrange=(0, 3),
        figsize=nothing, resolution=nothing, K=32, linewidth=1,
        sym=nothing, azimuth=1.275π, elevation=π/8,
        kwargs...)   # absorb viz! kwargs irrelevant to pathlines

    σ = sim.flow.σ
    n = size(inside(σ))
    sym = something(sym, map(zero, n))
    m = mirror_size(n, sym)
    images = [x -> mirror(x, n, f) for f in flips(sym)]

    p  = Particles(N, σ; mem, life)
    pos  = Array(p.position)
    pos⁰ = Array(p.position⁰)

    fig, ax, draw = length(n) == 2 ?
        canvas_figure(m, images; bgcolor, fadetau, colormap, colorrange, figsize, resolution) :
        trails_figure(m, images, N; bgcolor, fadetau, colormap, colorrange, figsize, K, linewidth, azimuth, elevation)

    function update_fn(sim)
        # Particles.update! moves over the last step, Δt⁰: skip if sim hasn't stepped yet
        sim.clock.it < 1 && return
        update!(p, sim)
        copyto!(pos, p.position)
        copyto!(pos⁰, p.position⁰)
        draw(pos, pos⁰, sim)
    end

    return fig, ax, update_fn
end

function canvas_figure(m, images; bgcolor, fadetau, colormap, colorrange, figsize, resolution)
    pc  = PathlineCanvas(m...; bgcolor, fadetau, colormap, colorrange, figsize, resolution)
    fig = Makie.Figure(size=pc.figsize)
    ax  = Makie.Axis(fig[1, 1]; autolimitaspect=1, limits=(1, m[1], 1, m[2]))
    Makie.hidedecorations!(ax)
    canvas = Makie.Observable(pc.canvas)
    Makie.image!(ax, (1, m[1]), (1, m[2]), canvas)
    function draw(pos, pos⁰, sim)
        dt = Float32(sim.clock.Δt⁰)
        fade!(pc, dt*sim.U/sim.L)
        for image in images
            draw!(pc, image.(pos), image.(pos⁰), dt)
        end
        Makie.notify(canvas)
    end
    return fig, ax, draw
end

function trails_figure(m, images, N; bgcolor, fadetau, colormap, colorrange, figsize, K, linewidth, azimuth, elevation)
    pt  = PathlineTrails(N, length(images); K, fadetau, colormap, colorrange)
    fig = Makie.Figure(size=something(figsize, (1200, 1200)), backgroundcolor=bgcolor)
    ax  = Makie.Axis3(fig[1, 1]; aspect=:data, limits=(0, m[1], 0, m[2], 0, m[3]), azimuth, elevation)
    Makie.hidedecorations!(ax); Makie.hidespines!(ax)
    plt = Makie.linesegments!(ax, copy(pt.points); color=copy(pt.colors), linewidth, transparency=true)
    function draw(pos, pos⁰, sim)
        draw!(pt, pos, pos⁰, Float32(sim.clock.Δt⁰), Float32(sim_time(sim))) || return
        trace!(pt, images)
        Makie.update!(plt, copy(pt.points); color=copy(pt.colors))
    end
    return fig, ax, draw
end

mirror_size(n, sym) = ntuple(i -> sym[i] == 0 ? n[i] : 2n[i], length(n))
flips(sym) = Iterators.product((s == 0 ? 0 : (1, -1) for s in sym)...)
mirror(x, n, f) = typeof(x)(ntuple(i -> f[i] == 0 ? x[i] : n[i] + f[i]*x[i], length(x)))
