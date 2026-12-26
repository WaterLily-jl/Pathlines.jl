"""
    _pathlines_setup(sim; N, life, mem, bgcolor, fadetau, colormap, colorrange,
                          figsize, resolution, linewidth, sym, azimuth, elevation, kwargs...)

Called by `WaterLilyMakieExt.viz!` when Pathlines is loaded. Returns `(fig, ax, update_fn)`, where
`update_fn(sim)` advances the particles and draws their pathlines, mirrored by `sym` as `viz!` mirrors its arrays.
"""
function _pathlines_setup(sim;
        N=10_000, life=UInt(255), mem=Array,
        bgcolor=:black, fadetau=0.2,
        colormap=:plasma, colorrange=(0, 3),
        figsize=nothing, resolution=nothing, linewidth=1,
        sym=nothing, azimuth=1.275π, elevation=π/8,
        kwargs...)   # absorb viz! kwargs irrelevant to pathlines

    σ = sim.flow.σ
    n = size(inside(σ))
    sym = something(sym, map(zero, n))
    m = mirror_size(n, sym)

    p  = Particles(N, σ; mem, life)
    pos  = Array(p.position)
    pos⁰ = Array(p.position⁰)

    fig, ax, pc, show = length(n) == 2 ?
        canvas_figure(m; bgcolor, fadetau, colormap, colorrange, figsize, resolution) :
        trails_figure(m; bgcolor, fadetau, colormap, colorrange, figsize, linewidth, azimuth, elevation)

    function update_fn(sim)
        # Particles.update! moves over the last step, Δt⁰: skip if sim hasn't stepped yet
        sim.clock.it < 1 && return
        update!(p, sim)
        copyto!(pos, p.position)
        copyto!(pos⁰, p.position⁰)
        dt = Float32(sim.clock.Δt⁰)
        fade!(pc, dt*sim.U/sim.L)
        for f in flips(sym)
            draw!(pc, mirror.(pos, Ref(n), Ref(f)), mirror.(pos⁰, Ref(n), Ref(f)), dt)
        end
        show()
    end

    return fig, ax, update_fn
end

function canvas_figure(m; bgcolor, fadetau, colormap, colorrange, figsize, resolution)
    pc  = PathlineCanvas(m...; bgcolor, fadetau, colormap, colorrange, figsize, resolution)
    fig = Makie.Figure(size=pc.figsize)
    ax  = Makie.Axis(fig[1, 1]; autolimitaspect=1, limits=(1, m[1], 1, m[2]))
    Makie.hidedecorations!(ax)
    canvas = Makie.Observable(pc.canvas)
    Makie.image!(ax, (1, m[1]), (1, m[2]), canvas)
    return fig, ax, pc, () -> Makie.notify(canvas)
end

function trails_figure(m; bgcolor, fadetau, colormap, colorrange, figsize, linewidth, azimuth, elevation)
    pt  = PathlineTrails(; fadetau, colormap, colorrange)
    fig = Makie.Figure(size=something(figsize, (1200, 1200)), backgroundcolor=bgcolor)
    ax  = Makie.Axis3(fig[1, 1]; aspect=:data, limits=(0, m[1], 0, m[2], 0, m[3]), azimuth, elevation)
    Makie.hidedecorations!(ax); Makie.hidespines!(ax)
    plt = Makie.linesegments!(ax, Makie.Point3f[]; color=Makie.RGBAf[], linewidth, transparency=true)
    return fig, ax, pt, () -> Makie.update!(plt, copy(pt.points); color=copy(pt.colors))
end

mirror_size(n, sym) = ntuple(i -> sym[i] == 0 ? n[i] : 2n[i], length(n))
flips(sym) = Iterators.product((s == 0 ? 0 : (1, -1) for s in sym)...)
mirror(x, n, f) = typeof(x)(ntuple(i -> f[i] == 0 ? x[i] : n[i] + f[i]*x[i], length(x)))
