"""
    PathlineTrails(; fadetau=0.2, colormap=:plasma, colorrange=(0, 3))

3D counterpart of `PathlineCanvas`: fading pathline segments, plotted with `linesegments!(ax, pt.points; color=pt.colors)`.
"""
struct PathlineTrails{C}
    points::Vector{Makie.Point3f}
    colors::Vector{Makie.RGBAf}
    fade::Float32
    cmap::C
    clo::Float32
    chi::Float32
end
PathlineTrails(; fadetau=0.2, colormap=:plasma, colorrange=(0, 3)) =
    PathlineTrails(Makie.Point3f[], Makie.RGBAf[], Float32(fadetau), Makie.resample_cmap(colormap, 256), Float32.(colorrange)...)

function fade!(pt::PathlineTrails, dt=1f0)
    w = exp(-Float32(dt/pt.fade))
    map!(c -> Makie.RGBAf(c.r, c.g, c.b, w*c.alpha), pt.colors, pt.colors)
    n = count(c -> c.alpha < 1/255f0, pt.colors)
    deleteat!(pt.points, 1:n); deleteat!(pt.colors, 1:n)
end

function draw!(pt::PathlineTrails, pos, pos⁰, dt::Float32)
    for (p, p⁰) in zip(pos, pos⁰)
        p == p⁰ && continue
        c = _speed_color(pt.cmap, pt.clo, pt.chi, √sum(abs2, p - p⁰)/dt)
        push!(pt.points, Makie.Point3f(p⁰), Makie.Point3f(p))
        push!(pt.colors, c, c)
    end
end
