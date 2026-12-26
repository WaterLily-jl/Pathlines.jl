"""
    PathlineTrails(N, images=1; K=32, fadetau=0.2, colormap=:plasma, colorrange=(0, 3))

3D counterpart of `PathlineCanvas`: the last `K` positions of `N` particles, sampled over `3fadetau`
of flow time, so its size is fixed. Plotted with `linesegments!(ax, pt.points; color=pt.colors)`.
"""
mutable struct PathlineTrails{C}
    const x::Matrix{Makie.Point3f}
    const speed::Matrix{Float32}
    const points::Vector{Makie.Point3f}
    const colors::Vector{Makie.RGBAf}
    const fade::Float32
    const cmap::C
    const clo::Float32
    const chi::Float32
    t::Float32
    k::Int
end
function PathlineTrails(N, images=1; K=32, fadetau=0.2, colormap=:plasma, colorrange=(0, 3))
    points = fill(Makie.Point3f(NaN), 2(K-1)*N*images)
    PathlineTrails(fill(Makie.Point3f(NaN), K, N), zeros(Float32, K, N), points, fill(Makie.RGBAf(0, 0, 0, 0), length(points)),
                   Float32(fadetau), Makie.resample_cmap(colormap, 256), Float32.(colorrange)..., -Inf32, 0)
end
spacing(pt::PathlineTrails) = 3pt.fade/size(pt.x, 1)

function draw!(pt::PathlineTrails, pos, pos⁰, dt, t)
    for i in eachindex(pos)
        pos[i] == pos⁰[i] && fill!(view(pt.x, :, i), Makie.Point3f(NaN))
    end
    t < pt.t + spacing(pt) && return false
    pt.t, pt.k = t, mod1(pt.k + 1, size(pt.x, 1))
    for i in eachindex(pos)
        pt.x[pt.k, i] = Makie.Point3f(pos[i])
        pt.speed[pt.k, i] = √sum(abs2, pos[i] - pos⁰[i])/dt
    end
    return true
end

function trace!(pt::PathlineTrails, images=(identity,))
    K, N = size(pt.x)
    for (m, image) in enumerate(images), i in 1:N, j in 1:K-1
        k, l = mod1(pt.k + j, K), 2(((m-1)*N + i-1)*(K-1) + j)
        c = _speed_color(pt.cmap, pt.clo, pt.chi, pt.speed[mod1(k+1, K), i])
        pt.points[l-1], pt.points[l] = image(pt.x[k, i]), image(pt.x[mod1(k+1, K), i])
        pt.colors[l-1] = pt.colors[l] = Makie.RGBAf(c.r, c.g, c.b, exp(-3f0(K-1-j)/K))
    end
end
