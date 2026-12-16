"""
    PCAModel

Result of [`pca`](@ref).

- `scores`: `n × A` scores `T` of the calibration samples
- `loadings`: `p × A` orthonormal loadings `P`
- `eigenvalues`: variance of each score vector
- `explained`: fraction of the total variance captured by each component
- `mean`, `scale`: column centre and scale applied to `X` before decomposition
- `ncomp`: number of components `A`
"""
struct PCAModel
    scores::Matrix{Float64}
    loadings::Matrix{Float64}
    eigenvalues::Vector{Float64}
    explained::Vector{Float64}
    mean::Vector{Float64}
    scale::Vector{Float64}
    ncomp::Int
end

function Base.show(io::IO, m::PCAModel)
    pct = round(100 * sum(m.explained); digits=2)
    print(io, "PCAModel: $(size(m.scores, 1)) samples × $(size(m.loadings, 1)) variables, ",
          "$(m.ncomp) components, $pct % variance explained")
end

"""
    pca(X; ncomp, center=true, scale=false)

Principal component analysis of `X` (samples in rows) by singular value
decomposition. `scale=true` autoscales the columns to unit variance.

The sign of each component is fixed so that its largest-magnitude loading is
positive, which is also what MATLAB's `pca` does.
"""
function pca(X::AbstractMatrix{<:Real};
             ncomp::Integer=maxcomponents(size(X)..., true),
             center::Bool=true, scale::Bool=false)
    n, p = size(X)
    amax = maxcomponents(n, p, center)
    1 <= ncomp <= amax || throw(ArgumentError("ncomp must be between 1 and $amax, got $ncomp"))

    μ, σ = colstats(X; center, scale)
    X0 = standardize(X, μ, σ)
    F = svd(X0)

    P = F.V[:, 1:ncomp]
    for a in 1:ncomp
        col = view(P, :, a)
        col[argmax(abs.(col))] < 0 && (col .*= -1)
    end
    T = X0 * P

    ss = F.S .^ 2
    dof = center ? n - 1 : n
    return PCAModel(T, P, ss[1:ncomp] ./ dof, ss[1:ncomp] ./ sum(ss), μ, σ, ncomp)
end

"""
    project(model, Xnew)

Scores of new samples `Xnew` on the components of a PCA or PLS model.
"""
project(m::PCAModel, Xnew::AbstractMatrix{<:Real}) = standardize(Xnew, m.mean, m.scale) * m.loadings
