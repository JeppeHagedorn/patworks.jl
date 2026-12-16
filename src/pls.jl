"""
    PLSModel

Result of [`pls`](@ref), fitted with SIMPLS.

- `scores`: `n × A` orthonormal X-scores `T`
- `loadings`: `p × A` X-loadings `P`
- `weights`: `p × A` weights `R`, so that `T = X₀ R` for preprocessed `X₀`
- `yloadings`: `m × A` Y-loadings `Q`
- `xexplained`, `yexplained`: fraction of X and Y variance captured per component
- `xmean`, `xscale`, `ymean`: preprocessing parameters
- `ncomp`: number of components `A`

Use [`predict`](@ref), [`coef`](@ref) and [`intercept`](@ref) with any number of
components up to `ncomp`; the model does not need refitting.
"""
struct PLSModel
    scores::Matrix{Float64}
    loadings::Matrix{Float64}
    weights::Matrix{Float64}
    yloadings::Matrix{Float64}
    xexplained::Vector{Float64}
    yexplained::Vector{Float64}
    xmean::Vector{Float64}
    xscale::Vector{Float64}
    ymean::Vector{Float64}
    ncomp::Int
    vectory::Bool   # fitted with a vector y: return vectors rather than one-column matrices
end

function Base.show(io::IO, m::PLSModel)
    print(io, "PLSModel: $(size(m.scores, 1)) samples × $(size(m.loadings, 1)) variables, ",
          "$(size(m.yloadings, 1)) response(s), $(m.ncomp) components, ",
          "$(round(100 * sum(m.yexplained); digits=2)) % Y variance explained")
end

"""
    pls(X, Y; ncomp, center=true, scale=false)

Partial least squares regression of `Y` (vector or matrix) on `X` (samples in
rows) using SIMPLS (de Jong, 1993), the algorithm behind MATLAB's `plsregress`.
For a single response it gives the same model as NIPALS PLS1.

`center` mean-centres `X` and `Y`; `scale=true` additionally autoscales the
columns of `X`.
"""
function pls(X::AbstractMatrix{<:Real}, Y::AbstractVecOrMat{<:Real};
             ncomp::Integer, center::Bool=true, scale::Bool=false)
    n, p = size(X)
    size(Y, 1) == n || throw(DimensionMismatch("X has $n rows but Y has $(size(Y, 1))"))
    amax = maxcomponents(n, p, center)
    1 <= ncomp <= amax || throw(ArgumentError("ncomp must be between 1 and $amax, got $ncomp"))

    Ym = reshape(Y, n, :)
    m = size(Ym, 2)
    μx, σx = colstats(X; center, scale)
    μy = center ? vec(mean(Ym; dims=1)) : zeros(m)
    X0 = standardize(X, μx, σx)
    Y0 = Ym .- μy'

    T = zeros(n, ncomp)
    P = zeros(p, ncomp)
    R = zeros(p, ncomp)
    Q = zeros(m, ncomp)
    V = zeros(p, ncomp)          # orthonormal basis of the loadings, used for deflation

    S = X0' * Y0                 # cross-product matrix, deflated once per component
    snorm = norm(S)
    for a in 1:ncomp
        r = m == 1 ? S[:, 1] : S * eigen(Symmetric(S' * S)).vectors[:, end]
        t = X0 * r
        tnorm = norm(t)
        norm(r) > 1e-12 * snorm && tnorm > 0 || throw(ArgumentError(
            "no X–Y covariance left to extract at component $a" *
            (a == 1 ? "; is Y constant?" : "; use fewer than $a components")))
        t ./= tnorm
        r ./= tnorm

        pa = X0' * t
        v = copy(pa)
        if a > 1
            Vprev = view(V, :, 1:a-1)
            v .-= Vprev * (Vprev' * v)
            v .-= Vprev * (Vprev' * v)   # repeated for numerical orthogonality
        end
        v ./= norm(v)
        S .-= v * (v' * S)

        T[:, a] = t
        P[:, a] = pa
        R[:, a] = r
        Q[:, a] = Y0' * t
        V[:, a] = v
    end

    xexplained = vec(sum(abs2, P; dims=1)) ./ sum(abs2, X0)
    yexplained = vec(sum(abs2, Q; dims=1)) ./ sum(abs2, Y0)
    return PLSModel(T, P, R, Q, xexplained, yexplained, μx, σx, μy, ncomp, Y isa AbstractVector)
end

function checkncomp(m::PLSModel, ncomp::Integer)
    1 <= ncomp <= m.ncomp || throw(ArgumentError("ncomp must be between 1 and $(m.ncomp), got $ncomp"))
    return ncomp
end

project(m::PLSModel, Xnew::AbstractMatrix{<:Real}) = standardize(Xnew, m.xmean, m.xscale) * m.weights

"""
    coef(model::PLSModel; ncomp=model.ncomp)

Regression coefficients in the units of the original `X`, for a model using the
first `ncomp` components. `ŷ = intercept .+ X * coef`.
"""
function coef(m::PLSModel; ncomp::Integer=m.ncomp)
    a = checkncomp(m, ncomp)
    B = (view(m.weights, :, 1:a) * view(m.yloadings, :, 1:a)') ./ m.xscale
    return m.vectory ? vec(B) : B
end

"""
    intercept(model::PLSModel; ncomp=model.ncomp)

Intercept belonging to [`coef`](@ref) with the same `ncomp`.
"""
function intercept(m::PLSModel; ncomp::Integer=m.ncomp)
    b0 = m.ymean .- reshape(coef(m; ncomp), length(m.xmean), :)' * m.xmean
    return m.vectory ? only(b0) : b0
end

"""
    predict(model::PLSModel, Xnew; ncomp=model.ncomp)

Predict the response for new samples using the first `ncomp` components.
"""
function predict(m::PLSModel, Xnew::AbstractMatrix{<:Real}; ncomp::Integer=m.ncomp)
    a = checkncomp(m, ncomp)
    Yhat = view(project(m, Xnew), :, 1:a) * view(m.yloadings, :, 1:a)' .+ m.ymean'
    return m.vectory ? vec(Yhat) : Yhat
end

# Predictions for every model size 1:ncomp at once, as an n × m × ncomp array. One
# fit serves all model sizes, which is what makes cross-validation cheap.
function predictpath(m::PLSModel, Xnew::AbstractMatrix{<:Real})
    Tnew = project(m, Xnew)
    Yhat = Array{Float64}(undef, size(Xnew, 1), length(m.ymean), m.ncomp)
    acc = repeat(m.ymean', size(Xnew, 1))
    for a in 1:m.ncomp
        acc .+= view(Tnew, :, a) * view(m.yloadings, :, a)'
        Yhat[:, :, a] = acc
    end
    return Yhat
end
