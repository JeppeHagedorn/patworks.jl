"""
    rmse(y, ŷ)

Root mean squared error.
"""
rmse(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real}) = sqrt(mean(abs2, yhat .- y))

"""
    bias(y, ŷ)

Mean prediction error, `mean(ŷ - y)`.
"""
bias(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real}) = mean(yhat .- y)

"""
    r2(y, ŷ)

Coefficient of determination, `1 - SSE / SST`, with `SST` taken around `mean(y)`.
It is not a squared correlation and goes negative for predictions worse than the
mean of `y`.
"""
r2(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real}) =
    1 - sum(abs2, yhat .- y) / sum(abs2, y .- mean(y))

"""
    cvsegments(n; method=:venetian, k=10, rng=Random.default_rng())

Split samples `1:n` into cross-validation segments, returned as a vector of index
vectors (the samples left out in each round).

- `:venetian`: every `k`-th sample (venetian blinds)
- `:contiguous`: `k` consecutive blocks
- `:random`: `k` random segments drawn with `rng`
- `:loo`: leave-one-out (`k` is ignored)

Systematic schemes depend on the sample order. If the data contain replicates or
batches, build the segments yourself so that related samples are left out together.
"""
function cvsegments(n::Integer; method::Symbol=:venetian, k::Integer=10,
                    rng::AbstractRNG=Random.default_rng())
    n >= 2 || throw(ArgumentError("need at least 2 samples, got $n"))
    method === :loo && return [[i] for i in 1:n]
    2 <= k <= n || throw(ArgumentError("k must be between 2 and $n, got $k"))
    if method === :venetian
        return [collect(i:k:n) for i in 1:k]
    elseif method === :contiguous
        edges = round.(Int, range(0, n; length=k + 1))
        return [collect(edges[i]+1:edges[i+1]) for i in 1:k]
    elseif method === :random
        perm = randperm(rng, n)
        return [sort(perm[i:k:n]) for i in 1:k]
    end
    throw(ArgumentError("unknown method :$method; use :venetian, :contiguous, :random or :loo"))
end

"""
    CVResult

Result of [`crossval`](@ref). With a vector `y`, the response dimension is dropped.

- `ypred`: cross-validated predictions, `n × ncomp` (or `n × m × ncomp`)
- `rmsecv`: RMSECV per number of components, length `ncomp` (or `ncomp × m`)
- `rmsecv0`: RMSECV of the zero-component model, which predicts the mean of the
  training responses
- `r2cv`: cross-validated R² (Q²) per number of components
- `bias`: mean cross-validated prediction error per number of components
- `segments`: the segments used
"""
struct CVResult
    ypred::Array{Float64}
    rmsecv::VecOrMat{Float64}
    rmsecv0::Union{Float64,Vector{Float64}}
    r2cv::VecOrMat{Float64}
    bias::VecOrMat{Float64}
    segments::Vector{Vector{Int}}
end

function Base.show(io::IO, cv::CVResult)
    print(io, "CVResult: $(size(cv.ypred, 1)) samples, $(length(cv.segments)) segments, ",
          "$(size(cv.rmsecv, 1)) components")
end

"""
    crossval(X, Y; ncomp, segments=cvsegments(size(X, 1)), center=true, scale=false)

Cross-validate a PLS model for every number of components from 1 to `ncomp`.

Each round refits the model on the retained samples, so centring and scaling
parameters never see the left-out samples. `segments` must partition `1:n`; see
[`cvsegments`](@ref).
"""
function crossval(X::AbstractMatrix{<:Real}, Y::AbstractVecOrMat{<:Real};
                  ncomp::Integer,
                  segments::AbstractVector{<:AbstractVector{<:Integer}}=cvsegments(size(X, 1)),
                  center::Bool=true, scale::Bool=false)
    n, p = size(X)
    size(Y, 1) == n || throw(DimensionMismatch("X has $n rows but Y has $(size(Y, 1))"))
    sort(reduce(vcat, segments)) == 1:n ||
        throw(ArgumentError("segments must contain every sample in 1:$n exactly once"))
    ntrain = n - maximum(length, segments)
    amax = maxcomponents(ntrain, p, center)
    1 <= ncomp <= amax || throw(ArgumentError(
        "ncomp must be between 1 and $amax (the smallest training set has $ntrain samples), got $ncomp"))

    segs = [collect(Int, seg) for seg in segments]
    Ym = reshape(Y, n, :)
    m = size(Ym, 2)
    Yhat = Array{Float64}(undef, n, m, ncomp)
    Yhat0 = zeros(n, m)
    for seg in segs
        train = setdiff(1:n, seg)
        model = pls(X[train, :], Ym[train, :]; ncomp, center, scale)
        Yhat[seg, :, :] = predictpath(model, X[seg, :])
        Yhat0[seg, :] .= model.ymean'
    end

    resid = Yhat .- Ym
    press = permutedims(dropdims(sum(abs2, resid; dims=1); dims=1))   # ncomp × m
    sst = sum(abs2, Ym .- mean(Ym; dims=1); dims=1)                   # 1 × m
    rmsecv = sqrt.(press ./ n)
    rmsecv0 = vec(sqrt.(mean(abs2, Yhat0 .- Ym; dims=1)))
    r2cv = 1 .- press ./ sst
    meanerr = permutedims(dropdims(mean(resid; dims=1); dims=1))

    if Y isa AbstractVector
        return CVResult(dropdims(Yhat; dims=2), vec(rmsecv), only(rmsecv0), vec(r2cv),
                        vec(meanerr), segs)
    end
    return CVResult(Yhat, rmsecv, rmsecv0, r2cv, meanerr, segs)
end

"""
    select_ncomp(rmsecv; tol=0.05)

Smallest number of components after which one more component improves RMSECV by
less than the fraction `tol`. With `tol=0` this is the first local minimum of the
curve.

This is a parsimony heuristic, not a statistical test, and it stops at the first
plateau even if the curve drops again later. RMSECV from a few dozen samples is
itself uncertain by roughly ten percent, so look at the curve before trusting any
automatic choice.
"""
function select_ncomp(rmsecv::AbstractVector{<:Real}; tol::Real=0.05)
    0 <= tol < 1 || throw(ArgumentError("tol must be in [0, 1), got $tol"))
    isempty(rmsecv) && throw(ArgumentError("rmsecv is empty"))
    for a in 1:length(rmsecv)-1
        rmsecv[a+1] > (1 - tol) * rmsecv[a] && return a
    end
    return length(rmsecv)
end
