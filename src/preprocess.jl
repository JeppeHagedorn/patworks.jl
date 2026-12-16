"""
    snv(X)

Standard normal variate. Each row (spectrum) of `X` is centred to zero mean and
scaled to unit standard deviation. A vector is treated as a single spectrum.

SNV is a row-wise operation, so it uses no information from other samples and can
be applied before cross-validation without leaking anything between segments.
"""
function snv(X::AbstractMatrix{<:Real})
    μ = mean(X; dims=2)
    σ = std(X; dims=2, mean=μ)
    i = findfirst(iszero, vec(σ))
    i === nothing || throw(ArgumentError("snv: row $i is constant, so its standard deviation is zero"))
    return (X .- μ) ./ σ
end

snv(x::AbstractVector{<:Real}) = vec(snv(reshape(x, 1, :)))

# Column means and standard deviations used for centring and autoscaling. Disabled
# steps return zeros / ones so that the same arithmetic applies in every case.
function colstats(X::AbstractMatrix{<:Real}; center::Bool, scale::Bool)
    p = size(X, 2)
    μ = center ? vec(mean(X; dims=1)) : zeros(p)
    σ = scale ? vec(std(X; dims=1)) : ones(p)
    if scale
        j = findfirst(iszero, σ)
        j === nothing || throw(ArgumentError("cannot autoscale: column $j has zero variance"))
    end
    return μ, σ
end

standardize(X::AbstractMatrix{<:Real}, μ, σ) = (X .- μ') ./ σ'

# Largest number of components a centred (or uncentred) n × p matrix can support.
maxcomponents(n::Integer, p::Integer, center::Bool) = min(center ? n - 1 : n, p)
