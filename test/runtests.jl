using PATworks
using LinearAlgebra
using Random
using Statistics
using Test

# Textbook NIPALS PLS1 with X- and y-deflation, kept deliberately independent of
# the SIMPLS implementation in the package.
function nipals_pls1(X, y, ncomp)
    xmean, ymean = mean(X; dims=1), mean(y)
    E, f = X .- xmean, y .- ymean
    W = zeros(size(X, 2), ncomp)
    P = zeros(size(X, 2), ncomp)
    q = zeros(ncomp)
    for a in 1:ncomp
        w = normalize(E' * f)
        t = E * w
        p = E' * t / dot(t, t)
        q[a] = dot(f, t) / dot(t, t)
        E -= t * p'
        f -= q[a] * t
        W[:, a], P[:, a] = w, p
    end
    b = W * ((P' * W) \ q)
    return b, ymean - dot(vec(xmean), b)
end

# Spectra-like data: smooth, strongly collinear columns plus a multiplicative effect.
function simulate(rng, n, p; noise=0.01)
    grid = range(0, 1; length=p)
    profiles = [exp.(-((grid .- c) ./ 0.08) .^ 2) for c in (0.25, 0.5, 0.75)]
    conc = rand(rng, n, 3)
    X = conc * reduce(hcat, profiles)' .+ noise .* randn(rng, n, p)
    X = X .* (0.8 .+ 0.4 .* rand(rng, n))
    y = conc[:, 1] .+ noise .* randn(rng, n)
    return X, y, conc
end

@testset "PATworks" begin
    rng = Xoshiro(20261216)
    X, y, conc = simulate(rng, 30, 80)

    @testset "snv" begin
        Z = snv(X)
        @test all(abs.(mean(Z; dims=2)) .< 1e-12)
        @test std(Z; dims=2) ≈ ones(30)
        @test snv(3 .* X .+ 2) ≈ Z                      # invariant to offset and gain per row
        @test snv(X[1, :]) ≈ Z[1, :]
        @test_throws ArgumentError snv(ones(2, 5))
    end

    @testset "pca" begin
        m = pca(X; ncomp=5)
        @test m.loadings' * m.loadings ≈ I
        @test m.scores' * m.scores ≈ Diagonal(m.eigenvalues .* 29)
        @test issorted(m.eigenvalues; rev=true)
        @test m.eigenvalues ≈ eigvals(Symmetric(cov(X)))[end:-1:end-4]
        @test project(m, X) ≈ m.scores
        @test all(a -> m.loadings[argmax(abs.(m.loadings[:, a])), a] > 0, 1:5)

        full = pca(X)
        @test full.ncomp == 29
        @test sum(full.explained) ≈ 1
        @test full.scores * full.loadings' .+ full.mean' ≈ X

        auto = pca(X; ncomp=3, scale=true)
        @test sum(pca(X; scale=true).eigenvalues) ≈ 80       # total variance = number of variables
        @test project(auto, X) ≈ auto.scores
        @test_throws ArgumentError pca(X; ncomp=30)
        @test_throws ArgumentError pca(hcat(X, ones(30)); scale=true)
    end

    @testset "pls" begin
        m = pls(X, y; ncomp=8)
        @test m.scores' * m.scores ≈ I
        @test project(m, X) ≈ m.scores
        @test predict(m, X) isa Vector

        # SIMPLS and NIPALS coincide for a single response.
        for a in (1, 3, 8)
            b, b0 = nipals_pls1(X, y, a)
            @test coef(m; ncomp=a) ≈ b rtol = 1e-8
            @test intercept(m; ncomp=a) ≈ b0 rtol = 1e-8
            @test predict(m, X; ncomp=a) ≈ b0 .+ X * b
        end

        # A model truncated to `a` components equals a model fitted with `a` components.
        @test predict(pls(X, y; ncomp=3), X) ≈ predict(m, X; ncomp=3)

        # With every available component PLS reproduces least squares. The tolerance
        # is loose because the last components of collinear data are poorly conditioned.
        Xs = X[:, 1:10:80]
        ols = hcat(ones(30), Xs) \ y
        sat = pls(Xs, y; ncomp=8)
        @test intercept(sat) ≈ ols[1] rtol = 1e-5
        @test coef(sat) ≈ ols[2:end] rtol = 1e-5

        # Autoscaling: coefficients are reported in the original units of X.
        ms = pls(X, y; ncomp=3, scale=true)
        @test predict(ms, X) ≈ intercept(ms) .+ X * coef(ms)
        @test coef(ms) ≈ nipals_pls1(X ./ std(X; dims=1), y, 3)[1] ./ vec(std(X; dims=1)) rtol = 1e-8

        # Explained variance matches the fitted sums of squares.
        @test sum(m.yexplained) ≈ r2(y, predict(m, X))
        @test 0 < sum(m.xexplained) <= 1

        # Multiple responses.
        m2 = pls(X, conc; ncomp=6)
        @test size(predict(m2, X)) == (30, 3)
        @test size(coef(m2)) == (80, 3)
        @test predict(m2, X) ≈ intercept(m2)' .+ X * coef(m2)
        @test m2.scores' * m2.scores ≈ I
        @test all(r2(conc[:, j], predict(m2, X)[:, j]) > 0.95 for j in 1:3)
        @test predict(pls(X, reshape(y, :, 1); ncomp=4), X) ≈ predict(m, X; ncomp=4)

        @test_throws ArgumentError pls(X, y; ncomp=30)
        @test_throws ArgumentError pls(X, fill(1.0, 30); ncomp=2)
        @test_throws ArgumentError predict(m, X; ncomp=9)
        @test_throws DimensionMismatch pls(X, y[1:29]; ncomp=2)
    end

    @testset "cvsegments" begin
        for (method, k) in ((:venetian, 7), (:contiguous, 7), (:random, 7), (:loo, 0))
            segs = cvsegments(30; method, k, rng=Xoshiro(1))
            @test sort(reduce(vcat, segs)) == 1:30
            @test length(segs) == (method === :loo ? 30 : 7)
            @test maximum(length, segs) - minimum(length, segs) <= 1
        end
        @test cvsegments(10; method=:venetian, k=3)[1] == [1, 4, 7, 10]
        @test cvsegments(10; method=:contiguous, k=2) == [1:5, 6:10]
        @test cvsegments(30; method=:random, k=5, rng=Xoshiro(7)) ==
              cvsegments(30; method=:random, k=5, rng=Xoshiro(7))
        @test_throws ArgumentError cvsegments(10; method=:bootstrap)
        @test_throws ArgumentError cvsegments(10; k=11)
    end

    @testset "crossval" begin
        segs = cvsegments(30; method=:venetian, k=6)
        cv = crossval(X, y; ncomp=6, segments=segs)
        @test size(cv.ypred) == (30, 6)
        @test length(cv.rmsecv) == 6

        # Predictions equal those of models refitted by hand without the left-out samples.
        ref = similar(cv.ypred)
        ref0 = similar(y)
        for seg in segs, a in 1:6
            train = setdiff(1:30, seg)
            ref[seg, a] = predict(pls(X[train, :], y[train]; ncomp=a), X[seg, :])
            ref0[seg] .= mean(y[train])
        end
        @test cv.ypred ≈ ref
        @test cv.rmsecv ≈ [rmse(y, ref[:, a]) for a in 1:6]
        @test cv.rmsecv0 ≈ rmse(y, ref0)
        @test cv.r2cv ≈ [r2(y, ref[:, a]) for a in 1:6]
        @test cv.bias ≈ [bias(y, ref[:, a]) for a in 1:6]

        # Cross-validated error is worse than the fit error, and useful components help.
        fit = pls(X, y; ncomp=6)
        @test all(cv.rmsecv[a] > rmse(y, predict(fit, X; ncomp=a)) for a in 1:6)
        @test minimum(cv.rmsecv) < 0.5 * cv.rmsecv0

        cv2 = crossval(X, conc; ncomp=4, segments=segs)
        @test size(cv2.ypred) == (30, 3, 4)
        @test size(cv2.rmsecv) == (4, 3)
        @test cv2.rmsecv[:, 2] ≈ [rmse(conc[:, 2], cv2.ypred[:, 2, a]) for a in 1:4]

        @test_throws ArgumentError crossval(X, y; ncomp=3, segments=[[1, 2], [2, 3]])
        @test_throws ArgumentError crossval(X, y; ncomp=25, segments=segs)
    end

    @testset "select_ncomp" begin
        curve = [1.0, 0.5, 0.2, 0.199, 0.198, 0.25, 0.1]
        @test select_ncomp(curve; tol=0) == 5              # first local minimum
        @test select_ncomp(curve) == 3                     # 0.2 → 0.199 gains under 5 %
        @test select_ncomp(curve; tol=0.6) == 1
        @test select_ncomp([3.0, 2.0, 1.0]) == 3           # still improving at the end
        @test select_ncomp([1.0]) == 1
        @test_throws ArgumentError select_ncomp(curve; tol=1)
    end

    @testset "metrics" begin
        @test rmse([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]) ≈ sqrt(4 / 3)
        @test bias([1.0, 2.0, 3.0], [2.0, 3.0, 4.0]) ≈ 1
        @test r2(y, y) == 1
        @test r2(y, fill(mean(y), 30)) ≈ 0 atol = 1e-12
    end
end
