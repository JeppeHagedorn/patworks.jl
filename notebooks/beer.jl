### A Pluto.jl notebook ###
# v1.1.1

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ b51435da-d842-4498-ba47-4df915093833
begin
    import Pkg
    Pkg.activate(@__DIR__; io=devnull)
    Pkg.instantiate(; io=devnull)
    using PATworks, PlutoUI, PlutoPlotly, DelimitedFiles, Printf, Random
end

# ╔═╡ d4b51d2f-16ca-4f0b-a32d-0aded008d27d
md"""
# PATworks.jl: NIR of beer

SNV, PCA, PLS regression and cross-validation on the beer data of Nørgaard *et al.* (2000): 60 beers measured in transmission from 1100 to 2250 nm, with original extract (°P) as the reference value. The data come with a fixed split into 40 calibration and 20 test samples, which is kept here.

Every control below is live. Move a slider and everything downstream recomputes.
"""

# ╔═╡ 3648bb69-e070-4b59-85e4-98af451d541c
TableOfContents()

# ╔═╡ e4553dfa-2c71-419a-bfe0-852c8bb0d069
md"""
## Data
"""

# ╔═╡ 8f5d14a4-5949-4bbe-afcb-e975cdefd1bd
begin
    table, header = readdlm(joinpath(@__DIR__, "..", "data", "beer.csv"), ','; header=true)
    wl = parse.(Int, header[4:end])
    is_cal = table[:, 2] .== "cal"
    y = Float64.(table[:, 3])
    X = Float64.(table[:, 4:end])
    size(X)
end

# ╔═╡ bb2589a9-0398-4f2b-a790-70df824ca13a
md"""
## Preprocessing

**Wavelength range (nm)** $(@bind wlrange RangeSlider(1100:2:2250; default=1100:2:2250, show_value=true))

**SNV** $(@bind use_snv CheckBox(default=true))
"""

# ╔═╡ 02222cfb-2cb8-4721-a21b-9e567cb7355a
begin
    keep = findall(in(wlrange), wl)
    length(keep) >= 15 || error("Select at least 15 wavelengths (30 nm).")
    wlp = wl[keep]
    Xp = use_snv ? snv(X[:, keep]) : X[:, keep]
    Xcal, ycal = Xp[is_cal, :], y[is_cal]
    Xtest, ytest = Xp[.!is_cal, :], y[.!is_cal]
end;

# ╔═╡ 565b06b5-6668-491d-a35d-1169307857e9
begin
    npc = 10
    pcamodel = pca(Xcal; ncomp=npc)
    Tcal, Ttest = pcamodel.scores, project(pcamodel, Xtest)
    pcselect(default) = Select([a => "PC$a" for a in 1:npc]; default)
    pcamodel
end

# ╔═╡ e898499c-8be8-4e1b-bdd4-a3f5d0a82451
md"""
## PCA

Fitted on the calibration spectra, mean-centred. The test spectra are projected onto the same components.

**Horizontal axis** $(@bind pcx pcselect(1))

**Vertical axis** $(@bind pcy pcselect(2))
"""

# ╔═╡ 2e162139-b667-4fcc-adb8-e6ddd4cb9c60
md"""
## PLS regression and cross-validation

Cross-validation runs on the 40 calibration samples only. Each round refits the model, including the mean-centring, without the left-out segment. SNV works on one spectrum at a time, so applying it beforehand leaks nothing.

**Maximum latent variables** $(@bind maxlv Slider(2:15; default=10, show_value=true))

**Segments** $(@bind cvmethod Select([:venetian => "Venetian blinds", :random => "Random", :contiguous => "Contiguous blocks", :loo => "Leave-one-out"]))

**Number of segments** $(@bind nseg Slider(2:20; default=7, show_value=true))

**Seed for random segments** $(@bind seed NumberField(1:9999; default=1))
"""

# ╔═╡ 22ba0fe4-2d18-49b9-a943-53749fe87cb6
begin
    segments = cvsegments(length(ycal); method=cvmethod, k=nseg, rng=Xoshiro(seed))
    cv = crossval(Xcal, ycal; ncomp=maxlv, segments)
    plsmodel = pls(Xcal, ycal; ncomp=maxlv)
    rmsec = [rmse(ycal, predict(plsmodel, Xcal; ncomp=a)) for a in 1:maxlv]
    cv
end

# ╔═╡ 07e7b63e-f60f-4aae-aa6b-4dcb512d325a
md"""
Zero latent variables is the model that predicts the mean of the training samples. `select_ncomp` suggests **$(select_ncomp(cv.rmsecv))** latent variables: the point after which one more gains less than 5 % in RMSECV. That is a heuristic, so check it against the curve.

**Latent variables in the model** $(@bind nlv Slider(1:maxlv; default=select_ncomp(cv.rmsecv), show_value=true))
"""

# ╔═╡ 08728542-be85-4747-ab52-4e786962f7b9
md"""
## Things to try

- **Full range.** The calibration error collapses within a few latent variables while RMSECV stays several times higher. That gap is the model fitting noise in the saturated region.
- **1200 to 1350 nm**, a window below the saturated region. RMSECV and the test error drop to a fraction of the full-range values.
- **SNV on and off** over the full range and over 1200 to 1350 nm. It does not help everywhere.
- **Contiguous blocks.** The calibration samples are stored in order of increasing extract, so each block leaves out a whole stretch of the concentration range and the model has to extrapolate. Venetian blinds on the same ordering is close to a stratified split.

With 40 calibration and 20 test samples, RMSECV and RMSEP are each uncertain by more than ten percent, so small differences between settings mean little.
"""

# ╔═╡ 8e7c4a9a-7c32-44e0-be76-fd5ba5ab7ad5
md"""
## Appendix: plot helpers
"""

# ╔═╡ 9a527163-48f9-4086-a6f9-78e9fff67505
begin
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    ink, ink2, gridc, axisc = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

    # One-hue sequential ramp for the reference value, light to dark.
    ramp = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    colorscale = [[(i - 1) / (length(ramp) - 1), c] for (i, c) in enumerate(ramp)]
    ylo, yhi = extrema(y)

    function rampcolor(t)
        s = clamp(t, 0, 1) * (length(ramp) - 1)
        i = min(floor(Int, s), length(ramp) - 2)
        lo, hi = ([parse(Int, c[k:k+1]; base=16) for k in (2, 4, 6)] for c in ramp[i+1:i+2])
        r, g, b = round.(Int, lo .+ (s - i) .* (hi .- lo))
        return "rgb($r,$g,$b)"
    end

    colorbar_trace() = scatter(; x=[nothing], y=[nothing], mode="markers", showlegend=false,
        hoverinfo="skip",
        marker=attr(; color=[ylo], cmin=ylo, cmax=yhi, colorscale, showscale=true,
                    colorbar=attr(title=attr(text="Extract (°P)", side="right"),
                                  thickness=12, outlinewidth=0, len=0.9)))

    scoremarker(values) = (; color=values, cmin=ylo, cmax=yhi, colorscale, size=10,
                           line=attr(color="#ffffff", width=1))
    scorehover = "%{x:.3g}, %{y:.3g}<br>%{customdata:.2f} °P<extra>%{fullData.name}</extra>"

    axis(title; kw...) = attr(; title=attr(text=title, font=attr(size=12)), gridcolor=gridc,
        linecolor=axisc, zeroline=false, ticks="outside", tickcolor=axisc, ticklen=4,
        automargin=true, kw...)

    chart(traces; title, x, y, height=380, kw...) = plot(traces, Layout(;
        title=attr(text=title, x=0, xref="paper", y=1, yref="paper", yanchor="bottom",
                   pad=attr(b=34), font=attr(size=15, color=ink)),
        font=attr(family="system-ui, -apple-system, 'Segoe UI', sans-serif", size=12, color=ink2),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", xaxis=x, yaxis=y, height,
        margin=attr(l=64, r=24, t=76, b=52),
        legend=attr(orientation="h", x=0, xanchor="left", y=1, yanchor="bottom"),
        kw...))

    pct(fraction) = round(100 * fraction; digits=1)
    fmt(value) = @sprintf("%.3f", abs(value) < 0.0005 ? 0.0 : value)

    # First wavelength at which a raw spectrum exceeds an absorbance of 3.
    saturated = wl[findfirst(vec(any(>(3), X; dims=1)))]
end;

# ╔═╡ 35ba062f-60ee-4471-9b67-957cf162f5d7
chart(
    [
        [scatter(; x=wlp, y=Xp[i, :], mode="lines", showlegend=false,
                 line=attr(color=rampcolor((y[i] - ylo) / (yhi - ylo)), width=1),
                 name="Sample $i · $(round(y[i]; digits=2)) °P",
                 hovertemplate="%{x} nm<br>%{y:.4f}<extra>%{fullData.name}</extra>")
         for i in sortperm(y)]...,
        colorbar_trace(),
    ];
    title=use_snv ? "SNV-corrected spectra" : "Raw spectra",
    x=axis("Wavelength (nm)"), y=axis(use_snv ? "SNV absorbance" : "Absorbance"),
)

# ╔═╡ 35253c30-d4cc-4189-aa46-9a003f600b05
md"""
From about $(saturated) nm upward the raw absorbance climbs above 3. With a 30 mm cuvette, water absorbs nearly all the light there, so the detector is saturated and that part of the spectrum is mostly noise. SNV rescales each spectrum by its own standard deviation, which over the full range is dominated by that region. Narrowing the wavelength range therefore changes what SNV does as well as what the models see.
"""

# ╔═╡ 2a6975af-041c-434e-ab33-03b8814e45f0
chart(
    [
        scatter(; x=Tcal[:, pcx], y=Tcal[:, pcy], mode="markers", name="Calibration",
                customdata=ycal, hovertemplate=scorehover,
                marker=attr(; symbol="circle", scoremarker(ycal)...)),
        scatter(; x=Ttest[:, pcx], y=Ttest[:, pcy], mode="markers", name="Test (projected)",
                customdata=ytest, hovertemplate=scorehover,
                marker=attr(; symbol="diamond", scoremarker(ytest)...)),
        colorbar_trace(),
    ];
    title="Scores",
    x=axis("PC$pcx ($(pct(pcamodel.explained[pcx])) %)"; zeroline=true, zerolinecolor=axisc),
    y=axis("PC$pcy ($(pct(pcamodel.explained[pcy])) %)"; zeroline=true, zerolinecolor=axisc),
    height=440,
)

# ╔═╡ 976adf34-cd52-4e2f-b475-c2af12862db4
chart(
    [scatter(; x=wlp, y=pcamodel.loadings[:, a], mode="lines", name="PC$a",
             line=attr(color=c, width=2),
             hovertemplate="%{x} nm<br>%{y:.4f}<extra>PC$a</extra>")
     for (a, c) in unique(first, [(pcx, blue), (pcy, orange)])];
    title="Loadings",
    x=axis("Wavelength (nm)"), y=axis("Loading"; zeroline=true, zerolinecolor=axisc),
    height=320,
)

# ╔═╡ 2c12a372-7f09-460d-8ae9-1bb0d9de3291
chart(
    [bar(; x=1:npc, y=100 .* pcamodel.explained, marker=attr(color=blue),
         customdata=100 .* cumsum(pcamodel.explained), showlegend=false,
         hovertemplate="PC%{x}<br>%{y:.2f} % of variance<br>%{customdata:.2f} % cumulative<extra></extra>")];
    title="Explained variance",
    x=axis("Principal component"; dtick=1, showgrid=false),
    y=axis("Variance explained (%)"; rangemode="tozero"),
    height=300, bargap=0.45,
)

# ╔═╡ 2aad550a-1aeb-4d9b-8f29-a3ed097648f1
chart(
    [
        scatter(; x=0:maxlv, y=[cv.rmsecv0; cv.rmsecv], mode="lines+markers", name="RMSECV",
                line=attr(color=orange, width=2), marker=attr(size=8, color=orange),
                hovertemplate="%{x} LV<br>RMSECV %{y:.3f} °P<extra></extra>"),
        scatter(; x=1:maxlv, y=rmsec, mode="lines+markers", name="RMSEC",
                line=attr(color=blue, width=2), marker=attr(size=8, color=blue),
                hovertemplate="%{x} LV<br>RMSEC %{y:.3f} °P<extra></extra>"),
    ];
    title="Error against model size",
    x=axis("Latent variables"; dtick=1), y=axis("RMSE (°P)"; rangemode="tozero"),
    height=340,
)

# ╔═╡ 10ea06ee-3360-44ea-beaf-9099d6e0f1b9
begin
    fit_cal = predict(plsmodel, Xcal; ncomp=nlv)
    fit_cv = cv.ypred[:, nlv]
    fit_test = predict(plsmodel, Xtest; ncomp=nlv)
    md"""
    | | Samples | RMSE (°P) | R² | Bias (°P) |
    |:--|--:|--:|--:|--:|
    | Calibration | $(length(ycal)) | $(fmt(rmse(ycal, fit_cal))) | $(fmt(r2(ycal, fit_cal))) | $(fmt(bias(ycal, fit_cal))) |
    | Cross-validation | $(length(ycal)) | $(fmt(rmse(ycal, fit_cv))) | $(fmt(r2(ycal, fit_cv))) | $(fmt(bias(ycal, fit_cv))) |
    | Test | $(length(ytest)) | $(fmt(rmse(ytest, fit_test))) | $(fmt(r2(ytest, fit_test))) | $(fmt(bias(ytest, fit_test))) |
    """
end

# ╔═╡ 26d26a6b-39b2-47a4-a9d8-8b6478beb158
chart(
    [
        scatter(; x=[ylo, yhi], y=[ylo, yhi], mode="lines", showlegend=false, hoverinfo="skip",
                line=attr(color=axisc, width=1)),
        [scatter(; x=ref, y=est, mode="markers", name=label,
                 marker=attr(color=c, size=9, symbol=s, line=attr(color="#ffffff", width=1)),
                 hovertemplate="Measured %{x:.2f} °P<br>Predicted %{y:.2f} °P<extra>$label</extra>")
         for (label, ref, est, c, s) in (
             ("Calibration", ycal, fit_cal, blue, "circle"),
             ("Cross-validation", ycal, fit_cv, orange, "square"),
             ("Test", ytest, fit_test, aqua, "diamond"))]...,
    ];
    title="Predicted against measured, $nlv latent variable$(nlv == 1 ? "" : "s")",
    x=axis("Measured extract (°P)"), y=axis("Predicted extract (°P)"),
    height=460,
)

# ╔═╡ d3cd2251-aee7-41f3-b0ed-2b6144f2dc31
chart(
    [scatter(; x=wlp, y=coef(plsmodel; ncomp=nlv), mode="lines", showlegend=false,
             line=attr(color=blue, width=2),
             hovertemplate="%{x} nm<br>%{y:.4g}<extra></extra>")];
    title="Regression vector, $nlv latent variable$(nlv == 1 ? "" : "s")",
    x=axis("Wavelength (nm)"),
    y=axis("Coefficient (°P per unit)"; zeroline=true, zerolinecolor=axisc),
    height=320,
)

# ╔═╡ Cell order:
# ╟─d4b51d2f-16ca-4f0b-a32d-0aded008d27d
# ╠═b51435da-d842-4498-ba47-4df915093833
# ╟─3648bb69-e070-4b59-85e4-98af451d541c
# ╟─e4553dfa-2c71-419a-bfe0-852c8bb0d069
# ╠═8f5d14a4-5949-4bbe-afcb-e975cdefd1bd
# ╟─bb2589a9-0398-4f2b-a790-70df824ca13a
# ╠═02222cfb-2cb8-4721-a21b-9e567cb7355a
# ╟─35ba062f-60ee-4471-9b67-957cf162f5d7
# ╟─35253c30-d4cc-4189-aa46-9a003f600b05
# ╟─e898499c-8be8-4e1b-bdd4-a3f5d0a82451
# ╠═565b06b5-6668-491d-a35d-1169307857e9
# ╟─2a6975af-041c-434e-ab33-03b8814e45f0
# ╟─976adf34-cd52-4e2f-b475-c2af12862db4
# ╟─2c12a372-7f09-460d-8ae9-1bb0d9de3291
# ╟─2e162139-b667-4fcc-adb8-e6ddd4cb9c60
# ╠═22ba0fe4-2d18-49b9-a943-53749fe87cb6
# ╟─2aad550a-1aeb-4d9b-8f29-a3ed097648f1
# ╟─07e7b63e-f60f-4aae-aa6b-4dcb512d325a
# ╟─10ea06ee-3360-44ea-beaf-9099d6e0f1b9
# ╟─26d26a6b-39b2-47a4-a9d8-8b6478beb158
# ╟─d3cd2251-aee7-41f3-b0ed-2b6144f2dc31
# ╟─08728542-be85-4747-ab52-4e786962f7b9
# ╟─8e7c4a9a-7c32-44e0-be76-fd5ba5ab7ad5
# ╠═9a527163-48f9-4086-a6f9-78e9fff67505
