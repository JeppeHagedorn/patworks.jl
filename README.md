# PATworks.jl

A Julia port of PATworks: chemometrics for process analytical technology. This first
cut covers SNV, PCA, PLS regression and cross-validation, with an interactive
[Pluto](https://plutojl.org) notebook that runs them on the NIR beer data.

## Run the notebook in a Codespace

1. On GitHub, choose **Code → Codespaces → Create codespace** on this branch.
2. Wait for the container to build. The first build installs Julia and precompiles
   the packages, which takes around ten minutes on a 2-core machine. Set up a
   Codespaces prebuild for the repository (**Settings → Codespaces**) so this happens
   ahead of time; codespaces created from a prebuild skip the wait.
3. Pluto starts in a terminal when the editor attaches, and port 1234 opens in your
   browser. Pick `notebooks/beer.jl` from the list of running notebooks.

If the browser tab does not open by itself, open port 1234 from the **Ports** panel.
To restart Pluto, run `julia --project=notebooks start_pluto.jl`.

The container sets `JULIA_CPU_TARGET` so that packages compiled during a prebuild stay
valid on whatever CPU the codespace later runs on. Without it Julia compiles for the
CPU of the build machine and may recompile everything when the codespace starts.

In a Codespace Pluto runs without its access secret, because the forwarded port is
already behind your GitHub login. Leave the port visibility on **Private**.

## Run it locally

With Julia 1.13 installed:

```bash
julia --project=notebooks -e 'using Pkg; Pkg.instantiate()'
```

```bash
julia --project=notebooks start_pluto.jl
```

## The notebook

`notebooks/beer.jl` loads `data/beer.csv` (60 beers, 1100 to 2250 nm, original
extract in °P, with the original 40/20 calibration/test split) and gives you live
controls for the wavelength range, SNV, the PCA axes, the cross-validation scheme and
the number of latent variables.

The notebook activates the `notebooks/` environment, which loads the package from
this repository. Pluto does not reload a package that changes on disk: after
editing `src/`, stop Pluto with Ctrl+C and start it again.

## The package

```julia
using PATworks

Z = snv(X)                                   # rows are spectra

pc = pca(Z; ncomp=5)                         # pc.scores, pc.loadings, pc.explained
Tnew = project(pc, Znew)

cv = crossval(Z, y; ncomp=10, segments=cvsegments(length(y); method=:venetian, k=7))
a = select_ncomp(cv.rmsecv)                  # parsimony heuristic; look at the curve too

model = pls(Z, y; ncomp=10)                  # SIMPLS
yhat = predict(model, Znew; ncomp=a)         # any model size up to ncomp, no refit
b, b0 = coef(model; ncomp=a), intercept(model; ncomp=a)
rmse(ynew, yhat), r2(ynew, yhat), bias(ynew, yhat)
```

Conventions: samples in rows, standard deviations with `n - 1`, mean-centring on by
default, `scale=true` for autoscaling. `y` may be a vector or a matrix (PLS2).
Every exported function has a docstring: type `?pls` in the REPL.

Cross-validation refits the model in every round, so centring and scaling never see
the left-out samples. Row-wise preprocessing such as SNV can be applied beforehand.
Column-wise preprocessing that is fitted to data (MSC against a mean spectrum, for
example) is not supported inside the cross-validation loop yet.

## Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

The tests check PLS against an independent NIPALS implementation and against
least squares, PCA against the eigendecomposition of the covariance matrix, and
cross-validation against models refitted by hand.
