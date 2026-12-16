"""
    PATworks

Chemometrics for process analytical technology: preprocessing, PCA, PLS regression
and cross-validation.

Conventions used throughout: rows are samples (spectra), columns are variables
(wavelengths); standard deviations use the `n - 1` denominator.
"""
module PATworks

using LinearAlgebra
using Random
using Statistics
import StatsAPI: coef, predict

export snv
export PCAModel, pca, project
export PLSModel, pls, predict, coef, intercept
export CVResult, cvsegments, crossval, select_ncomp
export rmse, bias, r2

include("preprocess.jl")
include("pca.jl")
include("pls.jl")
include("crossval.jl")

end # module
