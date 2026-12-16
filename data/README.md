# Data

## beer.csv

Near-infrared transmission spectra of 60 beers, 1100 to 2250 nm in 2 nm steps (576
variables), recorded in a 30 mm cuvette, with the original extract concentration
(°P) as reference value.

| Column | Content |
|:--|:--|
| `sample` | Running number, 1 to 60 |
| `set` | `cal` (40 samples) or `test` (20 samples), the split shipped with the data |
| `extract` | Original extract (°P) |
| `1100` … `2250` | Absorbance at that wavelength (nm) |

Source: L. Nørgaard, A. Saudland, J. Wagner, J. P. Nielsen, L. Munck and
S. B. Engelsen, "Interval partial least-squares regression (iPLS): a comparative
chemometric study with an example from near-infrared spectroscopy", *Applied
Spectroscopy* 54(3), 413–419 (2000).

This copy was converted from `beer.rda` in the R package
[OHPL](https://cran.r-project.org/package=OHPL) version 1.4.2, which redistributes
the data set. The values are unchanged; calibration samples come first, then test
samples.
