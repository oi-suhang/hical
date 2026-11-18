# MethComp reference results

`hical.comparators.methcomp` (BA.est, DA.reg) and `hical.comparators.altreg` (AltReg) are Python re-implementations of functions of
the R package MethComp (Carstensen). These scripts produce the reference values they are checked against.

1. Download `MethComp_1.30.0.tar.gz` from the CRAN archive and unpack it here as `v1.30.0/MethComp` (MethComp is GPL-2 and is not
   redistributed in this repository).
2. In this folder run `Rscript altreg_reference.R` (writes `altreg_ref/*.csv`) and `Rscript altreg_sim.R` (simulated check).
3. `python -m hical.comparators.altreg_validate` compares the Python port with these files.

For `python -m hical.comparators.methcomp` (BA.est / DA.reg check), export the MethComp example data sets `sbp` and `cardiac` to
`sbp.csv` and `cardiac.csv` in this folder (for example `write.csv(sbp, "sbp.csv", row.names = FALSE)` after loading them from the
package's `data/` folder).
