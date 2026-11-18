# Reference run of the ORIGINAL MethComp::AltReg (MethComp 1.30.0 sources, R/*.R) on MethComp example data, to validate
# hical/comparators/altreg.py.  Writes the data (long format) and AltReg results to altreg_ref/*.csv.
# Folder of this script and of the MethComp sources: set HICAL_METHCOMP or run from references/methcomp.
root <- Sys.getenv("HICAL_METHCOMP", ".")
suppressMessages(library(nlme))
src <- file.path(root, "v1.30.0", "MethComp")
for (f in list.files(file.path(src, "R"), pattern = "\\.[rR]$", full.names = TRUE)) {
  r <- try(sys.source(f, envir = globalenv()), silent = TRUE)
  if (inherits(r, "try-error")) cat("skip", basename(f), "\n")
}
out <- file.path(root, "altreg_ref"); dir.create(out, showWarnings = FALSE)
run <- function(name, linked) {
  e <- new.env(); load(file.path(src, "data", paste0(name, ".rda")), envir = e); d <- get(name, envir = e)
  d <- Meth(d, print = FALSE)
  dd <- data.frame(meth = as.character(d$meth), item = as.character(d$item), repl = as.character(d$repl), y = d$y)
  write.csv(dd, file.path(out, paste0(name, "_data.csv")), row.names = FALSE)
  ar <- AltReg(d, linked = linked)
  Mn <- dimnames(ar$Conv)[[1]]; rows <- list()
  for (to in Mn) for (fr in Mn) rows[[length(rows) + 1]] <- data.frame(data = name, linked = linked, to = to, from = fr,
      alpha = ar$Conv[to, fr, "alpha"], beta = ar$Conv[to, fr, "beta"], sd.pred = ar$Conv[to, fr, "sd.pred"])
  vc <- data.frame(data = name, linked = linked, meth = rownames(ar$VarComp), ar$VarComp, check.names = FALSE)
  list(conv = do.call(rbind, rows), vc = vc)
}
res <- list(run("ox", TRUE), run("ox", FALSE), run("cardiac", TRUE), run("cardiac", FALSE), run("sbp", TRUE))
write.csv(do.call(rbind, lapply(res, `[[`, "conv")), file.path(out, "altreg_conv.csv"), row.names = FALSE)
write.csv(do.call(rbind, lapply(res, `[[`, "vc")), file.path(out, "altreg_vc.csv"), row.names = FALSE)
print(do.call(rbind, lapply(res, `[[`, "conv")))
print(do.call(rbind, lapply(res, `[[`, "vc")))
