# Goal: convert the seqFISH counts and cell metadata of Lohoff et al. (2022) from the
#   authors' R files to plain files that the Python stages read.
# Steps:
#   1. Read counts.Rds (sparse integer matrix, 351 genes by 57,536 cells) and
#      metadata.Rds (one row per cell, in the column order of the counts), and check
#      that the cell identifiers agree and that the counts are nonnegative integers.
#   2. Rename the gene Cavin3 to Prkcdbp, its name in the MouseGastrulationData
#      package and in the gastrulation atlas.
#   3. For each embryo, write counts.mtx (cells by genes, Matrix Market), cells.csv
#      (cell identifier and the aligned coordinates x_global_affine, y_global_affine),
#      and genes.csv. No cell or gene is filtered here; 03_filter.py does that.
# Command (from the repository root):
#   Rscript --vanilla st/02_export.R
# Defaults: reads data/lohoff_seqfish/raw/ and writes
#   data/lohoff_seqfish/processed/unfiltered/embryo{1,2,3}/; two optional arguments,
#   RAW and OUT, replace these folders. Existing files are overwritten (they are
#   derived from the raw files only).
# Requirements: R (tested with 4.5.3) and the Matrix package (tested with 1.7.5); no
#   other package.
# Cost (measured on a laptop, 2026-12-09): 3 s, 0.43 GB peak memory, 59 MB of disk.

args <- commandArgs(trailingOnly = TRUE)
raw <- if (length(args) >= 1) args[1] else "data/lohoff_seqfish/raw"
out <- if (length(args) >= 2) args[2] else "data/lohoff_seqfish/processed/unfiltered"
suppressPackageStartupMessages(library(Matrix))

counts_all <- readRDS(file.path(raw, "counts.Rds"))
meta <- readRDS(file.path(raw, "metadata.Rds"))
stopifnot(identical(colnames(counts_all), as.character(meta[["uniqueID"]])),
          all(counts_all@x == round(counts_all@x)), all(counts_all@x >= 0),
          sum(rownames(counts_all) == "Cavin3") == 1, "Xist" %in% rownames(counts_all))
rownames(counts_all)[rownames(counts_all) == "Cavin3"] <- "Prkcdbp"
cat(sprintf("%d genes, %d cells\n", nrow(counts_all), ncol(counts_all)))

for (e in 1:3) {
    keep <- meta[["embryo"]] == paste0("embryo", e)
    counts <- t(counts_all[, keep])  # cells in rows
    folder <- file.path(out, paste0("embryo", e))
    dir.create(folder, recursive = TRUE, showWarnings = FALSE)
    writeMM(counts, file.path(folder, "counts.mtx"))
    write.csv(data.frame(cell = rownames(counts), x = meta[keep, "x_global_affine"],
                         y = meta[keep, "y_global_affine"]),
              file.path(folder, "cells.csv"), row.names = FALSE)
    write.csv(data.frame(gene = colnames(counts)), file.path(folder, "genes.csv"), row.names = FALSE)
    cat(sprintf("embryo %d: %d cells -> %s\n", e, nrow(counts), folder))
}
cat("R", as.character(getRversion()), "Matrix", as.character(packageVersion("Matrix")), "\n")
