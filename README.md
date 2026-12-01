# Reproducibility artifact

**Probe Granularity Changes the Verdict: A Paired Ablation Study of Attention
and Normalization in Spiking Bearing Fault Diagnosis**

Jianjun Zhong and Wei Zhang

Artifact version 1.0.0, frozen 2026-12-01.

This archive contains the code, split manifests, per-run records, test
predictions, derived statistical tables, and figure scripts behind the
manuscript submitted to the *Journal of Intelligent Manufacturing*. The
evidence base is the frozen protocol `v2_train_val_test`: 102 formal runs of a
1.75-million-parameter spiking network on a 15-class MFPT bearing task.

The archive is self-contained for **re-analysis**. It is not self-contained for
**retraining**, because the MFPT source data and trained checkpoints are not
redistributed here (see *What is not included*).

## Contents

| Path | Contents |
|---|---|
| `experiments/` | Model, training, split, aggregation, statistics, table-generation, and test code. |
| `scripts/` | Manifest generation, the formal 102-run driver, a table-printing helper, and the release builder. |
| `splits/` | Eight class-stratified 55/15/30 manifests, the manifest audit, and an index. |
| `results/*.json` | One record per formal run (102), plus `paper_tables.json` and `paper_tables.md`. |
| `results/predictions/*.npz` | One prediction file per run (102): labels, logits, and predictions. |
| `results/analysis/` | Confusion matrix, per-class recall, and per-condition summaries. |
| `figures/` | The two scripts that generate the seven manuscript figures, plus their PDF/PNG output. |
| `paper/` | The JIM manuscript source, bibliography, and Springer class/style files. |
| `verify_artifact.py` | Dependency-free structural check; `--deep` recomputes accuracies and tables. |
| `SHA256SUMS` | SHA-256 of every file in the archive except itself. |
| `ARTIFACT_MANIFEST.json` | Machine-readable inventory and protocol summary. |
| `CITATION.cff`, `.zenodo.json` | Citation and deposit metadata. |
| `LICENSE`, `LICENSE-DATA` | MIT for code; CC BY 4.0 for results, figures, and documentation. |

## Protocol summary

- Dataset: 15 MFPT classes (14 faulty bearing conditions plus baseline), 140
  segments of 1024 samples per class, 2100 segments total.
- Split: class-stratified 55/15/30, fixed per seed, giving 1155/315/630
  segments. Eight manifests (seeds 0-7) are included.
- Selection: best checkpoint by validation accuracy under the training
  distribution; the test set is evaluated once after selection.
- Clean suite: 9 conditions x 8 seeds = 72 runs.
- Noise-training suite: 6 conditions x 5 seeds = 30 runs, each evaluated at
  10 dB and 0 dB with five noise realizations.
- Total: 102 formal runs. Clean-suite prediction files carry five noise
  realizations at 30, 25, and 20 dB; noise-suite files carry five at 10 and
  0 dB.

## Environment

The formal runs were produced with Python 3.12, PyTorch with CUDA 12.8, and a
single 24 GB GPU. Table and figure regeneration needs only CPU:

```
python>=3.10
numpy>=1.24
scipy>=1.10
matplotlib>=3.5
```

Retraining additionally needs `torch>=2.0` with a CUDA build. The archive was
re-verified with Python 3.13.2, NumPy 2.3.5, SciPy 1.16.3, and Matplotlib
3.10.7.

## Quick check

From the archive root:

```
python verify_artifact.py
python verify_artifact.py --deep
```

The first command checks file counts, schemas, split ratios, run/prediction
pairing, and every SHA-256 digest. The second additionally recomputes every
clean and noise accuracy from the released predictions, then regenerates
`paper_tables.json` in a temporary directory and compares it field by field
with the released table (ignoring the generation timestamp). `--deep` requires
NumPy and SciPy.

Expected summary:

```
runs=102 predictions=102 splits=8 checksums=verified
clean accuracy recomputed for 102/102 runs
tables match (ignoring generated_utc)
```

## Recompute the tables

```
python experiments/make_paper_tables.py \
  --predictions-dir results/predictions \
  --splits-dir splits \
  --out-json /tmp/paper_tables.json \
  --out-md /tmp/paper_tables.md
```

The script refuses partial or mixed-protocol matrices. It reads only the NPZ
predictions and the split manifests; it does not embed manuscript numbers.

## Rebuild the figures

```
python figures/make_jim_figures.py \
  --tables results/paper_tables.json \
  --confusion results/analysis/confusion_matrix.npz \
  --out-dir figures
python figures/make_protocol_figure_jim.py
```

This regenerates the six result/method figures and the measurement-chain
figure (Fig. 1 of the manuscript). The scripts read frozen results only; they
do not create or alter an experimental number.

## Rebuild the manuscript

The manuscript source is included under `paper/`. Its `\graphicspath` points to
`../figures/`, so the source can be compiled after placing `paper/` and
`figures/` side by side:

```
cd paper
pdflatex main_jim.tex
bibtex main_jim
pdflatex main_jim.tex
pdflatex main_jim.tex
```

The archive does not contain the final repository DOI. Insert the DOI in the
manuscript and in `CITATION.cff` only after the immutable Zenodo record has
been published.

## Rebuild the release

`scripts/build_release.py` writes `ARTIFACT_MANIFEST.json`, a GNU-format
`SHA256SUMS`, and a ZIP outside the artifact tree. The ZIP carries dotfiles and
the checksum file, and excludes caches, checkpoints, and raw data:

```
python scripts/build_release.py
```

The default output directory is `../reproducibility_release/`. The script also
writes `RELEASE_METADATA.json` and `RELEASE_METADATA.md` with the ZIP size and
SHA-256 digest. The DOI field remains `pending Zenodo deposit` until the public
record exists.

## Data

The MFPT fault data are publicly available from the MFPT fault-data repository
(Bechhoefer, 2013; <https://www.mfpt.org/>). `experiments/mfpt15c/files_list.txt`
lists the 15 source files used for the 15 classes. No proprietary data were
used, and no source data are redistributed here.

To retrain, obtain the MFPT files, place them under the path expected by
`experiments/train_gpu.py`, and run the driver:

```
python scripts/run_formal.py --help
```

The driver records the exact tag, seed, split, and output paths for each run.

## Provenance and integrity

The per-run JSON records were written by the training driver at run time. The
`split_manifest` and `prediction_file` fields preserve the original cloud paths
as provenance strings; they are not needed for re-analysis. The released NPZ
files and manifests are the authoritative inputs for every table and figure.

`SHA256SUMS` is in GNU coreutils format and can be checked with
`sha256sum -c SHA256SUMS` on Linux/macOS, or with
`Get-FileHash` on Windows. The same digests are checked by
`verify_artifact.py`.

Trained checkpoints were not retained: the released predictions and per-run
records are sufficient to reproduce every table and figure, but not to resume
training.

## Scope and claim boundaries

- The 6.81-point gap to the reported accuracy is a measurement of this
  independent re-implementation, not an attribution to the original authors.
- The three clean-error categories are not exhaustive; they do not partition
  the 617 errors.
- The attention partition is disjoint and exhaustive in parameter support, not
  mathematically orthogonal.
- A non-significant probe is "not detected at the current resolution", not a
  proven zero effect.
- The mechanism discussion is hypothesis-level; no spike-rate or
  membrane-potential evidence is included.
- The study is single-dataset, single-sensor, and single-architecture. The
  protocol is reusable; the specific verdicts are bounded to this setting.
- No state-of-the-art, universal, or deployment-readiness claim is made.

## Licenses and citation

Code (`experiments/`, `scripts/`, `figures/*.py`, `verify_artifact.py`) is
released under the MIT License; see `LICENSE`. Results, derived tables,
figures, and documentation are released under CC BY 4.0; see `LICENSE-DATA`.
The MFPT source data remain under their original terms.

Cite the archived artifact with the DOI recorded in `CITATION.cff` once the
Zenodo deposit is published. Until then, cite the manuscript.
