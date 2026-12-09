# RINSE – Reciprocal-space INvariant Spectral Embedding

RINSE computes rotationally invariant descriptors of crystalline materials
by projecting the intensity-weighted reciprocal lattice onto a combined radial
and angular basis (analogous to SOAP, but working entirely in reciprocal space).

## Descriptor formulation

For a crystal, all reflections $\mathbf{G}_{\mathrm{hkl}}$ within a resolution cutoff
(default $\sin{\theta}/\lambda \leq 0.35 Å^{-1}$, i.e. $|\mathbf{G}| \leq 0.70 Å^{-1}$) are enumerated.
Each reflection is assigned an intensity $\mathrm{I}(\mathbf{G}) = \lvert\mathrm{F}(\mathbf{G})\rvert^{2}$ from the
structure factor calculated via cctbx direct summation with 
X-ray form factors by default. Isotropic and anisotropic displacement parameters are read from
the CIF by default. The resolution-dependent intensity envelope is removed at the power-spectrum
level by **monopole (*l* = 0) normalisation**, which divides each radial level by its
spherically-averaged scattering power. 

The expansion coefficients are:

$$
A_{nlm} = Σ_\mathbf{G}  I(\mathbf{G}) · R_n(|\mathbf{G}|) · Y_l^m(\hat{\mathbf{G}})
$$

and the rotationally invariant power spectrum is:

$$
p_{nl} = Σ_m \lvert A_{nlm}\rvert^{2}
$$

Because the intensity field is centrosymmetric if anomalous dispersion is not considered, only even *l*
contributes. By default, RINSE also drops the monopole (*l* = 0) and quadrupole
(*l* = 2) terms. Default parameters give an **16 × 8 = 128-element** descriptor:

| Axis | Values | Count |
|------|--------|-------|
| Radial (*n*) | 0, 1, …, 15 | 16 |
| Angular (*l*) | 4, 6, 8, …, 18 (even only) | 8 |

## Installation

Python 3.8 is supported when RINSE is installed into an existing environment
that provides `cctbx` (such as Olex2). On Python 3.8, `cctbx-base` is not
installed by RINSE because its current PyPI builds require Python 3.9 or newer.

### From source (requires `uv`)

```bash
# Clone
git clone https://github.com/DuMOCC-Group/rinse-descriptor.git
cd rinse-descriptor

# Install uv (if not already available)
curl -Ls https://astral.sh/uv/install.sh | sh

# Install all dependencies
uv sync

# Open the interactive demo
uv run marimo edit demo.py
```

### From PyPI

```bash
pip install rinse-descriptor
# or
uv add rinse-descriptor
```

## Command-line interface

The `rinse` command computes descriptors directly from crystallographic files.
It accepts CIF, RES/INS, and measured reflection-list (`.hkl`) inputs.

```bash
# One structure; prints a flat 128-value descriptor
rinse mystructure.cif

# Several structures; prints one result per input
rinse structure_1.cif structure_2.res

# Include a deterministic locality-sensitive hash
rinse mystructure.cif --hash --hash-words 3

# Write machine-readable output
rinse mystructure.cif --output-format json

# Save the descriptor beside the input as mystructure.npy
rinse mystructure.cif --output-format npy

# Compare against a reference using cosine distance instead of Euclidean distance
rinse structure_1.cif structure_2.res --compare reference.cif --compare-metric cosine
```

Use `--help` to see all options and their defaults:

```bash
rinse --help
rinse --version
```

By default, the CLI uses X-ray form factors, monopole and L2 normalisation,
and returns a flattened 128-element descriptor. Use `--no-flatten` to return
the radial-by-angular matrix instead. `--compare` reports Euclidean distance
by default; `--compare-metric` supports `euclidean` and `cosine`. Common
options include:

```bash
# Change descriptor resolution and radial basis
rinse mystructure.cif --n-max 12 --l-max 48 --radial-basis lin_gaussian

# Use unit scattering factors (one per atom)
rinse mystructure.cif --form-factor unit

# Use electron or neutron form factors
rinse mystructure.cif --form-factor electron
rinse mystructure.cif --form-factor neutron

# Exclude hydrogen and deuterium from structure calculations
rinse mystructure.cif --exclude-hydrogen

# Disable normalisation options
rinse mystructure.cif --no-monopole-normalisation --no-l2
```

`--exclude-hydrogen` excludes hydrogen and deuterium from every structure,
including the `--compare` reference. It cannot be used with measured `.hkl`
inputs, whose intensities already include all atomic contributions.

Measured `.hkl` files require a cell and space group. The cell can be read
from a CIF/RES/INS file or supplied as six comma-separated values:

```bash
rinse measured.hkl --cell mystructure.cif
rinse measured.hkl --cell "5.64,5.64,5.64,90,90,90" --space-group "F m -3 m"
```

## Quick start

### From a CIF file

```python
from rinse_descriptor import RinseParams, descriptor, descriptor_many

# Single structure → 1-D feature vector
x = descriptor("mystructure.cif")
print(x.shape)  # (128,)

# Return the 2-D power-spectrum matrix instead
params = RinseParams(flatten=False)
x_mat = descriptor("mystructure.cif", params=params)
print(x_mat.shape)  # (16, 8)

# Batch of structures → (N, 128)
structures = ["structure_1.cif", "structure_2.cif"]
X = descriptor_many(structures)
print(X.shape)  # (2, 128)
```

### From a loaded cctbx structure

```python
from rinse_descriptor import descriptor, load_cif

xrs = load_cif("mystructure.cif")
x = descriptor(xrs)
print(x.shape)  # (128,)
```

### From a hkl file and unit cell

```python
from rinse_descriptor import descriptor_from_hkl

# Unit-cell parameters are (a, b, c, alpha, beta, gamma), with lengths in Å
# and angles in degrees.
cell = (5.64, 5.64, 5.64, 90, 90, 90)
x = descriptor_from_hkl(
    "mydata.hkl",
    cell,
    space_group="F m -3 m",
)
print(x.shape)  # (128,)
```

The `.hkl` file should contain measured intensities (`h k l I sigma`). Supply
the correct space group for the crystal; if omitted for a bare unit cell, it
defaults to `P 1`. You can also pass a `.cif`, `.res`, or `.ins` file as the
second argument to read both the unit cell and space group from that file.

### Custom parameters

```python
from rinse_descriptor import RinseParams, descriptor

params = RinseParams(
    n_max=16,                       # radial shells (n = 0 … 15)
    l_max=20,                       # angular levels (gives l = 4,6,...,18 by default)
    radial_scale=0.3,               # per-shell scale in Å⁻¹ (resolution cutoff is derived)
    radial_basis="cv_gaussian",  # or "lin_gaussian"
    monopole_normalisation=False,    # optional: disable the default monopole (ℓ=0) envelope removal
)
x = descriptor("mystructure.cif", params=params)
```

### Form factors

```python
from rinse_descriptor import descriptor

# Electron scattering factors; descriptor weights are still intensities I = |F|²
x = descriptor("mystructure.cif", form_factor_type="electron")

```

Available `form_factor_type` values: `"xray"` (default), `"electron"`, `"neutron"`,
and `"unit"` (a constant scattering factor of 1 per atom).

## Locality-sensitive hashing

RINSE provides a **deterministic locality-sensitive hash** that converts descriptor vectors into short, pronounceable strings (proquints) for quick similarity comparisons and indexing.

### Basic usage

```python
from rinse_descriptor import descriptor, descriptor_hash

x = descriptor("mystructure.cif")
hash_str = descriptor_hash(x)
print(hash_str)  # e.g., "lusab"

# Generate longer hashes with more words (each word = 16 bits)
hash_str = descriptor_hash(x, n_words=5)
print(hash_str)  # e.g., "lusab-babad-gutih-tugad-mudof"
```

### Algorithm

The hash is computed using **PCA-based SimHash**:

1. **Project** the descriptor vector onto the first *n* principal components (PCA model precomputed from the CSD and bundled with the package)
2. **Binarize** each projection coefficient by its sign: `bits[i] = (projection[i] > 0)`
3. **Encode** each 16-bit chunk as a five-character **proquint** word (`CVCVC` pattern using consonants for 4-bit values and vowels for 2-bit values)

By default, `n_words=1` produces a single 5-character word encoding 16 hash bits. Structurally similar crystals produce similar hash bits and thus identical or nearby proquint strings.

### Properties

- **Deterministic**: The same descriptor always produces the same hash
- **Locality-sensitive**: Similar descriptors map to similar hash bits
- **Pronounceable**: Uses the proquint encoding (`babab`, `zuzuz`, etc.) for human-readability
- **PCA-based**: Uses learned principal components from the Cambridge Structural Database rather than random projections

### Decode hash to bits

```python
from rinse_descriptor import descriptor_hash, hash_to_bits
import numpy as np

hash_str = descriptor_hash(x, n_words=3)
bits = hash_to_bits(hash_str)
print(bits.shape)  # (48,) — 3 words × 16 bits/word
print(bits.dtype)  # bool
```

### Custom PCA model

To use your own PCA model (e.g., trained on a different dataset):

```python
hash_str = descriptor_hash(x, n_words=5, pca_file="my_pca_components.json")
```

The JSON file must contain `"components"` (2-D array) and `"mean"` (1-D array) keys.

### Experimental supervised 32-bit model

An experimental supervised projection is included at
`python/rinse_descriptor/data/supervised_simhash_components.json`. To use it,
pass the file through the existing `pca_file` argument:

```python
hash_str = descriptor_hash(
    x,
    n_words=2,
    pca_file="python/rinse_descriptor/data/supervised_simhash_components.json",
)
```

Only the first 32 bits (two words) are supervised; longer hashes append the
original PCA projections. In five-fold nested validation grouped by connected
structure families, the supervised hash gave sensitivity 97.12% and specificity
95.62%, versus 97.00% and 95.48% for the existing 32-bit PCA hash. The estimated
Youden-index improvement was 0.0026, with a family-cluster bootstrap 95% interval
of [-0.0095, 0.0157]. Since that interval includes no improvement, the supervised
model remains opt-in and does not replace the default.

The model can be regenerated from the labeled comparison set and full CSD
descriptor pickle with `tools/train_supervised_simhash.py`; use `--validate` to
run the nested evaluation before writing the model.

### Exact-match supervised model

The training tool also supports a zero-Hamming-distance target for same-labeled
pairs. It selects the distance-penalty weight using nested validation of exact
hash matches and writes a separate
`python/rinse_descriptor/data/supervised_simhash_zero_same_components.json`
model, leaving the earlier supervised model and default unchanged. Exact matching
is not achievable for every labeled pair: same-pair transitivity already forces
421 CASE2 pairs to share a bin, and the trainer reports that conflict count.
On the current nested family-grouped validation, the zero-distance model's
exact-bin sensitivity was 20.09% (specificity 100.00%), compared with 22.42%
(99.97%) for the existing 32-bit PCA hash. The exact-bin Youden difference had
a family-cluster bootstrap 95% interval of [-0.0412, -0.0042]. Thus, explicitly
targeting zero distance did not improve exact-bin classification on this data;
the model is retained as an experiment, not a recommended replacement.

### Supervised 16-bit hash

The trainer also supports a one-word model selected for best-radius Youden J.
To keep the selected transitivity policy, pass `--conflicts-as-different`; this
relabels every pair in a conflicting same-pair component as different. This
model does not impose exact equality on same pairs. Validate and generate it with:

```bash
uv run tools/train_supervised_simhash.py \
  --pairs path/to/2020-SameDifferent-rinse.pkl \
  --csd-descriptors csd_descriptors.pkl \
  --n-bits 16 \
  --conflicts-as-different \
  --validate
```

The output is
`python/rinse_descriptor/data/supervised_simhash_16bit_components.json`. Use it
with `descriptor_hash(..., n_words=1, pca_file=...)`. Its validation metrics
report the best Hamming-radius classifier; a hash alone does not apply that
classification radius. Five-fold nested family-grouped validation selected a
radius of 3 in every fold. On the conflict-adjusted labels, sensitivity and
specificity were 92.20% and 89.54% (Youden J 0.817), versus 90.50% and 86.82%
(J 0.773) for the 16-bit PCA hash. The family-cluster bootstrap 95% interval
for the Youden improvement was [0.0103, 0.0724]. Exact-bin performance was
lower than PCA (35.66% vs 44.38% same sensitivity), so this model is for
radius-based comparison, not exact bin equality. The full-descriptor cosine
threshold remained stronger (97.91% sensitivity, 92.38% specificity).

## Development

```bash
# Run tests
uv run pytest tests/ -v

# Run benchmarks
uv run pytest benchmarks/ --benchmark-only -v

# Lint / format
uv run ruff check python/ tests/
uv run ruff format python/ tests/
uv run mypy python/rinse_descriptor/
```

### Pre-commit hooks (recommended)

This repository includes a `.pre-commit-config.yaml` that runs:

- On commit: `ruff check --fix` and `ruff format` for staged Python files.
- On push: full `ruff check`, `mypy`, and `pytest`.

Install and run once:

```bash
uv sync --group dev
uv run pre-commit install --hook-type pre-commit --hook-type pre-push
uv run pre-commit run --all-files
```

## Project structure

```
rinse-descriptor/
├── python/rinse_descriptor/  # Python package
│   ├── __init__.py        # Public API: descriptor(), descriptor_many(), descriptor_hash(), hash_to_bits()
│   ├── _crystal.py        # CIF loading into cctbx xray.structure objects
│   ├── _structure_factors.py  # cctbx structure factor calculation
│   ├── _radial_basis.py   # smooth-shell radial bases (index-anchored)
│   ├── _descriptor.py     # Power spectrum computation
│   ├── _hash.py           # Locality-sensitive hashing via PCA-based SimHash
│   └── data/
│       └── pca_components.json  # Precomputed PCA model for hashing
├── tests/                 # pytest test suite
├── benchmarks/            # pytest-benchmark suite
├── .github/workflows/ci.yml
└── pyproject.toml
```
