# CatBoost version matrix

`ci/version-matrix/versions.toml` is the list of CatBoost versions this crate claims to support.
The first and minimum version is `1.2.10`, the version that generated `corpus/v1`.

A release is added only after the full matrix is green: the version is appended to `versions.toml`,
`scripts/version_matrix.py` is run, its raw result is committed, and the matrix in the project
documentation is updated. Until then, the crate does not claim the version.

The list is tested compatibility, not a runtime allowlist. The reader rejects an unknown
container/core version with `UnsupportedError::ContainerVersion`; it does not reject a model because
its `model_info` names a training version outside this list.

## Run

A Python 3.11+ interpreter with `pip` is enough; the script creates its own venv and installs the
exact CatBoost release there. Dependencies are downloaded once per interpreter. The interpreter
must have a wheel for every listed release; point `--python` at a newer CPython when CatBoost drops
an older one.

```bash
python3 scripts/version_matrix.py
```

Useful flags:

```bash
python3 scripts/version_matrix.py --versions 1.2.10   # one release only
python3 scripts/version_matrix.py --venv /path/to/venv --no-install
python3 scripts/version_matrix.py --results /path/to/results
```

For every version the script:

1. generates every case of `corpus/v1` and `corpus/v2` into `target/version-matrix/<version>/` with
   `scripts/gen_corpus.py --output`, so the committed corpus is never modified;
2. runs `cargo test -p symtree --test golden` and `--test cross_format` per case with
   `SYMTREE_CORPUS` pointing at that directory and `SYMTREE_CASE` at the case;
3. writes the per-case status to `ci/version-matrix/results/<date>-<host>.tsv` and the environment
   (Python, numpy, CPU, kernel, baseline) to the `.toml` next to it;
4. prints the markdown table for the project documentation.

Text cases are `.cbm`-only, so their `cross_format` cell is `n/a`; the golden cell still compares
leaf indices and raw/probability values exactly as for every other case.

## Adding a release

1. Append the version to `versions` in `versions.toml`; keep `baseline` pointing at the version that
   generates `corpus/v1`.
2. Run the matrix until every generation, golden and cross-format cell is green.
3. Commit the new result files. If a case fails, fix the reader or do not claim the version — do not
   skip the case.
4. Add the version column to the matrix in the project documentation.
