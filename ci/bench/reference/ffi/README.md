# Rust FFI adapters

Three crates.io wrappers and the raw bindgen layer, measured against the same
corpus rows as `capi_bench.cpp`. Each binary prints one TSV data row with the
same 24 columns as `symtree-bench --format tsv`, so the outputs concatenate
under one header. Every measured mode gets two warmup passes over the first
`--warmup` percent of rows, and the output checksum reduction sits inside the
timed region.

| Binary | Crate | Feature coverage |
|---|---|---|
| `catboost-sys-bench` | `catboost-sys 0.1.6` | float, categorical, text |
| `catboost-rs-bench` | `catboost-rs 0.1.8` | float, categorical |
| `catboost-portable-bench` | `catboost-portable 0.1.2` | float, categorical |
| `catboost-rust-bench` | `catboost-rust 0.4.0` | float, categorical, text |

`catboost-rs` and `catboost-portable` have no text entry point and return one
value per row, so run them only on scalar cases without text. `catboost-sys`
and `catboost-rust` cover the entire corpus.

The adapters read `manifest.toml` next to `rows.tsv` for the categorical and
text positions. Input preparation (splitting floats, categories and text,
building `CString`s) happens before the timer; the timed call still hashes
categories and tokenizes text, exactly as the wrapper does. `catboost-sys`
also builds the pointer vectors inside the timer, because a raw caller has no
wrapper to do it.

## Build

The adapters need the CatBoost C API shared library that the other reference
adapters use, plus `libclang` for `bindgen`. The headers are bundled in
`catboost-sys`, so only the linker and runtime search paths are set:

```bash
export LIBCLANG_PATH=/path/to/libclang  # directory with libclang.so
export CPATH=$(gcc -print-file-name=include)  # C headers for libclang
export CATBOOST_LIB=/path/to/capi       # contains libcatboostmodel.so

cd ci/bench/reference/ffi
LIBRARY_PATH="$CATBOOST_LIB" CATBOOST_VERSION=1.2.10 ./build.sh
```

`./build.sh` stages the workspace at a fixed per-user root and sets
`--remap-path-prefix=<root>=/symtree`, so the checkout path cannot change
crate metadata, sections or hot loops between builds.

`Cargo.lock` pins the resolved versions, including the transitive
`catboost-sys` and `catboost-portable-sys` builds, so a rebuild resolves the
same crates as the published run.

`CATBOOST_VERSION` makes `catboost-rust` download the same CatBoost release as
the C++ and Python adapters. Leave it unset to use the crate default (1.2.8).

## Run

```bash
LD_LIBRARY_PATH="$CATBOOST_LIB" ./target/release/catboost-sys-bench \
    --model corpus/v1/many-trees/model.cbm \
    --rows-file corpus/v1/many-trees/rows.tsv \
    --case many-trees --depth 6 --rows 100000 --reps 5
```

`catboost-sys` and `catboost-rs` load `libcatboostmodel.so` from
`$CATBOOST_LIB`. `catboost-rs` and `catboost-portable` return one value per row,
so their adapters reject a multiclass model; `catboost-sys` and `catboost-rust`
expose the whole vector and sum every class. `catboost-rust`'s build script copies its downloaded library
to `target/release`, so run it with `LD_LIBRARY_PATH=target/release` unless the
loader finds that copy already. The binaries are `bench` targets, not part of
the product, and `ci/local-gates.sh` does not build them.

## catboost-portable 0.1.2 does not link as published

`catboost-portable-sys 0.1.2` ships `libs.tar` compressed with XZ but its build
script decodes it with `zstd::Decoder` and ignores the error. The current
comparison links against the shared CatBoost library supplied via `LIBRARY_PATH`
in the build above and `LD_LIBRARY_PATH` at runtime. Without a shared library
on the link path, the link step fails with `unable to find library -lcatboostmodel`.
To use the bundled library instead:

1. Start `cargo build --release`; it fails at the link step.
2. Read the `catboost-portable-sys-*/out/libs` path from the error and extract
   the archive there:

   ```bash
   tar -xJf "$(find ~/.cargo/registry/src -path '*/catboost-portable-sys-0.1.2/libs.tar' | head -n1)" \
       -C target/release/build/catboost-portable-sys-*/out/libs
   ```

3. Re-run `cargo build --release` and point `LD_LIBRARY_PATH` at that `libs`
   directory.
