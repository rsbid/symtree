# Category hash reuse benchmark

The production-scale benchmark prepares `Features` before timing its prediction
loop, so it measures the inference kernel, not category hashing. This separate
benchmark measures what `CatHash` changes: building rows from strings versus
reusing precomputed hashes, and the end-to-end cost when the row is scored by a
real model.

The harness lives in `ci/bench/src/bin/cat_hash.rs` inside the standalone
benchmark workspace. It does not add a dependency to the core crate, and the
existing benchmark results and scripts are unchanged.

## Build and run

```bash
bash ci/bench/build.sh --bin cat_hash
taskset -c 2 ./ci/bench/target/release/cat_hash \
    --rows 8192 --reps 5 --format tsv > /tmp/cat-hash.tsv
```

`--format table` prints a readable table; the default corpus for scoring is
`corpus/v1` (or `../../corpus/v1` when run from `ci/bench`), and `--corpus DIR`
points it elsewhere. The harness verifies equality itself: build configurations
compare the first and last built row between the two variants, scoring compares
every source row's `Features` debug value and prediction bits (plus the timed
checksums), and the `verified` column and table footer report the result. Every
run in [`results/`](results/) has `verified=true` for all rows.

## What is measured

### Row building (`string-build` / `hashed-build`)

Each configuration has 1, 8, 32 or 128 categories, values of 8, 32 or 128 bytes,
and a requested repeat share of 0, 50, 90 or 100 percent. The number of shared
categories is rounded to the nearest integer as `(categories * percent + 50) /
100`; the actual share after rounding is printed in the table, including the
cases where 1 category rounds to 0 or 100 percent and where 90 percent of 8 or
32 categories is not exact.

Unique values are generated deterministically before timing and are hashed
inside the timed loop in both variants. The shared value is hashed once before
timing for `hashed-build` and reused as a `CatHash`; `string-build` hashes it on
every row through the same two steps (`CatHash::new` + `Features::cat_hash`)
that `Features::cat` performs. Both variants build the same number of values in
the same order with the same `Features::new()` allocation strategy, pass the
input and built row through `black_box`, and alternate 1,024-row blocks within
each timestamped repetition so CPU frequency drift hits both variants equally.
Two warmup passes run before five repetitions.

### End-to-end scoring (`string-end-to-end` / `hashed-end-to-end`)

The 12 corpus models with categorical or text features keep their real flat
feature layouts and rows. Category values that occur more than once in a
model's source rows are shared: the hashed variant computes those `CatHash`
values before timing. Values that occur once are hashed inside the timed loop
in both variants. Each row is built with floats, categories and text in model
order and scored through one reusable `Model::scorer()` handle; scalar models
sum their score and multiclass models sum absolute class values into a
checksum. The two checksums must match bit for bit.

### Preparation cost

Preparation is timed separately and is not included in the per-row numbers.
One pass of hashing the shared value(s) is repeated and medianed; the result is
reported as `prep_ns` for the whole set and `prep_per_hash_ns` per prepared
value. In the build matrix there is one shared value per configuration; in the
scoring cases there are 4-25 distinct shared values.

## Results

Measured on 2026-12-30 with `rustc 1.99.1` on a 12th Gen Intel Core i9-12900H,
pinned with `taskset -c 2`, rows = 8192, reps = 5, warmup = 10 percent. The
host was on the `powersave` governor with no fixed frequency cap (113 samples,
3.90-4.78 GHz, median 4.41 GHz), so absolute times are specific to this run;
`string / hashed` is the paired ratio measured in the same process. Raw data:
[`results/2026-12-30-i9-12900h.tsv`](results/2026-12-30-i9-12900h.tsv) and
[`results/2026-12-30-i9-12900h.toml`](results/2026-12-30-i9-12900h.toml).

`string / hashed` above 1 means the pre-hashed variant is faster. For short
8- and 32-byte categories the hash is small next to `Features` vector growth
and allocation, so the ratio stays near 1 and cells below 1 are run-to-run
variation; the saving becomes clear with 128-byte values and many shared
categories, reaching 2.727x at 128 categories x 128 bytes x 100 percent shared.
End-to-end scoring is dominated by tree inference, so the ratio stays within
1.028x; pre-hashing costs only 2-2.4 ns per distinct shared value.

### Row building

| categories | bytes | repeat requested | actual | string ns/row | hashed ns/row | string rows/s | hashed rows/s | string / hashed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0% | 0.000% | 24.224 | 24.459 | 41,281,167 | 40,884,527 | 0.990 |
| 1 | 8 | 50% | 100.000% | 23.866 | 24.022 | 41,900,241 | 41,627,751 | 0.993 |
| 1 | 8 | 90% | 100.000% | 23.564 | 23.627 | 42,437,900 | 42,324,150 | 0.997 |
| 1 | 8 | 100% | 100.000% | 23.484 | 23.146 | 42,582,478 | 43,204,199 | 1.015 |
| 1 | 32 | 0% | 0.000% | 23.795 | 23.671 | 42,025,213 | 42,245,662 | 1.005 |
| 1 | 32 | 50% | 100.000% | 23.451 | 23.466 | 42,641,526 | 42,614,819 | 0.999 |
| 1 | 32 | 90% | 100.000% | 25.746 | 25.450 | 38,841,138 | 39,292,165 | 1.012 |
| 1 | 32 | 100% | 100.000% | 23.690 | 23.726 | 42,212,487 | 42,147,333 | 0.998 |
| 1 | 128 | 0% | 0.000% | 28.430 | 28.633 | 35,174,045 | 34,924,311 | 0.993 |
| 1 | 128 | 50% | 100.000% | 28.098 | 26.977 | 35,589,291 | 37,068,209 | 1.042 |
| 1 | 128 | 90% | 100.000% | 26.334 | 25.045 | 37,973,005 | 39,927,981 | 1.051 |
| 1 | 128 | 100% | 100.000% | 26.268 | 24.994 | 38,068,931 | 40,009,143 | 1.051 |
| 8 | 8 | 0% | 0.000% | 92.263 | 91.639 | 10,838,537 | 10,912,348 | 1.007 |
| 8 | 8 | 50% | 50.000% | 80.088 | 80.514 | 12,486,271 | 12,420,130 | 0.995 |
| 8 | 8 | 90% | 87.500% | 83.268 | 83.283 | 12,009,445 | 12,007,290 | 1.000 |
| 8 | 8 | 100% | 100.000% | 85.896 | 89.507 | 11,642,009 | 11,172,334 | 0.960 |
| 8 | 32 | 0% | 0.000% | 86.494 | 86.915 | 11,561,532 | 11,505,511 | 0.995 |
| 8 | 32 | 50% | 50.000% | 68.140 | 66.961 | 14,675,717 | 14,934,075 | 1.018 |
| 8 | 32 | 90% | 87.500% | 89.678 | 89.180 | 11,150,964 | 11,213,337 | 1.006 |
| 8 | 32 | 100% | 100.000% | 95.869 | 92.046 | 10,430,864 | 10,864,082 | 1.042 |
| 8 | 128 | 0% | 0.000% | 143.230 | 144.632 | 6,981,783 | 6,914,102 | 0.990 |
| 8 | 128 | 50% | 50.000% | 147.318 | 124.326 | 6,788,043 | 8,043,398 | 1.185 |
| 8 | 128 | 90% | 87.500% | 141.532 | 96.172 | 7,065,535 | 10,398,011 | 1.472 |
| 8 | 128 | 100% | 100.000% | 137.895 | 88.829 | 7,251,883 | 11,257,578 | 1.552 |
| 32 | 8 | 0% | 0.000% | 224.368 | 224.243 | 4,456,954 | 4,459,455 | 1.001 |
| 32 | 8 | 50% | 50.000% | 210.400 | 208.837 | 4,752,842 | 4,788,429 | 1.007 |
| 32 | 8 | 90% | 90.625% | 199.255 | 206.929 | 5,018,700 | 4,832,576 | 0.963 |
| 32 | 8 | 100% | 100.000% | 212.626 | 221.024 | 4,703,101 | 4,524,405 | 0.962 |
| 32 | 32 | 0% | 0.000% | 244.909 | 245.151 | 4,083,155 | 4,079,119 | 0.999 |
| 32 | 32 | 50% | 50.000% | 249.857 | 256.022 | 4,002,288 | 3,905,921 | 0.976 |
| 32 | 32 | 90% | 90.625% | 199.813 | 215.769 | 5,004,669 | 4,634,583 | 0.926 |
| 32 | 32 | 100% | 100.000% | 224.780 | 229.661 | 4,448,794 | 4,354,239 | 0.979 |
| 32 | 128 | 0% | 0.000% | 548.732 | 546.720 | 1,822,385 | 1,829,091 | 1.004 |
| 32 | 128 | 50% | 50.000% | 482.571 | 380.611 | 2,072,233 | 2,627,353 | 1.268 |
| 32 | 128 | 90% | 90.625% | 457.726 | 243.325 | 2,184,714 | 4,109,731 | 1.881 |
| 32 | 128 | 100% | 100.000% | 452.576 | 223.268 | 2,209,572 | 4,478,921 | 2.027 |
| 128 | 8 | 0% | 0.000% | 657.472 | 673.163 | 1,520,977 | 1,485,523 | 0.977 |
| 128 | 8 | 50% | 50.000% | 610.861 | 634.407 | 1,637,035 | 1,576,274 | 0.963 |
| 128 | 8 | 90% | 89.844% | 570.024 | 555.841 | 1,754,313 | 1,799,076 | 1.026 |
| 128 | 8 | 100% | 100.000% | 583.565 | 591.926 | 1,713,604 | 1,689,401 | 0.986 |
| 128 | 32 | 0% | 0.000% | 750.984 | 775.853 | 1,331,586 | 1,288,905 | 0.968 |
| 128 | 32 | 50% | 50.000% | 708.510 | 730.960 | 1,411,412 | 1,368,064 | 0.969 |
| 128 | 32 | 90% | 89.844% | 588.243 | 604.176 | 1,699,977 | 1,655,147 | 0.974 |
| 128 | 32 | 100% | 100.000% | 594.650 | 562.307 | 1,681,660 | 1,778,388 | 1.058 |
| 128 | 128 | 0% | 0.000% | 1,933.258 | 1,951.175 | 517,261 | 512,512 | 0.991 |
| 128 | 128 | 50% | 50.000% | 1,810.179 | 1,302.134 | 552,432 | 767,970 | 1.390 |
| 128 | 128 | 90% | 89.844% | 1,704.088 | 800.773 | 586,824 | 1,248,793 | 2.128 |
| 128 | 128 | 100% | 100.000% | 1,596.031 | 585.206 | 626,554 | 1,708,800 | 2.727 |

### End-to-end scoring

| model | cat features | prepared hashes | prep ns | prep ns/hash | string ns/row | hashed ns/row | string rows/s | hashed rows/s | string / hashed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cat-onehot` | 3 | 11 | 25.575 | 2.325 | 310.393 | 311.193 | 3,221,721 | 3,213,445 | 0.997 |
| `cat-ctr` | 3 | 17 | 38.351 | 2.256 | 416.482 | 414.928 | 2,401,062 | 2,410,055 | 1.004 |
| `cat-ctr-mean` | 2 | 11 | 24.430 | 2.221 | 393.373 | 396.247 | 2,542,119 | 2,523,677 | 0.993 |
| `cat-ctr-buckets` | 3 | 17 | 37.013 | 2.177 | 445.436 | 451.083 | 2,244,991 | 2,216,886 | 0.987 |
| `cat-combo-ctr` | 3 | 18 | 40.094 | 2.227 | 522.387 | 523.963 | 1,914,289 | 1,908,531 | 0.997 |
| `cat-combo-ctr-depth10` | 6 | 25 | 53.782 | 2.151 | 1,304.714 | 1,307.002 | 766,452 | 765,110 | 0.998 |
| `cat-mixed` | 3 | 18 | 38.839 | 2.158 | 406.574 | 399.794 | 2,459,577 | 2,501,289 | 1.017 |
| `cat-only` | 2 | 10 | 21.782 | 2.178 | 224.199 | 224.814 | 4,460,331 | 4,448,127 | 0.997 |
| `cat-regression` | 2 | 11 | 22.127 | 2.012 | 412.481 | 414.707 | 2,424,354 | 2,411,341 | 0.995 |
| `multiclass-ovr` | 1 | 5 | 11.348 | 2.270 | 236.453 | 230.019 | 4,229,175 | 4,347,464 | 1.028 |
| `text-mixed-bow` | 2 | 8 | 19.134 | 2.392 | 519.828 | 515.646 | 1,923,715 | 1,939,317 | 1.008 |
| `named-features` | 1 | 4 | 9.371 | 2.343 | 439.518 | 436.823 | 2,275,221 | 2,289,257 | 1.006 |

### Preparation cost summary

- one shared hash: 1.842-10.596 ns per hash across 8/32/128-byte values in the build matrix;
- scoring cases: 2.012-2.392 ns per prepared hash, 53.782 ns total for the largest prepared set (25 shared values).
