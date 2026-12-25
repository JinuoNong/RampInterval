# Reproducibility Guide (RampInterval)

Run all commands from the repository root. Source kernels live in `src/`, Python scripts and verifiers live in `scripts/`, and recorded outputs live in `results/`. Replay commands below write new outputs into a fresh directory under `tmp/` so recorded results under `results/` remain untouched.

## 1. Offline Verification (No External Datasets Required)

Requires only Python 3.9+ standard library. These commands verify recorded logs, recompute medians, sampling indices, band boundaries, and error certificates for `e019`–`e025`, and run exact mathematical proofs/self-tests:

```bash
python3 scripts/verify_e019_e023.py --self-test
python3 scripts/verify_e019_e023.py
python3 scripts/verify_e024.py --self-test
python3 scripts/verify_e024.py
python3 scripts/verify_e025.py
python3 scripts/check_e019_minimax.py --self-test
python3 scripts/check_e019_positive.py --self-test
```

## 2. Build & C++ Self-Tests (Linux x86-64, GCC C++17)

The paper's CPU experiments were run on dual Intel Xeon Gold 6326 processors (32 physical cores, 251 GiB RAM, 16 threads per batch, Ubuntu Linux, GCC 9.4.0) and GPU experiments on an NVIDIA A100-SXM4-40GB (CUDA SM80). If your CPU does not support AVX-512 / Ice Lake instructions, replace `-march=icelake-server` with `-march=native`.

```bash
set -euo pipefail
ulimit -c 0
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR/ramp_canon"
RAMP_OUT=$(mktemp -d "$PWD/tmp/ramp-replay.XXXXXXXX")
export RAMP_OUT
mkdir -p "$RAMP_OUT"/{bin,e019,e020,e021,e022,e023,e024,e025,smoke}
BIN="$RAMP_OUT/bin"
D="$TMPDIR/ramp_canon"
CPU=0-15

# Mathematical minimax & arbitrary-positive checks
python3 scripts/check_e019_minimax.py --out "$RAMP_OUT/e019/minimax.json"
python3 scripts/check_e019_positive.py --out "$RAMP_OUT/e019/positive.json"

# Compile & self-test core C++17 benchmarks
FLAGS=(-O3 -std=c++17 -march=icelake-server -Wall -Wextra -Werror)
g++ "${FLAGS[@]}" -fopenmp src/ramp_e019_joint.cpp -o "$BIN/joint"
g++ "${FLAGS[@]}" -pthread src/ramp_e014_vartau_general_bench.cpp -o "$BIN/general"
g++ "${FLAGS[@]}" -pthread src/ramp_e018_reviewer_controls.cpp -o "$BIN/cached"
g++ "${FLAGS[@]}" -pthread src/ramp_e012_fair_static_bench.cpp -o "$BIN/static"
g++ "${FLAGS[@]}" -pthread src/ramp_e013_prec_cyc_dyn_bench.cpp -o "$BIN/prec_dyn"
g++ "${FLAGS[@]}" -pthread src/ramp_e015_radix_adaptive_bench.cpp -o "$BIN/radix_auto"

for name in joint general cached; do
  taskset -c "$CPU" "$BIN/$name" --self-test
done
```

## 3. Preparing Canonical Datasets

Place public read-only inputs under `data/`:

1. **ClickBench**: Download the first five 1M-row shards (`hits_0.parquet` through `hits_4.parquet`) from ClickHouse's `hits_compatible/athena_partitioned` into `data/clickbench/`.
2. **AARHUS-BOOKS**: Place `AARHUS-BOOKS_2013.dat.gz` and `AARHUS-BOOKS_2013_20k.qry` (and optionally the 100k query set) from the public HINT benchmark into `data/hint_benchmarks/`.
3. **TPC-H**: Generated automatically via DuckDB `CALL dbgen(sf=1)` (and `sf=5` for 30M scaling) inside `scripts/datasets.py`.

Required Python packages for dataset generation and SQL evaluation: `numpy`, `pyarrow`, `duckdb==1.5.6`.

```bash
taskset -c "$CPU" python3 scripts/datasets.py
# Optional checksum verification against recorded canonical inputs:
(cd "$D" && sha256sum -c "$PWD/results/e024/inputs.sha256")
```

## 4. Building the DuckDB Extension (`e020` / Table 7)

Place DuckDB's C extension API headers (`duckdb.h`, `duckdb_extension.h`) and `append_extension_metadata.py` (supporting `--abi-type C_STRUCT`) in `$TMPDIR/duckdb_capi`:

```bash
CAPI="$TMPDIR/duckdb_capi"
EXT="$TMPDIR/ramp_interval.duckdb_extension"
mkdir -p "$TMPDIR"/{duckdb_tmp,duckdb_home,duckdb_ext}
g++ -O3 -march=icelake-server -std=c++17 -shared -fPIC -pthread   -Wall -Wextra -Wno-missing-field-initializers -I"$CAPI"   src/ramp_duckdb_ext.cpp -o "$TMPDIR/libramp_interval.so"
python3 "$CAPI/append_extension_metadata.py"   -l "$TMPDIR/libramp_interval.so" -n ramp_interval -o "$EXT"   -p linux_amd64 -dv v1.2.0 -ev v0.1.0 --abi-type C_STRUCT
```

## 5. Replaying Benchmarks

### Core e019–e025 Suite (Tables 2, 6, 7, 10b & Generalized Verification)

```bash
taskset -c "$CPU" "$BIN/joint" "$D" > "$RAMP_OUT/e019/joint_v2.log"
taskset -c "$CPU" python3 scripts/run_e020_sql.py --include-q3
{
  taskset -c "$CPU" "$BIN/general" verify 16 "$D/cb_global.bin" CB_Global_200k
  taskset -c "$CPU" "$BIN/general" verify 16 "$D/books_20k.bin" AARHUS_BOOKS_20k
} > "$RAMP_OUT/e021/verify.log"
{
  taskset -c "$CPU" "$BIN/cached" cached_tausweep 16 "$D/cb_global.bin" CB_Global_200k rel 200000
  taskset -c "$CPU" "$BIN/cached" cached_tausweep 16 "$D/cb_sess.bin" CB_Sess_200k rel 200000
  taskset -c "$CPU" "$BIN/cached" cached_tausweep 16 "$D/books_20k.bin" AARHUS_BOOKS_20k rel 20000
  taskset -c "$CPU" "$BIN/cached" cached_tausweep 16 "$D/tpch_global.bin" TPCH_Global_50k rel 50000
} > "$RAMP_OUT/e022/cached.log"
taskset -c "$CPU" "$BIN/joint" "$D" --matched > "$RAMP_OUT/e023/matched.log"
taskset -c "$CPU" "$BIN/joint" "$D" --packed > "$RAMP_OUT/e024/packed.log"
taskset -c 0 "$BIN/cached" dyn_capacity > "$RAMP_OUT/e025/dyn.log"

python3 scripts/verify_e019_e023.py --root "$RAMP_OUT"
python3 scripts/verify_e024.py --root "$RAMP_OUT"
python3 scripts/verify_e025.py --root "$RAMP_OUT/e025"
```

### Static, Warm, Precision, Routing, and GPU Suites (`e012`–`e018`)

```bash
python3 scripts/run_e012.py   # Static cold & warm joins (Tables 3 & 4a)
python3 scripts/run_e013.py   # Precision tiers, CPU cycles, dynamic maintenance (Tables 9 & 10a)
python3 scripts/run_e014.py   # DurationFenwickRamp runtime thresholds & Q5-Q7 (Table 5, Fig. 6)
python3 scripts/run_e015.py   # ShiftRadix & RampJoin-Auto cold routing (Table 4b, Fig. 5)
python3 scripts/run_e017_gpu.py  # A100 CUDA double-double kernels (Table 8a)
python3 scripts/run_e018.py      # Warp-cooperative GPU scans & CPU controls (Table 8b, Figs. 7-8)
```
