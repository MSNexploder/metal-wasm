# Benchmark overview

## Store result decoding on 2026-12-22

A separate release probe timed one warmed `Store::call` that echoes an
`(i32, v128, i64)` row per lane. Both library revisions used the same Rust
1.100.1 toolchain and dependencies from `d80b6bd` on the Mac described below.
Each run used five warmups and 101 timed calls per count. Every output was
checked after timing. The table shows the median of four run medians in
microseconds, alternating revision order each run. This exercises the generic
row decoder. The persistent suite uses the separate scalar path.
[Run medians](examples/store-rows-2026-12-22.csv).

| Lanes | Before (`c7aaca9`) | After (`f3fc6d5`) |
| ---: | ---: | ---: |
| 1 | 236.67 | 232.94 |
| 1,000 | 471.98 | 382.75 |
| 10,000 | 2,659.52 | 1,640.71 |

## Full suite on 2026-12-22

All five benchmark modes completed successfully. All returned results or final lane digests matched their native references. The dataset contains **89 result rows across 21 named workloads**. `control_flow` has two input patterns.

## Run and validation

- Code revision: `d80b6bd`.
- Host: Apple M1 Max, 64 GiB RAM, macOS 27.3 (26C62), Xcode 27.3.
- Toolchain: Rust 1.100.1, release benchmark build.
- CPU engines: Wasmtime 52.0.0 and Wasmi 2.0.6. Wasmtime uses `gc-drc` for GC workloads.
- Metal binding: `objc2-metal` 0.3.2. Shader compilation uses safe math and precise floating-point functions.
- The release gate passed all 390 tests, including doctests, with Metal API Validation enabled.
- Benchmarks ran sequentially after tests, with Metal API Validation disabled.

```sh
./scripts/check-release.sh
unset MTL_DEBUG_LAYER
cargo run --locked --release --example compare -- --suite
cargo run --locked --release --example compare
cargo run --locked --release --example compare -- --metal-native-100m
cargo run --locked --release --example compare -- --mix
cargo run --locked --release --example compare -- --control
```

`--suite` includes persistent state and both lifetime variants. The individual feature flags select rows from that suite; they are not additional workloads.

## Reading the results

All tables below use **milliseconds**. The [complete CSV](examples/benchmark-results-2026-12-22.csv) preserves the runner's microsecond values and sample/repetition counts. The benchmark implementation is in [examples/compare.rs](examples/compare.rs).

- **Metal total** includes result allocation, per-lane state setup when applicable, transfers, command submission, synchronization, and result extraction. Persistent calls also include host collection between calls.
- **Metal GPU** is the sum of command-buffer execution times from `GPUStartTime` and `GPUEndTime`. It includes GPU memory access, shader execution, and shader collection. It excludes host work and submission.
- Total and GPU times are separate medians. Their difference estimates host/API costs; it is not an exact breakdown of individual copies or allocations.
- Compilation, CPU instantiation, warmup, input generation, and result verification are outside timing. Persistent reset/init/digest checks are also outside timing.
- Rows use medians of three samples, except simple arithmetic at one invocation (31 samples, 100 repetitions per sample) and 1,000 invocations (11 samples, 10 repetitions). Those repeated measurements are divided by the repetition count.
- `count` means independent invocations for stateless kernels. For persistent/lifetime workloads, it means lanes; each lane makes 16 timed calls. Multiply by 16 for total calls.
- CPU engines make one host call per input on one CPU thread. Stateless feature workloads reuse one CPU instance; stateful cases reset their touched state. Metal initializes independent per-lane instances. `bulk_start` includes per-lane starts on Metal; CPU starts occur during instantiation outside timing.
- Native Rust also uses one CPU thread and can benefit from compiler vectorization. It computes equivalent outputs with local values. In reference, exception, and GC cases it does not reproduce Wasm runtime checks, exception machinery, or collection. It is an optimized algorithm comparison.
- Metal uses the default per-dispatch fuel budget except `lifetime_cycles_unmetered`. CPU engines are not fuel-metered in these measurements.
- **—** means the runner does not measure that combination. Wasmi is omitted for five feature workloads and both lifetime variants because their required features are not supported by this benchmark's Wasmi path. CPU engines are omitted at 100 million invocations. Simple arithmetic does not report GPU-only time.
- Three samples and one host do not establish a precise metering cost, a causal branch-divergence effect, or general Wasm/GPU performance.

## Largest feature-suite counts

Each row below uses that workload's largest configured count. These counts differ between workloads. Compare engines within a row.

The last two columns are CPU time divided by **Metal total**. Values above 1 mean Metal total was faster; values below 1 mean the CPU path was faster.

| Workload | Count | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust | Wasmtime / Metal | Native / Metal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wide_arithmetic | 1,000,000 | 24.18071 | 7.71088 | 263.06888 | 2099.87612 | 251.03300 | 10.9× | 10.4× |
| byte_pages | 1,000,000 | 71.46733 | 35.98388 | 575.84917 | 961.34500 | 375.96850 | 8.06× | 5.26× |
| gc_graph | 100,000 | 268.21054 | 207.91817 | 1747.39279 | — | 216.84208 | 6.52× | 0.808× |
| reference_casts | 1,000,000 | 618.13104 | 76.82088 | 10470.60138 | — | 44.02517 | 16.9× | 0.0712× |
| typed_exceptions | 1,000,000 | 636.53733 | 55.47858 | 1300.25329 | — | 63.11242 | 2.04× | 0.0991× |
| tail_multi_resource | 10,000 | 61.26188 | 2.51537 | 0.67800 | — | 0.13267 | 0.0111× | 0.00217× |
| simd_i32x4 | 1,000,000 | 17.11058 | 0.87875 | 49.08283 | — | 27.00617 | 2.87× | 1.58× |
| dispatch_i64 | 1,000,000 | 19.74512 | 3.30738 | 84.94675 | 411.94100 | 55.66504 | 4.3× | 2.82× |
| float_f64 | 1,000,000 | 23.67679 | 6.42012 | 54.44683 | 203.72058 | 13.04933 | 2.3× | 0.551× |
| stateful_memory | 10,000 | 31.48692 | 0.72200 | 0.76050 | 4.71504 | 0.24079 | 0.0242× | 0.00765× |
| bulk_start | 10,000 | 30.36483 | 0.33779 | 0.64829 | 2.27458 | 0.18167 | 0.0214× | 0.00598× |
| recursive_calls | 1,000,000 | 23.18738 | 6.21304 | 43.13392 | 214.91300 | 10.09046 | 1.86× | 0.435× |
| mutable_table | 1,000,000 | 29.40612 | 1.60233 | 85.19875 | 463.13842 | 36.61996 | 2.9× | 1.25× |
| imported_calls | 1,000,000 | 17.24812 | 1.04554 | 91.87479 | 499.61517 | 72.52617 | 5.33× | 4.2× |
| linked_resources | 10,000 | 29.71254 | 0.56279 | 0.91250 | 4.97688 | 0.48621 | 0.0307× | 0.0164× |
| persistent_state | 10,000 | 9.93017 | 1.52721 | 34.61550 | 56.04438 | 7.97004 | 3.49× | 0.803× |
| lifetime_cycles | 10,000 | 52.32725 | 21.89462 | 1709.43988 | — | 11.27258 | 32.7× | 0.215× |
| lifetime_cycles_unmetered | 10,000 | 50.41096 | 21.26787 | 1709.43988 | — | 11.27258 | 33.9× | 0.224× |

## What this run shows

- At one million invocations, wide arithmetic took 24.18 ms on Metal, 263.07 ms in Wasmtime and 251.03 ms in native Rust.
- At 10,000 lanes, 16 persistent calls per lane took 9.93 ms on Metal, 34.62 ms in Wasmtime and 7.97 ms in native Rust. Fresh stateful memory favored Wasmtime at 0.76 ms versus 31.49 ms on Metal.
- At 100 million inputs, integer mixing took 1,649.32 ms end to end on Metal versus 2,286.43 ms in native Rust. Simple affine arithmetic took 1,618.50 ms on Metal versus 11.51 ms in native Rust.
- The [October run](examples/benchmark-results-2026-10-01.csv) recorded 710.83 ms for integer mixing at that count. GPU time was similar (17.43 ms then and 17.33 ms now). The increase was outside the measured GPU interval. The runs used different code, toolchains and OS versions, so they cannot isolate a cause.

## Workload coverage

| Workload | Operations measured |
| --- | --- |
| affine | `x * 7 + 3`; basic API/transfer overhead at counts 1 through 100 million. |
| integer_mix | 32 unrolled dependent rounds of rotate, XOR, multiply, and add. |
| control_flow | A 32-iteration Wasm loop with if/else. Grouped and mixed use the same input multiset and arithmetic work, with different lane order. |
| wide_arithmetic | 128 dependent rounds of signed/unsigned wide multiplication and 128-bit addition/subtraction. |
| byte_pages | 128 rounds of byte loads, stores, and integer arithmetic in a 261-byte memory with one-byte pages. |
| gc_graph | 64 rounds of struct/array allocation, mutation, and reclamation in a bounded per-lane heap. |
| reference_casts | 32 rounds of reference cast branches, typed dispatch, captured exception rethrow, and external-null checks. |
| typed_exceptions | 32 rounds of typed function dispatch, divergent branches, and payload throws/catches. |
| tail_multi_resource | Tail calls, extended constants, multiple memories, memory64, and table64. |
| simd_i32x4 | 32 rounds of four-lane integer SIMD arithmetic and a lane reduction. |
| dispatch_i64 | 24 rounds of 64-bit arithmetic and indirect calls through four functions. |
| float_f64 | 12 rounds of double-precision multiply/divide/add with branches, then sqrt and saturating conversion. Metal emulates f64. |
| stateful_memory | A fresh per-invocation state with a mutable global, memory cells, and integer arithmetic. |
| bulk_start | Per-lane start work followed by bulk memory operations and arithmetic. |
| recursive_calls | Variable-depth recursive calls with integer arithmetic. |
| mutable_table | Passive elements, table mutation, indirect calls, and integer arithmetic. |
| imported_calls | Integer arithmetic through a separately linked Wasm provider. |
| linked_resources | Imported provider memory, global, and table state, mutated per invocation. |
| persistent_state | 16 calls per lane; each performs 24 arithmetic rounds using a global and four memory cells. |
| lifetime_cycles | 16 calls per lane; each creates/catches/discards 64 GC/exception cycles. Default fuel. |
| lifetime_cycles_unmetered | The same lifetime workload with Metal fuel disabled. |

## Every measured count

All engine times are milliseconds. Persistent/lifetime counts are lanes, with 16 calls per lane. The CSV records `calls_per_lane`, `samples`, and `repeats` explicitly.

### wide_arithmetic

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.30488 | 0.07188 | 0.00033 | 0.00233 | 0.00029 |
| 1,000 | 0.45833 | 0.07396 | 0.26883 | 2.14371 | 0.25567 |
| 100,000 | 3.85696 | 1.63754 | 26.10642 | 208.09429 | 25.05633 |
| 1,000,000 | 24.18071 | 7.71088 | 263.06888 | 2099.87612 | 251.03300 |

### byte_pages

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.41571 | 0.13888 | 0.00062 | 0.00104 | 0.00046 |
| 1,000 | 0.57829 | 0.15650 | 0.58058 | 0.96900 | 0.36704 |
| 100,000 | 10.84142 | 4.92117 | 57.18692 | 95.82312 | 37.85662 |
| 1,000,000 | 71.46733 | 35.98388 | 575.84917 | 961.34500 | 375.96850 |

### gc_graph

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.55079 | 5.24054 | 0.01108 | — | 0.00217 |
| 1,000 | 7.77262 | 6.30975 | 17.45312 | — | 2.13708 |
| 10,000 | 33.95046 | 23.66688 | 174.19604 | — | 21.61712 |
| 100,000 | 268.21054 | 207.91817 | 1747.39279 | — | 216.84208 |

### reference_casts

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.69558 | 0.46000 | 0.00946 | — | 0.00008 |
| 1,000 | 1.89071 | 0.56288 | 10.49688 | — | 0.04325 |
| 100,000 | 67.32117 | 9.32996 | 1039.89992 | — | 4.41254 |
| 1,000,000 | 618.13104 | 76.82088 | 10470.60138 | — | 44.02517 |

### typed_exceptions

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.40229 | 0.13412 | 0.00300 | — | 0.00008 |
| 1,000 | 2.07088 | 0.33375 | 1.30979 | — | 0.06162 |
| 100,000 | 72.47983 | 6.47479 | 128.71592 | — | 6.27517 |
| 1,000,000 | 636.53733 | 55.47858 | 1300.25329 | — | 63.11242 |

### tail_multi_resource

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.45708 | 0.11829 | 0.00008 | — | 0.00004 |
| 1,000 | 16.45533 | 0.25950 | 0.07321 | — | 0.01392 |
| 4,096 | 28.31225 | 1.13016 | 0.29721 | — | 0.05767 |
| 10,000 | 61.26188 | 2.51537 | 0.67800 | — | 0.13267 |

### simd_i32x4

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.21712 | 0.01492 | 0.00012 | — | 0.00012 |
| 1,000 | 0.27542 | 0.01546 | 0.05008 | — | 0.02721 |
| 100,000 | 2.12771 | 0.11704 | 5.07983 | — | 2.71975 |
| 1,000,000 | 17.11058 | 0.87875 | 49.08283 | — | 27.00617 |

### dispatch_i64

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.27825 | 0.04338 | 0.00017 | 0.00046 | 0.00008 |
| 1,000 | 0.30971 | 0.05875 | 0.08750 | 0.41908 | 0.05654 |
| 100,000 | 2.64983 | 0.39808 | 8.40671 | 41.36321 | 5.51004 |
| 1,000,000 | 19.74512 | 3.30738 | 84.94675 | 411.94100 | 55.66504 |

### float_f64

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.52033 | 0.13042 | 0.00012 | 0.00033 | 0.00008 |
| 1,000 | 0.84150 | 0.12875 | 0.06371 | 0.20442 | 0.01288 |
| 100,000 | 3.37808 | 1.16296 | 5.34242 | 20.84267 | 1.28704 |
| 1,000,000 | 23.67679 | 6.42012 | 54.44683 | 203.72058 | 13.04933 |

### stateful_memory

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.30858 | 0.04988 | 0.00017 | 0.00058 | 0.00008 |
| 1,000 | 9.58608 | 0.05838 | 0.07388 | 0.46875 | 0.02408 |
| 4,096 | 18.58879 | 0.28354 | 0.34908 | 2.30300 | 0.10279 |
| 10,000 | 31.48692 | 0.72200 | 0.76050 | 4.71504 | 0.24079 |

### bulk_start

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.30592 | 0.02825 | 0.00012 | 0.00033 | 0.00004 |
| 1,000 | 9.57529 | 0.04075 | 0.06304 | 0.24088 | 0.01842 |
| 4,096 | 20.46554 | 0.16771 | 0.25254 | 0.96329 | 0.07758 |
| 10,000 | 30.36483 | 0.33779 | 0.64829 | 2.27458 | 0.18167 |

### recursive_calls

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.32971 | 0.05208 | 0.00012 | 0.00025 | 0.00004 |
| 1,000 | 0.59354 | 0.09388 | 0.06379 | 0.22133 | 0.01042 |
| 100,000 | 3.78204 | 1.21858 | 4.31262 | 21.22721 | 1.00175 |
| 1,000,000 | 23.18738 | 6.21304 | 43.13392 | 214.91300 | 10.09046 |

### mutable_table

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.27321 | 0.03292 | 0.00021 | 0.00054 | 0.00008 |
| 1,000 | 0.31017 | 0.04062 | 0.08633 | 0.47225 | 0.03583 |
| 100,000 | 3.42308 | 0.22671 | 8.50133 | 46.21212 | 3.75600 |
| 1,000,000 | 29.40612 | 1.60233 | 85.19875 | 463.13842 | 36.61996 |

### imported_calls

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.24563 | 0.01842 | 0.00012 | 0.00058 | 0.00012 |
| 1,000 | 0.44579 | 0.02038 | 0.08867 | 0.49742 | 0.07288 |
| 100,000 | 2.33475 | 0.14650 | 8.66212 | 49.64671 | 7.30546 |
| 1,000,000 | 17.24812 | 1.04554 | 91.87479 | 499.61517 | 72.52617 |

### linked_resources

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.31896 | 0.05112 | 0.00017 | 0.00058 | 0.00008 |
| 1,000 | 9.41171 | 0.05821 | 0.09246 | 0.49912 | 0.05292 |
| 4,096 | 17.03679 | 0.27975 | 0.37146 | 1.98367 | 0.21567 |
| 10,000 | 29.71254 | 0.56279 | 0.91250 | 4.97688 | 0.48621 |

### persistent_state

| Lanes | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.02096 | 0.65133 | 0.00162 | 0.00517 | 0.00117 |
| 1,000 | 4.94288 | 0.24196 | 3.50292 | 5.72950 | 0.81412 |
| 4,096 | 7.19012 | 1.08529 | 13.11238 | 22.63821 | 3.20667 |
| 10,000 | 9.93017 | 1.52721 | 34.61550 | 56.04438 | 7.97004 |

### lifetime_cycles

| Lanes | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.59771 | 6.77742 | 0.16692 | — | 0.00171 |
| 1,000 | 16.01308 | 8.43258 | 168.26371 | — | 1.08833 |
| 4,096 | 26.10379 | 11.92204 | 687.51512 | — | 4.45583 |
| 10,000 | 52.32725 | 21.89462 | 1709.43988 | — | 11.27258 |

### lifetime_cycles_unmetered

| Lanes | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.43242 | 6.50183 | 0.16692 | — | 0.00171 |
| 1,000 | 15.43617 | 8.05325 | 168.26371 | — | 1.08833 |
| 4,096 | 25.80821 | 11.64050 | 687.51512 | — | 4.45583 |
| 10,000 | 50.41096 | 21.26787 | 1709.43988 | — | 11.27258 |

### affine

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.21272 | — | 0.00003 | 0.00005 | 0.00001 |
| 1,000 | 0.22843 | — | 0.02629 | 0.04237 | 0.00007 |
| 1,000,000 | 16.61825 | — | 26.69246 | 43.42238 | 0.09308 |
| 10,000,000 | 161.09754 | — | 268.37792 | 434.43879 | 1.22288 |
| 100,000,000 | 1618.50379 | — | — | — | 11.51246 |

### integer_mix — straight

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.30825 | 0.01129 | 0.03646 | 0.15183 | 0.02338 |
| 1,000,000 | 16.69983 | 0.19254 | 36.75583 | 149.07612 | 23.07371 |
| 10,000,000 | 162.28483 | 1.74175 | 370.07588 | 1497.73317 | 228.49658 |
| 100,000,000 | 1649.32304 | 17.32554 | — | — | 2286.42788 |

### control_flow — grouped

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.29642 | 0.01467 | 0.04158 | 0.21712 | 0.02346 |
| 1,000,000 | 17.14833 | 0.39371 | 40.79921 | 222.66533 | 22.86488 |
| 10,000,000 | 163.94712 | 3.62767 | 407.93358 | 2226.15850 | 229.65738 |
| 100,000,000 | 1633.69821 | 34.71104 | — | — | 2295.74050 |

### control_flow — mixed

| Invocations | Metal total | Metal GPU | Wasmtime | Wasmi | Native Rust |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.24167 | 0.01500 | 0.04183 | 0.23062 | 0.02342 |
| 1,000,000 | 16.82846 | 0.38842 | 41.29238 | 223.67588 | 22.95883 |
| 10,000,000 | 162.92546 | 3.62867 | 411.70796 | 2229.22238 | 229.91725 |
| 100,000,000 | 1634.78104 | 35.42208 | — | — | 2312.99342 |

## Store scalar calls on 2026-11-24

Both revisions ran sequentially on the same Apple M1 Max with macOS 27.2.1,
Xcode 27.2, and Rust 1.100.0. Both used release builds with Metal API Validation
disabled. The baseline was `3e45299`, and the flat scalar path was `114b6cc`.

### Persistent state

Run `cargo run --locked --release --example compare -- --persistent` at each
revision. Each sample executes 16 calls per lane, and every final digest matches
the configured CPU references. Times are medians of three samples in
milliseconds. Metal total includes argument handling, dispatch, synchronization,
and result extraction. GPU time measures the command buffers.
[Raw persistent results for both revisions](examples/persistent-benchmark-results-2026-11-24.csv).

| Lanes | Baseline total | Flat path total | Baseline GPU | Flat path GPU |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4.273 | 3.976 | 0.450 | 0.452 |
| 1,000 | 6.488 | 4.932 | 0.526 | 0.557 |
| 4,096 | 14.315 | 5.994 | 1.198 | 0.637 |
| 10,000 | 28.051 | 8.379 | 2.181 | 2.304 |

### Warmed scalar calls

A separate probe called `Store::call_i32_timed` on a Wasm export that increments
a per-lane global and adds the new count to its input. Each revision ran four
times, alternating which revision ran first. Each run warmed the export before
taking 101 timed calls per lane count. The table reports the median across the
four run medians. It also reports the Rust allocation and reallocation calls
counted during one separately measured Store call in each run. The allocation count covers
the Rust global allocator. Every call's output was verified outside timing.
[Raw scalar probe data](examples/store-scalar-profile-2026-11-24.csv).

| Lanes | Baseline total (µs) | Flat path total (µs) | Baseline allocator calls | Flat path allocator calls |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 197.02 | 197.98 | 12 | 5 |
| 64 | 202.15 | 189.79 | 277 | 5 |
| 1,000 | 317.69 | 196.58 | 4,033 | 5 |
| 10,000 | 1,501.92 | 295.35 | 40,045 | 5 |

The one-lane median was about 198 µs on both revisions. The largest latency
reduction occurred at 10,000 lanes. These results describe the two workloads
on this Mac.
