# Classical Boson Sampling Simulation via Parallel Glynn–Gray Complex Permanent (v2.5)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18993830.svg)](https://doi.org/10.5281/zenodo.18993830)

**Author:** Andrés Sebastián Pirolo (ORCID: [0009-0004-3899-1222](https://orcid.org/0009-0004-3899-1222))  
**Published Preprint (Zenodo Concept DOI):** [10.5281/zenodo.18993830](https://doi.org/10.5281/zenodo.18993830)  
**Repository:** [https://github.com/lctrnc/glynn-gray-complex-permanent](https://github.com/lctrnc/glynn-gray-complex-permanent)  
**Frozen Canonical Source SHA-256:** `1eb2a73bef3b430f9b1036a09fc955f0fca0bd30e916439a2faf27f1cf9fa301`

## Overview

This repository accompanies *Classical Boson Sampling Simulation via Parallel Glynn–Gray Complex Permanent: Numerical Conditioning, Deterministic Atomic-Tile Parallelism, and Empirical Benchmarks up to N = 30 on Commercial ARMv8 and x86_64 Hardware* (Version 2.5), archived on Zenodo under Concept DOI [10.5281/zenodo.18993830](https://doi.org/10.5281/zenodo.18993830).

Key verified contributions in v2.5:
1. **Quantified Numerical Advantage (30-Seed Higham Conditioning Audit):** Across 300 Haar-random matrices (30 seeds × 5 sizes $N \in \{8,10,12,14,16\}$ × 2 regimes: full Haar $U(N)$ and Boson Sampling submatrices of $U(M=N^2)$) audited against 128-bit `binary128` (`long double` on ARM64, `__float128` on x86_64), centered Nijenhuis–Wilf / Glynn–Gray beats matched uncentered Ryser–Gray on **298/300** (ARM64) and **294/300** (x86_64) matrices, with median error reduction reaching **192.2×** (full Haar) and **98.8–135.7×** (Boson submatrices) at $N=16$, consistent with the Higham condition ratio $\kappa_R / \kappa_G$.
2. **Portable, Dependency-Free C++17 Engine with Deterministic Atomic Tiles:** Column-major SoA layout, pre-scaled $2A$ arrays, explicit ARM NEON (`float64x2_t`) and x86 AVX2 (`__m256d`) SIMD kernels, 2-way complex product tree, and deterministic atomic tile dispatch ($2^{15} = 32{,}768$ Gray steps per tile). Guarantees **bit-exact `1T == MT` determinism** within each platform, eliminates `big.LITTLE` stragglers (+29.5% at $N=28$ on Snapdragon 8 Gen 2), and resets row-sum floating-point drift every $\le 32{,}768$ steps.
3. **Empirical Mobile Frontier up to $N=30$ ($M=900$):** On a single commercial smartphone (Samsung Galaxy Z Fold 5, Snapdragon 8 Gen 2, 8 threads, strict IEEE-754 `-O3 -ffp-contract=off`, no `-ffast-math`), the engine achieves **3.53×–3.88×** speedup over v1, **1.0958 s** median at $N=28$ (122.5 MT/s), and **4.7165–4.7825 s** unthrottled (**22.7358 s** global 5-rep median under Android thermal governor throttling) at $N=30$, agreeing with Google Colab x86_64 (`30.6155 s` median, 2 vCPU) to **11 significant digits** (relative difference $1.17 \times 10^{-11}$).

## Consolidated Benchmark Summary (Regime B: $M = N^2$, Strict IEEE-754)

| $N$ | $M$ | Fold 5 v1 (s) | Fold 5 v2.5 Static (s) | Fold 5 v2.5 Tile (s) `[min–max]` | Fold 5 Ryser Tile (s) | Tile vs. Static | Ryser / Glynn | Fold 5 MT/s | $|\mathrm{perm}|$ |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 20 | 400 | 0.0149 | 0.0041 | 0.0042 `[0.0038–0.0079]` | 0.0091 | −1.8% | 2.19× | 125.6 | $6.433 \times 10^{-18}$ |
| 22 | 484 | 0.0685 | 0.0211 | 0.0177 `[0.0165–0.0177]` | 0.0322 | +19.5% | 1.82× | 118.7 | $3.203 \times 10^{-20}$ |
| 24 | 576 | 0.2225 | 0.0735 | 0.0631 `[0.0578–0.0723]` | 0.1321 | +16.5% | 2.09× | 133.0 | $4.308 \times 10^{-22}$ |
| 26 | 676 | — | 0.2740 | 0.2675 `[0.2494–0.2882]` | 0.5802 | +2.4% | 2.17× | 125.4 | $2.454 \times 10^{-24}$ |
| 28 | 784 | — | 1.4194 | 1.0958 `[0.9722–1.1372]` | 2.6056 | **+29.5%** | 2.38× | 122.5 | $1.255 \times 10^{-26}$ |
| 30 | 900 | — | — | 22.74 `[4.7165–47.3548]`* | — | — | — | 23.6 / 113.8* | $1.268 \times 10^{-29}$ |

*Note on $N=30$ (Fold 5):* Reps 1–3 experienced Android thermal throttling (36.87 s, 47.35 s, 22.74 s); Reps 4–5 and the `noref` check ran unthrottled in **4.7825 s**, **4.7165 s** (113.8 MT/s), and **4.7456 s**, giving an unthrottled $N=30/N=28$ ratio of **4.30×–4.36×** (matching the theoretical $4 \cdot 30/28 = 4.29\times$ and Colab's $4.22\times$).

## Quick Build & Reproduction

### Linux / Colab (x86_64 AVX2)
```bash
g++ -O3 -march=native -ffp-contract=off -std=c++17 -pthread -Wall -Wextra -Werror src/boson_permanent_v2_5.cpp -o boson_v2_5
./boson_v2_5
```

### Android ARM64 (Termux / Cxxdroid)
```bash
clang++ -O3 -mcpu=native -ffp-contract=off -std=c++17 -pthread -Wall -Wextra src/boson_permanent_v2_5.cpp -o boson_v2_5
./boson_v2_5
```
*In Cxxdroid:* Set `Settings -> Compiler arguments` to `-O3 -ffp-contract=off` (ensure `-ffast-math` is **not** present).

## Repository Contents

- `src/boson_permanent_v2_5.cpp` — Self-contained C++17 benchmark, validation, and numerical audit suite.
- `data/fold5_arm64/` — Complete Galaxy Z Fold 5 (Snapdragon 8 Gen 2, Clang 23.1.0, ARM NEON) console log and parsed CSVs.
- `data/colab_x86_64/` — Complete Google Colab (Intel Xeon 2.20 GHz, GCC 13.3.0, AVX2) console log, hardware metadata, and CSVs.
- `LICENSE_POLYFORM_NONCOMMERCIAL_1.0.0.txt` — Software license and statement of prior art.
- `DISCLAIMER_FORENSIC_AUDIT.txt` — Technical disclaimer and black-box forensic verification protocol.
- `scripts/upload_to_github_pydroid.py` — Automated GitHub release uploader for Pydroid.

## Licensing

- **Manuscript & Figures:** Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (**CC BY-NC-ND 4.0**).
- **Source Code & Algorithms:** **PolyForm Noncommercial License 1.0.0** (see `LICENSE_POLYFORM_NONCOMMERCIAL_1.0.0.txt`). Academic and noncommercial research use is permitted; commercial use requires written authorization.
- **Contact:** andrespirolo@gmail.com / lctrnc1@gmail.com
