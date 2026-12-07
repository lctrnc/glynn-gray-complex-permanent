// ============================================================================
// boson_permanent_v2_5.cpp  [FINAL FROZEN AUTOPILOT RELEASE]
//
// Single-Run Zero-Touch Suite for ARM64 (Galaxy Z Fold 5) & x86_64 (Colab):
//   - Closed-loop thermal autopilot (reads Android/Linux thermal sensors and
//     automatically cools between heavy N=26, N=28, and N=30 runs; 0s wait on
//     cloud VMs without thermal sensors).
//   - Compile-time guards: refuses to waste time if -O3 is missing or if
//     -ffast-math is accidentally enabled.
//   - Runs ALL stages in one tap with ZERO source edits (preserving SHA-256):
//       * Part 1 : Exact Leibniz validation (N=5..8), 1T==MT bit-exact thread
//                  determinism, and 17-digit + hexfloat cross-platform export.
//       * Part 2A: 30-seed statistical audit (N=8..16, both regimes) vs.
//                  128-bit binary128 with Higham kappa (mean, median, IQR).
//       * Part 2B: Extended binary128 audit (N=8..22, both regimes).
//       * Part 3 : Thread scaling at N=22 (Static vs. Atomic Tiles, while cool).
//       * Part 4 : Speed & drift benchmark N=20..28 (including Fair Ryser-Gray
//                  at N=28, min/med/max, and no-refresh drift check).
//       * Part 5 : Cold Frontier N=30 (M=900), 5 thermally-managed reps +
//                  1 no-refresh drift audit + N=30/N=28 scaling check.
//       * Part 6 : Self-contained console archive (full min/med/max + N=8
//                  17-digit reference table) so one copy-paste captures all.
//
// Cxxdroid setup (one time):
//   Settings -> Compiler arguments:  -O3 -ffp-contract=off
//   (Ensure -ffast-math is NOT present. Paste/open this file and tap Run once.)
//
// Linux / Colab x86_64 compile:
//   g++ -O3 -march=native -ffp-contract=off -std=c++17 -pthread -Wall -Wextra -Werror boson_permanent_v2_5.cpp -o boson_v2_5
// ============================================================================

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
  #include <arm_neon.h>
  #define SIMD_BACKEND "ARM_NEON_f64x2"
  #define USE_NEON 1
#elif defined(__AVX2__)
  #include <immintrin.h>
  #define SIMD_BACKEND "x86_AVX2_f64x4"
  #define USE_AVX2 1
#elif defined(__SSE2__)
  #include <emmintrin.h>
  #define SIMD_BACKEND "x86_SSE2_f64x2"
  #define USE_SSE2 1
#else
  #define SIMD_BACKEND "SCALAR_f64"
#endif

// 128-bit reference scalar (no -lquadmath required)
#if defined(__SIZEOF_FLOAT128__) && !defined(__ANDROID__)
  using qreal = __float128;
  static constexpr const char* QREAL_BACKEND = "float128_binary128";
#elif defined(__LDBL_MANT_DIG__) && (__LDBL_MANT_DIG__ == 113)
  using qreal = long double;
  static constexpr const char* QREAL_BACKEND = "long_double_binary128";
#else
  using qreal = long double;
  static constexpr const char* QREAL_BACKEND = "long_double_extended";
#endif

// ---- Frozen canonical parameters (override only via CLI if ever needed) ----
static constexpr int  DEFAULT_REPS          = 5;
static constexpr int  DEFAULT_SEEDS_PER_N   = 30;
static constexpr int  DEFAULT_SEEDS_MAX_N   = 16;
static constexpr int  DEFAULT_ACC_MAX_N     = 22;    // N=8..22 binary128 on both ARM64 & x86_64
static constexpr int  DEFAULT_SCALE_N       = 22;    // Thread scaling while device is cool
static constexpr int  DEFAULT_SPEED_MIN_N   = 20;
static constexpr int  DEFAULT_MAX_N         = 28;    // N=20..28 with Fair Ryser up to N=28
static constexpr int  DEFAULT_RYSER_MAX_N   = 28;
static constexpr int  DEFAULT_FRONTIER_N    = 30;    // Integrated Part 5 cold frontier N=30
static constexpr bool DEFAULT_RUN_FRONTIER  = true;
static constexpr uint64_t MAX_TILE_STEP     = (1ULL << 15); // 32,768 steps per atomic tile
static constexpr uint64_t REFRESH_MASK      = (1ULL << 16) - 1ULL;

using cd = std::complex<double>;
using Clock = std::chrono::steady_clock;

static std::string hex64(uint64_t v) {
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

static std::string hexfloat_str(double x) {
    std::ostringstream oss;
    oss << std::hexfloat << x;
    return oss.str();
}

// ============================================================================
// 0. Embedded SHA-256 (FIPS 180-4) & Closed-Loop Thermal Autopilot
// ============================================================================
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[4*i]) << 24) | (uint32_t(block[4*i+1]) << 16)
                 | (uint32_t(block[4*i+2]) << 8) | uint32_t(block[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        for (size_t i = 0; i < len; ++i) {
            buf[buf_len++] = data[i];
            if (buf_len == 64) { compress(buf); buf_len = 0; }
        }
    }

    std::string final_hex() {
        uint64_t bits = total_bits;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0x00;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bits >> (56 - 8*i)) & 0xFFu);
        for (int i = 0; i < 8; ++i) buf[buf_len++] = len_be[i];
        compress(buf);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (int i = 0; i < 8; ++i) oss << std::setw(8) << h[i];
        return oss.str();
    }
};

static std::string sha256_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "unavailable";
    Sha256 ctx;
    char chunk[4096];
    while (f.read(chunk, sizeof(chunk)) || f.gcount() > 0) {
        ctx.update(reinterpret_cast<const uint8_t*>(chunk), static_cast<size_t>(f.gcount()));
    }
    return ctx.final_hex();
}

static double read_temp_celsius() {
    static const char* paths[] = {
        "/sys/class/power_supply/battery/temp",
        "/sys/class/thermal/thermal_zone0/temp",
        "/sys/class/thermal/thermal_zone1/temp"
    };
    for (const char* p : paths) {
        std::ifstream f(p);
        double raw = -1.0;
        if (f && (f >> raw) && raw > 0.0) {
            if (raw > 1000.0) return raw / 1000.0;
            if (raw > 100.0)  return raw / 10.0;
            return raw;
        }
    }
    return -1.0;
}

// Closed-loop thermal governor:
//   - On cloud VMs without thermal sensors (temp < 0 and not Android): 0s wait.
//   - On mobile/sensor devices: waits at least `min_settle_s`, and if temperature
//     exceeds `trigger_c`, cools until `temp <= target_c`, asymptotic plateau
//     (`<= 42.0 C` and `< 0.2 C` drop over 9s), or `max_wait_s`.
static double smart_thermal_guard(const std::string& stage_label,
                                  double target_c,
                                  double trigger_c,
                                  int min_settle_s,
                                  int max_wait_s,
                                  bool disable_wait) {
    double t_now = read_temp_celsius();
    if (disable_wait) return t_now;

    if (t_now < 0.0) {
#if defined(__ANDROID__)
        if (min_settle_s > 0) {
            std::this_thread::sleep_for(std::chrono::seconds(min_settle_s));
        }
#endif
        return -1.0;
    }

    bool need_cool = (t_now > trigger_c);
    if (!need_cool && min_settle_s <= 0) return t_now;

    int waited = 0;
    double t_start = t_now;
    double t_window_prev = t_now;
    int window_ticks = 0;

    if (need_cool) {
        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << "  [THERMAL AUTOPILOT | " << stage_label << "] sensor="
                  << std::fixed << std::setprecision(1) << t_start
                  << "C > " << trigger_c << "C; cooling to <=" << target_c
                  << "C (max " << max_wait_s << "s)..." << std::flush;
        std::cout.flags(fl); std::cout.precision(pr);
    } else if (min_settle_s > 0) {
        std::this_thread::sleep_for(std::chrono::seconds(min_settle_s));
        return read_temp_celsius();
    }

    while (waited < max_wait_s) {
        int step_s = std::min(3, max_wait_s - waited);
        std::this_thread::sleep_for(std::chrono::seconds(step_s));
        waited += step_s;
        t_now = read_temp_celsius();

        if (waited >= min_settle_s && t_now > 0.0 && t_now <= target_c) {
            break;
        }
        window_ticks += step_s;
        if (window_ticks >= 9) {
            double drop = t_window_prev - t_now;
            t_window_prev = t_now;
            window_ticks = 0;
            // Asymptotic ambient/charger plateau below 42.0 C
            if (waited >= std::max(18, min_settle_s) && t_now <= 42.0 && drop < 0.2) {
                break;
            }
        }
    }

    if (need_cool) {
        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << " -> " << std::fixed << std::setprecision(1) << t_now
                  << "C (" << waited << "s)\n" << std::flush;
        std::cout.flags(fl); std::cout.precision(pr);
    }
    return t_now;
}

// ============================================================================
// 1. Portable Deterministic RNG (SplitMix64 + Box-Muller)
// ============================================================================
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    inline uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    inline double next_u01() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }

    inline cd next_cnormal() {
        double u1 = next_u01();
        double u2 = next_u01();
        double r = std::sqrt(-std::log(u1));
        double theta = 6.283185307179586476925286766559 * u2;
        return cd(r * std::cos(theta), r * std::sin(theta));
    }
};

// ============================================================================
// 2. Exact Haar Unitary Submatrix Generator (Mezzadri 2007, O(M * N^2))
// ============================================================================
struct MatrixInstance {
    int N;
    int M;
    std::string regime;
    std::vector<std::vector<cd>> A;
    double ortho_err;
    uint64_t checksum;
};

static uint64_t matrix_checksum(const std::vector<std::vector<cd>>& A) {
    uint64_t h = 14695981039346656037ULL;
    for (const auto& row : A) {
        for (const auto& z : row) {
            uint64_t br = 0, bi = 0;
            double re = z.real(), im = z.imag();
            std::memcpy(&br, &re, sizeof(uint64_t));
            std::memcpy(&bi, &im, sizeof(uint64_t));
            h = (h ^ br) * 1099511628211ULL;
            h = (h ^ bi) * 1099511628211ULL;
        }
    }
    return h;
}

MatrixInstance generate_haar_submatrix(int N, int M, uint64_t seed, const std::string& regime) {
    SplitMix64 rng(seed);
    std::vector<std::vector<cd>> Q(N, std::vector<cd>(M));
    for (int j = 0; j < N; ++j)
        for (int i = 0; i < M; ++i)
            Q[j][i] = rng.next_cnormal();

    for (int j = 0; j < N; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int k = 0; k < j; ++k) {
                cd dot(0.0, 0.0);
                for (int i = 0; i < M; ++i) dot += std::conj(Q[k][i]) * Q[j][i];
                for (int i = 0; i < M; ++i) Q[j][i] -= dot * Q[k][i];
            }
        }
        double norm2 = 0.0;
        for (int i = 0; i < M; ++i) norm2 += std::norm(Q[j][i]);
        double inv_norm = 1.0 / std::sqrt(norm2);
        for (int i = 0; i < M; ++i) Q[j][i] *= inv_norm;
    }

    double err2 = 0.0;
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < N; ++k) {
            cd dot(0.0, 0.0);
            for (int i = 0; i < M; ++i) dot += std::conj(Q[j][i]) * Q[k][i];
            if (j == k) dot -= cd(1.0, 0.0);
            err2 += std::norm(dot);
        }
    }

    std::vector<std::vector<cd>> A(N, std::vector<cd>(N));
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c)
            A[r][c] = Q[c][r];

    uint64_t chk = matrix_checksum(A);
    return MatrixInstance{N, M, regime, std::move(A), std::sqrt(err2), chk};
}

static double theoretical_rms_perm(int N, int M) {
    double log_comb = std::lgamma(M + N) - std::lgamma(N + 1) - std::lgamma(M);
    return std::exp(-0.5 * log_comb);
}

static double gaussian_expectation_ratio(int N) {
    double sum = 0.0;
    double logN = std::log(static_cast<double>(N));
    double lfactN = std::lgamma(static_cast<double>(N + 1));
    for (int k = 1; k <= N; ++k) {
        double lcomb = lfactN - std::lgamma(static_cast<double>(k + 1))
                              - std::lgamma(static_cast<double>(N - k + 1));
        double lpow = 0.5 * static_cast<double>(N) * (std::log(static_cast<double>(k)) - logN);
        sum += std::exp(lcomb + lpow);
    }
    return sum;
}

// ============================================================================
// 3. Column-Major SoA Layout + SIMD Kernels
// ============================================================================
struct ColMajorSoA {
    int N;
    int Np;
    std::vector<double> re, im, re2, im2;

    explicit ColMajorSoA(const std::vector<std::vector<cd>>& A) : N(static_cast<int>(A.size())) {
        Np = (N + 3) & ~3;
        re.assign(N * Np, 0.0);
        im.assign(N * Np, 0.0);
        re2.assign(N * Np, 0.0);
        im2.assign(N * Np, 0.0);
        for (int c = 0; c < N; ++c) {
            for (int r = 0; r < N; ++r) {
                double ar = A[r][c].real();
                double ai = A[r][c].imag();
                re[c * Np + r]  = ar;
                im[c * Np + r]  = ai;
                re2[c * Np + r] = 2.0 * ar;
                im2[c * Np + r] = 2.0 * ai;
            }
        }
    }
};

static inline void vec_add(double* __restrict__ rr, double* __restrict__ ri,
                           const double* __restrict__ cr, const double* __restrict__ ci, int Np) {
#if defined(USE_NEON)
    for (int r = 0; r < Np; r += 2) {
        vst1q_f64(rr + r, vaddq_f64(vld1q_f64(rr + r), vld1q_f64(cr + r)));
        vst1q_f64(ri + r, vaddq_f64(vld1q_f64(ri + r), vld1q_f64(ci + r)));
    }
#elif defined(USE_AVX2)
    for (int r = 0; r < Np; r += 4) {
        _mm256_store_pd(rr + r, _mm256_add_pd(_mm256_load_pd(rr + r), _mm256_loadu_pd(cr + r)));
        _mm256_store_pd(ri + r, _mm256_add_pd(_mm256_load_pd(ri + r), _mm256_loadu_pd(ci + r)));
    }
#elif defined(USE_SSE2)
    for (int r = 0; r < Np; r += 2) {
        _mm_store_pd(rr + r, _mm_add_pd(_mm_load_pd(rr + r), _mm_loadu_pd(cr + r)));
        _mm_store_pd(ri + r, _mm_add_pd(_mm_load_pd(ri + r), _mm_loadu_pd(ci + r)));
    }
#else
    for (int r = 0; r < Np; ++r) { rr[r] += cr[r]; ri[r] += ci[r]; }
#endif
}

static inline void vec_sub(double* __restrict__ rr, double* __restrict__ ri,
                           const double* __restrict__ cr, const double* __restrict__ ci, int Np) {
#if defined(USE_NEON)
    for (int r = 0; r < Np; r += 2) {
        vst1q_f64(rr + r, vsubq_f64(vld1q_f64(rr + r), vld1q_f64(cr + r)));
        vst1q_f64(ri + r, vsubq_f64(vld1q_f64(ri + r), vld1q_f64(ci + r)));
    }
#elif defined(USE_AVX2)
    for (int r = 0; r < Np; r += 4) {
        _mm256_store_pd(rr + r, _mm256_sub_pd(_mm256_load_pd(rr + r), _mm256_loadu_pd(cr + r)));
        _mm256_store_pd(ri + r, _mm256_sub_pd(_mm256_load_pd(ri + r), _mm256_loadu_pd(ci + r)));
    }
#elif defined(USE_SSE2)
    for (int r = 0; r < Np; r += 2) {
        _mm_store_pd(rr + r, _mm_sub_pd(_mm_load_pd(rr + r), _mm_loadu_pd(cr + r)));
        _mm_store_pd(ri + r, _mm_sub_pd(_mm_load_pd(ri + r), _mm_loadu_pd(ci + r)));
    }
#else
    for (int r = 0; r < Np; ++r) { rr[r] -= cr[r]; ri[r] -= ci[r]; }
#endif
}

template <bool TwoWayTree>
static inline void complex_row_product(const double* __restrict__ rr,
                                       const double* __restrict__ ri,
                                       int N, double& out_r, double& out_i) {
    if constexpr (!TwoWayTree) {
        double pr = rr[0], pi = ri[0];
        for (int r = 1; r < N; ++r) {
            double xr = rr[r], xi = ri[r];
            double nr = pr * xr - pi * xi;
            double ni = pr * xi + pi * xr;
            pr = nr; pi = ni;
        }
        out_r = pr; out_i = pi;
    } else {
        double p0r = rr[0], p0i = ri[0];
        double p1r = (N > 1) ? rr[1] : 1.0;
        double p1i = (N > 1) ? ri[1] : 0.0;
        int r = 2;
        for (; r + 1 < N; r += 2) {
            double x0r = rr[r],     x0i = ri[r];
            double x1r = rr[r + 1], x1i = ri[r + 1];
            double nr0 = p0r * x0r - p0i * x0i;
            double ni0 = p0r * x0i + p0i * x0r;
            double nr1 = p1r * x1r - p1i * x1i;
            double ni1 = p1r * x1i + p1i * x1r;
            p0r = nr0; p0i = ni0;
            p1r = nr1; p1i = ni1;
        }
        if (r < N) {
            double x0r = rr[r], x0i = ri[r];
            double nr0 = p0r * x0r - p0i * x0i;
            double ni0 = p0r * x0i + p0i * x0r;
            p0r = nr0; p0i = ni0;
        }
        out_r = p0r * p1r - p0i * p1i;
        out_i = p0r * p1i + p0i * p1r;
    }
}

// ============================================================================
// 4. Exact References: Leibniz (N <= 10) & 128-bit Glynn
// ============================================================================
cd perm_leibniz(const std::vector<std::vector<cd>>& A) {
    int N = static_cast<int>(A.size());
    std::vector<int> p(N);
    std::iota(p.begin(), p.end(), 0);
    cd sum(0.0, 0.0);
    do {
        cd prod(1.0, 0.0);
        for (int i = 0; i < N; ++i) prod *= A[i][p[i]];
        sum += prod;
    } while (std::next_permutation(p.begin(), p.end()));
    return sum;
}

struct c128 { qreal r, i; };
static inline qreal qabs(qreal x) { return (x < static_cast<qreal>(0.0)) ? -x : x; }

static double c128_abs_double(const c128& z) {
    qreal ar = qabs(z.r), ai = qabs(z.i);
    qreal mx = (ar > ai) ? ar : ai;
    if (mx == static_cast<qreal>(0.0)) return 0.0;
    double dr = static_cast<double>(ar / mx);
    double di = static_cast<double>(ai / mx);
    return static_cast<double>(mx) * std::sqrt(dr * dr + di * di);
}

static double c128_rel_err(const cd& approx, const c128& ref) {
    qreal dr = static_cast<qreal>(approx.real()) - ref.r;
    qreal di = static_cast<qreal>(approx.imag()) - ref.i;
    qreal ar = qabs(ref.r), ai = qabs(ref.i);
    qreal scale = (ar > ai) ? ar : ai;
    if (scale == static_cast<qreal>(0.0)) return 0.0;
    double ndr = static_cast<double>(dr / scale);
    double ndi = static_cast<double>(di / scale);
    double nrr = static_cast<double>(ref.r / scale);
    double nri = static_cast<double>(ref.i / scale);
    return std::hypot(ndr, ndi) / std::hypot(nrr, nri);
}

c128 perm_glynn_q128(const std::vector<std::vector<cd>>& A, int num_threads) {
    int N = static_cast<int>(A.size());
    uint64_t total = 1ULL << (N - 1);
    int T = std::max(1, std::min(num_threads, static_cast<int>(total)));
    uint64_t chunk = total / static_cast<uint64_t>(T);

    auto worker = [&](uint64_t start, uint64_t end) -> c128 {
        std::vector<qreal> rr(N, static_cast<qreal>(0.0)), ri(N, static_cast<qreal>(0.0));
        uint64_t g0 = start ^ (start >> 1);
        for (int c = 0; c < N; ++c) {
            qreal sgn = (g0 & (1ULL << c)) ? static_cast<qreal>(-1.0) : static_cast<qreal>(1.0);
            for (int r = 0; r < N; ++r) {
                rr[r] += sgn * static_cast<qreal>(A[r][c].real());
                ri[r] += sgn * static_cast<qreal>(A[r][c].imag());
            }
        }
        qreal lr = static_cast<qreal>(0.0), li = static_cast<qreal>(0.0);
        for (uint64_t step = start; step < end; ++step) {
            qreal pr = rr[0], pi = ri[0];
            for (int r = 1; r < N; ++r) {
                qreal nr = pr * rr[r] - pi * ri[r];
                qreal ni = pr * ri[r] + pi * rr[r];
                pr = nr; pi = ni;
            }
            if (step & 1ULL) { lr -= pr; li -= pi; }
            else             { lr += pr; li += pi; }
            if (step + 1 >= end) break;
            uint64_t nxt = step + 1;
            int bit = __builtin_ctzll(nxt);
            uint64_t ng = nxt ^ (nxt >> 1);
            qreal d = (ng & (1ULL << bit)) ? static_cast<qreal>(-2.0) : static_cast<qreal>(2.0);
            for (int r = 0; r < N; ++r) {
                rr[r] += d * static_cast<qreal>(A[r][bit].real());
                ri[r] += d * static_cast<qreal>(A[r][bit].imag());
            }
        }
        return c128{lr, li};
    };

    if (T == 1) {
        c128 part = worker(0, total);
        qreal inv = static_cast<qreal>(1.0) / static_cast<qreal>(total);
        return c128{part.r * inv, part.i * inv};
    }

    std::vector<std::future<c128>> futs;
    for (int t = 0; t < T; ++t) {
        uint64_t s = static_cast<uint64_t>(t) * chunk;
        uint64_t e = (t == T - 1) ? total : s + chunk;
        futs.push_back(std::async(std::launch::async, worker, s, e));
    }
    qreal sum_r = static_cast<qreal>(0.0), sum_i = static_cast<qreal>(0.0);
    for (auto& f : futs) {
        c128 part = f.get();
        sum_r += part.r;
        sum_i += part.i;
    }
    qreal inv = static_cast<qreal>(1.0) / static_cast<qreal>(total);
    return c128{sum_r * inv, sum_i * inv};
}

// ============================================================================
// 5. Original v1 Glynn-Gray Kernel (for v2.5 vs. v1 ablation)
// ============================================================================
cd perm_glynn_v1(const std::vector<std::vector<cd>>& A, int num_threads) {
    int N = static_cast<int>(A.size());
    uint64_t total = 1ULL << (N - 1);
    int T = std::max(1, std::min(num_threads, static_cast<int>(total)));
    uint64_t chunk = total / static_cast<uint64_t>(T);

    auto worker = [&](uint64_t start, uint64_t end) -> cd {
        std::vector<cd> rs(N, cd(0.0, 0.0));
        uint64_t g = start ^ (start >> 1);
        for (int col = 0; col < N; ++col) {
            double sgn = (g & (1ULL << col)) ? -1.0 : 1.0;
            for (int row = 0; row < N; ++row) rs[row] += sgn * A[row][col];
        }
        cd local(0.0, 0.0);
        for (uint64_t step = start; step < end; ++step) {
            cd prod(1.0, 0.0);
            for (int r = 0; r < N; ++r) {
                prod *= rs[r];
                if (prod.real() == 0.0 && prod.imag() == 0.0) break;
            }
            if (step & 1ULL) local -= prod; else local += prod;
            if (step + 1 >= end) break;
            uint64_t nxt = step + 1;
            int bit = __builtin_ctzll(nxt);
            uint64_t ng = nxt ^ (nxt >> 1);
            cd dir = (ng & (1ULL << bit)) ? cd(-2.0, 0.0) : cd(2.0, 0.0);
            for (int row = 0; row < N; ++row) rs[row] += dir * A[row][bit];
        }
        return local;
    };

    if (T == 1) return worker(0, total) / static_cast<double>(total);
    std::vector<std::future<cd>> futs;
    for (int t = 0; t < T; ++t) {
        uint64_t s = static_cast<uint64_t>(t) * chunk;
        uint64_t e = (t == T - 1) ? total : s + chunk;
        futs.push_back(std::async(std::launch::async, worker, s, e));
    }
    cd res(0.0, 0.0);
    for (auto& f : futs) res += f.get();
    return res / static_cast<double>(total);
}

// ============================================================================
// 6. Nijenhuis-Wilf / Glynn-Gray Static & Deterministic Atomic-Tile Kernels
// ============================================================================
struct PermStats {
    cd value;
    double sum_abs_scaled;
};

static inline void recompute_glynn_rowsums(uint64_t gray, const ColMajorSoA& M,
                                           double* rr, double* ri) {
    const int N = M.N, Np = M.Np;
    std::memset(rr, 0, sizeof(double) * static_cast<size_t>(Np));
    std::memset(ri, 0, sizeof(double) * static_cast<size_t>(Np));
    for (int c = 0; c < N; ++c) {
        const double* cr = &M.re[c * Np];
        const double* ci = &M.im[c * Np];
        if (gray & (1ULL << c)) {
            for (int r = 0; r < N; ++r) { rr[r] -= cr[r]; ri[r] -= ci[r]; }
        } else {
            for (int r = 0; r < N; ++r) { rr[r] += cr[r]; ri[r] += ci[r]; }
        }
    }
}

static inline uint64_t choose_tile_size(uint64_t total) {
    if (total <= MAX_TILE_STEP) {
        return std::max<uint64_t>(256ULL, total >> 4);
    }
    return MAX_TILE_STEP;
}

template <bool TwoWayTree, bool UseRefresh, bool UseNeumaier, bool TrackKappa>
PermStats perm_glynn_static(const ColMajorSoA& M, int num_threads) {
    const int N = M.N, Np = M.Np;
    const uint64_t total = 1ULL << (N - 1);
    const int T = std::max(1, std::min(num_threads, static_cast<int>(total)));
    const uint64_t chunk = total / static_cast<uint64_t>(T);

    auto worker = [&](uint64_t start, uint64_t end) -> PermStats {
        alignas(64) double rr[64], ri[64];
        std::memset(rr, 0, sizeof(rr));
        std::memset(ri, 0, sizeof(ri));
        recompute_glynn_rowsums(start ^ (start >> 1), M, rr, ri);

        double sr = 0.0, cr_comp = 0.0, si = 0.0, ci_comp = 0.0, sum_abs = 0.0;
        const double* __restrict__ re2 = M.re2.data();
        const double* __restrict__ im2 = M.im2.data();

        for (uint64_t step = start; step < end; ++step) {
            double pr, pi;
            complex_row_product<TwoWayTree>(rr, ri, N, pr, pi);
            if constexpr (TrackKappa) {
                sum_abs += std::hypot(pr, pi);
            }
            if (step & 1ULL) { pr = -pr; pi = -pi; }
            if constexpr (UseNeumaier) {
                double tr = sr + pr;
                cr_comp += (std::fabs(sr) >= std::fabs(pr)) ? ((sr - tr) + pr) : ((pr - tr) + sr);
                sr = tr;
                double ti = si + pi;
                ci_comp += (std::fabs(si) >= std::fabs(pi)) ? ((si - ti) + pi) : ((pi - ti) + si);
                si = ti;
            } else {
                sr += pr; si += pi;
            }
            if (step + 1 >= end) break;
            uint64_t nxt = step + 1;
            if constexpr (UseRefresh) {
                if ((nxt & REFRESH_MASK) == 0ULL) {
                    recompute_glynn_rowsums(nxt ^ (nxt >> 1), M, rr, ri);
                    continue;
                }
            }
            int bit = __builtin_ctzll(nxt);
            uint64_t ng = nxt ^ (nxt >> 1);
            const double* __restrict__ cr = re2 + bit * Np;
            const double* __restrict__ ci = im2 + bit * Np;
            if (ng & (1ULL << bit)) vec_sub(rr, ri, cr, ci, Np);
            else                    vec_add(rr, ri, cr, ci, Np);
        }
        return PermStats{cd(sr + cr_comp, si + ci_comp), sum_abs};
    };

    if (T == 1) {
        PermStats st = worker(0, total);
        st.value /= static_cast<double>(total);
        st.sum_abs_scaled /= static_cast<double>(total);
        return st;
    }
    std::vector<std::future<PermStats>> futs;
    for (int t = 0; t < T; ++t) {
        uint64_t s = static_cast<uint64_t>(t) * chunk;
        uint64_t e = (t == T - 1) ? total : s + chunk;
        futs.push_back(std::async(std::launch::async, worker, s, e));
    }
    cd res(0.0, 0.0);
    double sa = 0.0;
    for (auto& f : futs) {
        PermStats st = f.get();
        res += st.value;
        sa += st.sum_abs_scaled;
    }
    return PermStats{res / static_cast<double>(total), sa / static_cast<double>(total)};
}

template <bool TwoWayTree>
cd perm_glynn_dynamic(const ColMajorSoA& M, int num_threads) {
    const int N = M.N, Np = M.Np;
    const uint64_t total = 1ULL << (N - 1);
    const int T = std::max(1, std::min(num_threads, static_cast<int>(total)));
    const uint64_t tile = choose_tile_size(total);
    const uint64_t num_tiles = (total + tile - 1ULL) / tile;

    std::vector<cd> tile_sums(static_cast<size_t>(num_tiles), cd(0.0, 0.0));
    std::atomic<uint64_t> next_tile{0};

    auto worker = [&]() {
        alignas(64) double rr[64], ri[64];
        std::memset(rr, 0, sizeof(rr));
        std::memset(ri, 0, sizeof(ri));
        const double* __restrict__ re2 = M.re2.data();
        const double* __restrict__ im2 = M.im2.data();

        while (true) {
            uint64_t tid = next_tile.fetch_add(1ULL, std::memory_order_relaxed);
            if (tid >= num_tiles) break;
            uint64_t start = tid * tile;
            uint64_t end = std::min(start + tile, total);

            recompute_glynn_rowsums(start ^ (start >> 1), M, rr, ri);
            double sr = 0.0, si = 0.0;

            for (uint64_t step = start; step < end; ++step) {
                double pr, pi;
                complex_row_product<TwoWayTree>(rr, ri, N, pr, pi);
                if (step & 1ULL) { sr -= pr; si -= pi; }
                else             { sr += pr; si += pi; }

                if (step + 1 >= end) break;
                uint64_t nxt = step + 1;
                int bit = __builtin_ctzll(nxt);
                uint64_t ng = nxt ^ (nxt >> 1);
                const double* __restrict__ cr = re2 + bit * Np;
                const double* __restrict__ ci = im2 + bit * Np;
                if (ng & (1ULL << bit)) vec_sub(rr, ri, cr, ci, Np);
                else                    vec_add(rr, ri, cr, ci, Np);
            }
            tile_sums[static_cast<size_t>(tid)] = cd(sr, si);
        }
    };

    if (T == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    double sr = 0.0, cr = 0.0, si = 0.0, ci = 0.0;
    for (const auto& z : tile_sums) {
        double pr = z.real(), pi = z.imag();
        double tr = sr + pr;
        cr += (std::fabs(sr) >= std::fabs(pr)) ? ((sr - tr) + pr) : ((pr - tr) + sr);
        sr = tr;
        double ti = si + pi;
        ci += (std::fabs(si) >= std::fabs(pi)) ? ((si - ti) + pi) : ((pi - ti) + si);
        si = ti;
    }
    return cd((sr + cr) / static_cast<double>(total), (si + ci) / static_cast<double>(total));
}

// ============================================================================
// 7. Fair Uncentered Ryser-Gray Baseline (Identical Tree, SIMD & Atomic Tiles)
// ============================================================================
static inline void recompute_ryser_rowsums(uint64_t gray, const ColMajorSoA& M,
                                           double* rr, double* ri) {
    const int N = M.N, Np = M.Np;
    std::memset(rr, 0, sizeof(double) * static_cast<size_t>(Np));
    std::memset(ri, 0, sizeof(double) * static_cast<size_t>(Np));
    for (int c = 0; c < N; ++c) {
        if (gray & (1ULL << c)) {
            const double* cr = &M.re[c * Np];
            const double* ci = &M.im[c * Np];
            for (int r = 0; r < N; ++r) { rr[r] += cr[r]; ri[r] += ci[r]; }
        }
    }
}

template <bool TwoWayTree, bool UseRefresh, bool TrackKappa>
PermStats perm_ryser_static(const ColMajorSoA& M, int num_threads) {
    const int N = M.N, Np = M.Np;
    const uint64_t total = 1ULL << N;
    const int T = std::max(1, std::min(num_threads, static_cast<int>(total)));
    const uint64_t chunk = total / static_cast<uint64_t>(T);

    auto worker = [&](uint64_t start, uint64_t end) -> PermStats {
        alignas(64) double rr[64], ri[64];
        std::memset(rr, 0, sizeof(rr));
        std::memset(ri, 0, sizeof(ri));
        recompute_ryser_rowsums(start ^ (start >> 1), M, rr, ri);

        double sr = 0.0, si = 0.0, sum_abs = 0.0;
        const double* __restrict__ re = M.re.data();
        const double* __restrict__ im = M.im.data();

        for (uint64_t step = start; step < end; ++step) {
            if (step > 0ULL) {
                double pr, pi;
                complex_row_product<TwoWayTree>(rr, ri, N, pr, pi);
                if constexpr (TrackKappa) {
                    sum_abs += std::hypot(pr, pi);
                }
                if (step & 1ULL) { sr -= pr; si -= pi; }
                else             { sr += pr; si += pi; }
            }
            if (step + 1 >= end) break;
            uint64_t nxt = step + 1;
            if constexpr (UseRefresh) {
                if ((nxt & REFRESH_MASK) == 0ULL) {
                    recompute_ryser_rowsums(nxt ^ (nxt >> 1), M, rr, ri);
                    continue;
                }
            }
            int bit = __builtin_ctzll(nxt);
            uint64_t ng = nxt ^ (nxt >> 1);
            const double* __restrict__ cr = re + bit * Np;
            const double* __restrict__ ci = im + bit * Np;
            if (ng & (1ULL << bit)) vec_add(rr, ri, cr, ci, Np);
            else                    vec_sub(rr, ri, cr, ci, Np);
        }
        return PermStats{cd(sr, si), sum_abs};
    };

    cd res(0.0, 0.0);
    double sa = 0.0;
    if (T == 1) {
        PermStats st = worker(0, total);
        res = st.value; sa = st.sum_abs_scaled;
    } else {
        std::vector<std::future<PermStats>> futs;
        for (int t = 0; t < T; ++t) {
            uint64_t s = static_cast<uint64_t>(t) * chunk;
            uint64_t e = (t == T - 1) ? total : s + chunk;
            futs.push_back(std::async(std::launch::async, worker, s, e));
        }
        for (auto& f : futs) {
            PermStats st = f.get();
            res += st.value;
            sa += st.sum_abs_scaled;
        }
    }
    if (N & 1) res = -res;
    return PermStats{res, sa};
}

template <bool TwoWayTree>
cd perm_ryser_dynamic(const ColMajorSoA& M, int num_threads) {
    const int N = M.N, Np = M.Np;
    const uint64_t total = 1ULL << N;
    const int T = std::max(1, std::min(num_threads, static_cast<int>(total)));
    const uint64_t tile = choose_tile_size(total);
    const uint64_t num_tiles = (total + tile - 1ULL) / tile;

    std::vector<cd> tile_sums(static_cast<size_t>(num_tiles), cd(0.0, 0.0));
    std::atomic<uint64_t> next_tile{0};

    auto worker = [&]() {
        alignas(64) double rr[64], ri[64];
        std::memset(rr, 0, sizeof(rr));
        std::memset(ri, 0, sizeof(ri));
        const double* __restrict__ re = M.re.data();
        const double* __restrict__ im = M.im.data();

        while (true) {
            uint64_t tid = next_tile.fetch_add(1ULL, std::memory_order_relaxed);
            if (tid >= num_tiles) break;
            uint64_t start = tid * tile;
            uint64_t end = std::min(start + tile, total);

            recompute_ryser_rowsums(start ^ (start >> 1), M, rr, ri);
            double sr = 0.0, si = 0.0;

            for (uint64_t step = start; step < end; ++step) {
                if (step > 0ULL) {
                    double pr, pi;
                    complex_row_product<TwoWayTree>(rr, ri, N, pr, pi);
                    if (step & 1ULL) { sr -= pr; si -= pi; }
                    else             { sr += pr; si += pi; }
                }
                if (step + 1 >= end) break;
                uint64_t nxt = step + 1;
                int bit = __builtin_ctzll(nxt);
                uint64_t ng = nxt ^ (nxt >> 1);
                const double* __restrict__ cr = re + bit * Np;
                const double* __restrict__ ci = im + bit * Np;
                if (ng & (1ULL << bit)) vec_add(rr, ri, cr, ci, Np);
                else                    vec_sub(rr, ri, cr, ci, Np);
            }
            tile_sums[static_cast<size_t>(tid)] = cd(sr, si);
        }
    };

    if (T == 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }

    double sr = 0.0, cr = 0.0, si = 0.0, ci = 0.0;
    for (const auto& z : tile_sums) {
        double pr = z.real(), pi = z.imag();
        double tr = sr + pr;
        cr += (std::fabs(sr) >= std::fabs(pr)) ? ((sr - tr) + pr) : ((pr - tr) + sr);
        sr = tr;
        double ti = si + pi;
        ci += (std::fabs(si) >= std::fabs(pi)) ? ((si - ti) + pi) : ((pi - ti) + si);
        si = ti;
    }
    cd res(sr + cr, si + ci);
    if (N & 1) res = -res;
    return res;
}

// ============================================================================
// 8. Statistics & Timing Helpers
// ============================================================================
struct DistStats {
    double mean;
    double med;
    double q25;
    double q75;
};

static double quantile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    double pos = q * static_cast<double>(s.size() - 1);
    size_t lo = static_cast<size_t>(pos);
    size_t hi = std::min(lo + 1, s.size() - 1);
    double frac = pos - static_cast<double>(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}

static DistStats summarize_dist(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    return DistStats{
        sum / static_cast<double>(v.size()),
        quantile_sorted(v, 0.50),
        quantile_sorted(v, 0.25),
        quantile_sorted(v, 0.75)
    };
}

struct TimingSummary {
    double med_s;
    double min_s;
    double max_s;
    double temp_before_c;
    double temp_after_c;
    cd last_val;
};

template <typename Fn>
TimingSummary benchmark_fn(Fn&& fn, int reps, bool do_warmup) {
    cd val(0.0, 0.0);
    if (do_warmup) val = fn();
    double tb = read_temp_celsius();
    std::vector<double> times;
    times.reserve(static_cast<size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        val = fn();
        double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        times.push_back(dt);
    }
    double ta = read_temp_celsius();
    std::sort(times.begin(), times.end());
    double med = (reps % 2 == 1)
        ? times[reps / 2]
        : 0.5 * (times[reps / 2 - 1] + times[reps / 2]);
    return TimingSummary{med, times.front(), times.back(), tb, ta, val};
}

struct ArchiveSpeedRow {
    int N;
    int T;
    int reps;
    std::string algo;
    double med_s;
    double min_s;
    double max_s;
    double mtps;
    double temp_b;
    double temp_a;
    cd val;
    double rdiff;
};

// ============================================================================
// 9. Main Driver (Single-Pass Autopilot)
// ============================================================================
int main(int argc, char** argv) {
    int threads       = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int reps          = DEFAULT_REPS;
    int seeds_per_n   = DEFAULT_SEEDS_PER_N;
    int seeds_max_n   = DEFAULT_SEEDS_MAX_N;
    int acc_max_n     = DEFAULT_ACC_MAX_N;
    int scale_n       = DEFAULT_SCALE_N;
    int speed_min_n   = DEFAULT_SPEED_MIN_N;
    int max_n         = DEFAULT_MAX_N;
    int ryser_max_n   = DEFAULT_RYSER_MAX_N;
    int frontier_n    = DEFAULT_FRONTIER_N;
    bool run_frontier = DEFAULT_RUN_FRONTIER;
    bool no_thermal_wait = false;
    bool allow_bad_flags = false;
    uint64_t seed0    = 42ULL;
    std::string out_dir = ".";
    std::string thermal = "autopilot";
#if defined(__ANDROID__)
    std::string device  = "Android_ARM64";
#else
    std::string device  = "Linux_x86_64";
#endif
    std::string source_sha = sha256_file(__FILE__);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : "";
        };
        if (arg == "--threads")              threads         = std::max(1, std::stoi(next_val()));
        else if (arg == "--reps")            reps            = std::max(1, std::stoi(next_val()));
        else if (arg == "--seeds")           seeds_per_n     = std::max(1, std::stoi(next_val()));
        else if (arg == "--seeds-max-n")     seeds_max_n     = std::min(20, std::stoi(next_val()));
        else if (arg == "--acc-max-n")       acc_max_n       = std::min(24, std::stoi(next_val()));
        else if (arg == "--scale-n")         scale_n         = std::min(30, std::stoi(next_val()));
        else if (arg == "--speed-min-n")     speed_min_n     = std::max(16, std::stoi(next_val()));
        else if (arg == "--max-n")           max_n           = std::min(60, std::stoi(next_val()));
        else if (arg == "--ryser-max-n")     ryser_max_n     = std::min(30, std::stoi(next_val()));
        else if (arg == "--frontier-n")      frontier_n      = std::min(34, std::max(18, std::stoi(next_val())));
        else if (arg == "--no-frontier")     run_frontier    = false;
        else if (arg == "--no-thermal-wait") no_thermal_wait = true;
        else if (arg == "--allow-bad-flags") allow_bad_flags = true;
        else if (arg == "--out-dir")         out_dir         = next_val();
        else if (arg == "--thermal")         thermal         = next_val();
        else if (arg == "--device")          device          = next_val();
        else if (arg == "--seed")            seed0           = std::stoull(next_val());
        else if (arg == "--source-sha256")   source_sha      = next_val();
    }

#ifdef __FAST_MATH__
    const bool fast_math = true;
#else
    const bool fast_math = false;
#endif
#if defined(__OPTIMIZE__)
    const bool opt_on = true;
#else
    const bool opt_on = false;
#endif
#if defined(__VERSION__)
    const char* compiler_ver = __VERSION__;
#else
    const char* compiler_ver = "unknown";
#endif

    double t_boot_c = read_temp_celsius();
    std::cout << "====================================================================\n";
    std::cout << "  BOSON PERMANENT v2.5 [FROZEN AUTOPILOT] - Single-Run Full Suite\n";
    std::cout << "====================================================================\n";
    std::cout << "  Source SHA-256 : " << source_sha << "\n";
    std::cout << "  Compiler / Opt : " << compiler_ver << " | "
              << (opt_on ? "OPTIMIZED (-O2/-O3)" : "ERROR (-O0 UNOPTIMIZED!)") << "\n";
    std::cout << "  SIMD Backend   : " << SIMD_BACKEND << "\n";
    std::cout << "  Ref Precision  : " << QREAL_BACKEND << " (" << sizeof(qreal)*8 << "-bit)\n";
    std::cout << "  Strict IEEE754 : "
              << (fast_math ? "ERROR (-ffast-math ON!)" : "YES (-ffast-math OFF, FP_CONTRACT OFF)") << "\n";
    std::cout << "  Threads / Reps : T=" << threads << " (hw=" << std::thread::hardware_concurrency()
              << "), reps=" << reps << "\n";
    std::cout << "  Device/Thermal : " << device << " | " << thermal
              << " | boot_C=" << (t_boot_c > 0 ? std::to_string(t_boot_c) : "NA") << "\n";
    std::cout << "  Suite Plan     : Seeds=30(N<=16), Bin128(N<=" << acc_max_n
              << "), Scale(N=" << scale_n << "), Speed+Ryser(N=" << speed_min_n << ".." << max_n
              << "), Frontier(N=" << (run_frontier ? frontier_n : 0) << ")\n";
    std::cout << "====================================================================\n\n";

    // Poka-Yoke compile-flag guards: refuse to waste user time on bad compiler flags!
    if (!allow_bad_flags && (!opt_on || fast_math)) {
        std::cerr << "FATAL COMPILER FLAG CHECK:\n";
        if (!opt_on) {
            std::cerr << "  - Optimization is OFF (-O0)! In Cxxdroid -> Settings -> Compiler arguments,\n"
                      << "    set uppercase:  -O3 -ffp-contract=off\n";
        }
        if (fast_math) {
            std::cerr << "  - -ffast-math is ON! Remove -ffast-math from Compiler arguments.\n";
        }
        return 1;
    }

    // Pre-flight thermal check: if phone starts warm (>40.0 C), let it cool before timing
    double t_ready_c = smart_thermal_guard("PREFLIGHT", 38.5, 40.0, 0, 90, no_thermal_wait);

    {
        std::ofstream mf(out_dir + "/run_metadata.txt");
        mf << "version=2.5_frozen_autopilot\n"
           << "source_sha256=" << source_sha << "\n"
           << "compiler=" << compiler_ver << "\n"
           << "optimized=" << (opt_on ? "YES" : "NO") << "\n"
           << "simd_backend=" << SIMD_BACKEND << "\n"
           << "qreal_backend=" << QREAL_BACKEND << "\n"
           << "fast_math=" << (fast_math ? "ON" : "OFF") << "\n"
           << "fp_contract=OFF\n"
           << "threads=" << threads << "\n"
           << "hw_concurrency=" << std::thread::hardware_concurrency() << "\n"
           << "reps=" << reps << "\n"
           << "seeds_per_n=" << seeds_per_n << "\n"
           << "seeds_max_n=" << seeds_max_n << "\n"
           << "acc_max_n=" << acc_max_n << "\n"
           << "scale_n=" << scale_n << "\n"
           << "speed_min_n=" << speed_min_n << "\n"
           << "max_n=" << max_n << "\n"
           << "ryser_max_n=" << ryser_max_n << "\n"
           << "frontier_n=" << (run_frontier ? frontier_n : 0) << "\n"
           << "seed=" << seed0 << "\n"
           << "device=" << device << "\n"
           << "thermal=" << thermal << "\n"
           << "sensor_boot_C=" << t_boot_c << "\n"
           << "sensor_ready_C=" << t_ready_c << "\n";
    }

    // ------------------------------------------------------------------------
    // PART 1: EXACT VALIDATION VS LEIBNIZ + THREAD DETERMINISM + 17-DIGIT REF
    // ------------------------------------------------------------------------
    std::cout << "[PART 1] Exact Validation vs. Leibniz & Bit-Exact Thread Determinism\n";
    bool all_pass = true;
    std::vector<std::vector<cd>> xplat_A8;
    cd xplat_permG(0.0, 0.0), xplat_permR(0.0, 0.0);

    for (int N : {5, 6, 7, 8}) {
        for (bool submat : {false, true}) {
            int M = submat ? (N * N) : N;
            auto inst = generate_haar_submatrix(N, M, seed0 + static_cast<uint64_t>(N),
                                                submat ? "boson_submat" : "full_haar");
            ColMajorSoA soa(inst.A);
            cd p_leib  = perm_leibniz(inst.A);
            cd p_g1    = perm_glynn_dynamic<true>(soa, 1);
            cd p_gmt   = perm_glynn_dynamic<true>(soa, threads);
            cd p_ryser = perm_ryser_dynamic<true>(soa, threads);
            double eg  = std::abs(p_gmt - p_leib) / std::abs(p_leib);
            double er  = std::abs(p_ryser - p_leib) / std::abs(p_leib);
            double det_diff = std::abs(p_g1 - p_gmt);
            bool ok = (eg < 1e-12) && (er < 1e-11) && (inst.ortho_err < 1e-13) && (det_diff == 0.0);
            if (!ok) all_pass = false;

            auto fl = std::cout.flags(); auto pr = std::cout.precision();
            std::cout << "  N=" << N << " M=" << std::setw(2) << M
                      << " (" << std::setw(12) << inst.regime << ")"
                      << " | chk=0x" << hex64(inst.checksum)
                      << " | errG=" << std::scientific << std::setprecision(2) << eg
                      << " | errR=" << er
                      << " | det1T=MT:" << (det_diff == 0.0 ? "EXACT" : "DIFF")
                      << " | " << (ok ? "PASS" : "FAIL") << "\n";
            std::cout.flags(fl); std::cout.precision(pr);

            if (N == 8 && submat) {
                xplat_A8 = inst.A;
                xplat_permG = p_gmt;
                xplat_permR = p_ryser;
                std::ofstream rcsv(out_dir + "/cross_platform_ref_N8.csv");
                rcsv << "row,col,re,im,re_hex,im_hex\n";
                rcsv << std::scientific << std::setprecision(17);
                for (int r = 0; r < N; ++r) {
                    for (int c = 0; c < N; ++c) {
                        double re = inst.A[r][c].real(), im = inst.A[r][c].imag();
                        rcsv << r << "," << c << "," << re << "," << im << ","
                             << hexfloat_str(re) << "," << hexfloat_str(im) << "\n";
                    }
                }
                rcsv << "-1,-1," << p_gmt.real() << "," << p_gmt.imag() << ","
                     << hexfloat_str(p_gmt.real()) << "," << hexfloat_str(p_gmt.imag()) << "\n";
                rcsv << "-2,-2," << p_ryser.real() << "," << p_ryser.imag() << ","
                     << hexfloat_str(p_ryser.real()) << "," << hexfloat_str(p_ryser.imag()) << "\n";
            }
        }
    }
    if (!all_pass) { std::cerr << "FATAL: Unit test failed!\n"; return 1; }
    std::cout << "\n";

    // ------------------------------------------------------------------------
    // PART 2A: 30-SEED STATISTICAL AUDIT (MATCHED TILE VS TILE & PLAIN VS PLAIN)
    // ------------------------------------------------------------------------
    std::cout << "[PART 2A] 30-Seed Audit vs. " << QREAL_BACKEND
              << " (Matched 2-way+Tile, Higham kappa, N = 8.." << seeds_max_n << ")\n";
    std::ofstream s30_csv(out_dir + "/accuracy_30seeds.csv");
    s30_csv << "device,source_sha256,regime,N,M,seed,checksum_hex,abs_perm_q128,theory_rms,"
            << "sum_abs_glynn,sum_abs_ryser,kappa_glynn,kappa_ryser,kappa_ratio_R_over_G,"
            << "gauss_exp_ratio,"
            << "rel_err_glynn_plain,rel_err_ryser_plain,err_ratio_plain,"
            << "rel_err_glynn_tile,rel_err_ryser_tile,err_ratio_tile\n";

    std::cout << std::left << std::setw(13) << "Regime" << std::setw(4) << "N"
              << std::setw(8)  << "E[R/G]"
              << std::setw(19) << "kR/kG med[IQR]"
              << std::setw(9)  << "k_mean"
              << std::setw(19) << "eR/eG(tile) [IQR]"
              << std::setw(8)  << "e_mean" << "wins\n";

    for (bool submat : {false, true}) {
        for (int N = 8; N <= seeds_max_n; N += 2) {
            int M = submat ? (N * N) : N;
            std::string reg = submat ? "boson_submat" : "full_haar";
            double rms_th = theoretical_rms_perm(N, M);
            double th_er  = gaussian_expectation_ratio(N);

            std::vector<double> v_krat, v_erat_tile;
            double sum_sa_g = 0.0, sum_sa_r = 0.0;
            int wins = 0;

            for (int s = 0; s < seeds_per_n; ++s) {
                uint64_t sd = 10000ULL * static_cast<uint64_t>(N) + static_cast<uint64_t>(s);
                auto inst = generate_haar_submatrix(N, M, sd, reg);
                ColMajorSoA soa(inst.A);

                c128 pq = perm_glynn_q128(inst.A, threads);
                double mag_q = c128_abs_double(pq);

                auto gp = perm_glynn_static<true, false, false, true>(soa, threads);
                auto rp = perm_ryser_static<true, false, true>(soa, threads);
                cd   gt = perm_glynn_dynamic<true>(soa, threads);
                cd   rt = perm_ryser_dynamic<true>(soa, threads);

                double kg = gp.sum_abs_scaled / (mag_q + 1e-300);
                double kr = rp.sum_abs_scaled / (mag_q + 1e-300);
                sum_sa_g += gp.sum_abs_scaled;
                sum_sa_r += rp.sum_abs_scaled;

                double e_gp = c128_rel_err(gp.value, pq);
                double e_rp = c128_rel_err(rp.value, pq);
                double e_gt = c128_rel_err(gt, pq);
                double e_rt = c128_rel_err(rt, pq);
                double kr_rat = kr / (kg + 1e-300);
                double er_pln = e_rp / (e_gp + 1e-30);
                double er_til = e_rt / (e_gt + 1e-30);
                if (e_gt < e_rt) wins++;

                v_krat.push_back(kr_rat);
                v_erat_tile.push_back(er_til);

                s30_csv << device << "," << source_sha << "," << reg << "," << N << "," << M << ","
                        << sd << "," << hex64(inst.checksum) << ","
                        << std::scientific << std::setprecision(17) << mag_q << ","
                        << std::setprecision(8) << rms_th << ","
                        << gp.sum_abs_scaled << "," << rp.sum_abs_scaled << ","
                        << kg << "," << kr << ","
                        << std::fixed << std::setprecision(3) << kr_rat << "," << th_er << ","
                        << std::scientific << std::setprecision(6)
                        << e_gp << "," << e_rp << "," << std::fixed << std::setprecision(3) << er_pln << ","
                        << std::scientific << std::setprecision(6)
                        << e_gt << "," << e_rt << "," << std::fixed << std::setprecision(3) << er_til << "\n";
            }

            auto dk = summarize_dist(v_krat);
            auto de = summarize_dist(v_erat_tile);
            std::ostringstream sk, se;
            sk << std::fixed << std::setprecision(1) << dk.med << "[" << dk.q25 << "-" << dk.q75 << "]";
            se << std::fixed << std::setprecision(1) << de.med << "[" << de.q25 << "-" << de.q75 << "]";

            auto fl = std::cout.flags(); auto pr = std::cout.precision();
            std::cout << std::left << std::setw(13) << reg << std::setw(4) << N
                      << std::fixed << std::setprecision(1) << std::setw(8) << th_er
                      << std::setw(19) << sk.str()
                      << std::setw(9)  << dk.mean
                      << std::setw(19) << se.str()
                      << std::setw(8)  << de.mean
                      << wins << "/" << seeds_per_n
                      << " (empE=" << std::setprecision(1) << (sum_sa_r / sum_sa_g) << ")\n";
            std::cout.flags(fl); std::cout.precision(pr);
        }
    }
    s30_csv.flush();
    std::cout << "\n";

    // ------------------------------------------------------------------------
    // PART 2B: EXTENDED SINGLE-SEED BINARY128 AUDIT (N = 8..acc_max_n = 22)
    // ------------------------------------------------------------------------
    std::cout << "[PART 2B] Extended Single-Seed Audit vs. " << QREAL_BACKEND
              << " (Matched Tile vs Tile, N = 8.." << acc_max_n << ")\n";
    std::ofstream acc_csv(out_dir + "/accuracy_extended.csv");
    acc_csv << "device,thermal,source_sha256,regime,N,M,seed,checksum_hex,ortho_err,"
            << "abs_perm_q128,theory_rms,kappa_glynn,kappa_ryser,kappa_ratio_R_over_G,gauss_exp_ratio,"
            << "rel_err_glynn_plain,rel_err_ryser_plain,err_ratio_plain,"
            << "rel_err_glynn_tile,rel_err_ryser_tile,err_ratio_tile\n";

    std::cout << std::left << std::setw(13) << "Regime" << std::setw(4) << "N"
              << std::setw(11) << "|perm_q|" << std::setw(11) << "err_G_tile"
              << std::setw(11) << "err_R_tile" << std::setw(9)  << "eR/eG"
              << std::setw(10) << "kR/kG" << "err_G_pln\n";

    for (bool submat : {false, true}) {
        for (int N = 8; N <= acc_max_n; N += 2) {
            int M = submat ? (N * N) : N;
            std::string reg = submat ? "boson_submat" : "full_haar";
            auto inst = generate_haar_submatrix(N, M, seed0 + static_cast<uint64_t>(N), reg);
            ColMajorSoA soa(inst.A);

            c128 pq = perm_glynn_q128(inst.A, threads);
            double mag_q = c128_abs_double(pq);
            double rms_th = theoretical_rms_perm(N, M);
            double th_er  = gaussian_expectation_ratio(N);

            auto gp = perm_glynn_static<true, false, false, true>(soa, threads);
            auto rp = perm_ryser_static<true, false, true>(soa, threads);
            cd   gt = perm_glynn_dynamic<true>(soa, threads);
            cd   rt = perm_ryser_dynamic<true>(soa, threads);

            double kg = gp.sum_abs_scaled / (mag_q + 1e-300);
            double kr = rp.sum_abs_scaled / (mag_q + 1e-300);
            double e_gp = c128_rel_err(gp.value, pq);
            double e_rp = c128_rel_err(rp.value, pq);
            double e_gt = c128_rel_err(gt, pq);
            double e_rt = c128_rel_err(rt, pq);
            double kr_rat = kr / (kg + 1e-300);
            double er_pln = e_rp / (e_gp + 1e-30);
            double er_til = e_rt / (e_gt + 1e-30);

            auto fl = std::cout.flags(); auto pr = std::cout.precision();
            std::cout << std::left << std::setw(13) << reg << std::setw(4) << N
                      << std::scientific << std::setprecision(2)
                      << std::setw(11) << mag_q << std::setw(11) << e_gt
                      << std::setw(11) << e_rt
                      << std::fixed << std::setprecision(1) << std::setw(9) << er_til
                      << std::setw(10) << kr_rat
                      << std::scientific << std::setprecision(2) << e_gp << "\n";
            std::cout.flags(fl); std::cout.precision(pr);

            acc_csv << device << "," << thermal << "," << source_sha << "," << reg << ","
                    << N << "," << M << "," << (seed0 + static_cast<uint64_t>(N)) << ","
                    << hex64(inst.checksum) << "," << std::scientific << std::setprecision(6)
                    << inst.ortho_err << "," << std::setprecision(17) << mag_q << ","
                    << std::setprecision(8) << rms_th << "," << kg << "," << kr << ","
                    << std::fixed << std::setprecision(3) << kr_rat << "," << th_er << ","
                    << std::scientific << std::setprecision(6)
                    << e_gp << "," << e_rp << "," << std::fixed << std::setprecision(3) << er_pln << ","
                    << std::scientific << std::setprecision(6)
                    << e_gt << "," << e_rt << "," << std::fixed << std::setprecision(3) << er_til << "\n";
        }
    }
    acc_csv.flush();
    std::cout << "\n";

    // ------------------------------------------------------------------------
    // PART 3: THREAD SCALING SWEEP (RUNS WHILE DEVICE IS COOL!)
    // ------------------------------------------------------------------------
    smart_thermal_guard("BEFORE_SCALING", 39.0, 40.5, 0, 45, no_thermal_wait);
    std::cout << "[PART 3] Thread Scaling: Static vs. Deterministic Atomic Tiles (N=" << scale_n
              << ", M=" << (scale_n * scale_n) << ", reps=" << reps << ")\n";
    std::ofstream sc_csv(out_dir + "/thread_scaling.csv");
    sc_csv << "device,thermal,source_sha256,simd,N,M,scheduler,threads,reps,"
           << "med_s,min_s,max_s,speedup_vs_1T,efficiency_pct,med_MT_per_s\n";

    auto inst_sc = generate_haar_submatrix(scale_n, scale_n * scale_n, seed0, "boson_submat");
    ColMajorSoA soa_sc(inst_sc.A);
    double terms_sc = static_cast<double>(1ULL << (scale_n - 1));

    std::vector<int> t_list = {1};
    for (int t : {2, 3, 4, 6, 8, 12, 16}) {
        if (t < threads) t_list.push_back(t);
    }
    if (threads > 1) t_list.push_back(threads);

    std::cout << std::left << std::setw(6) << "T"
              << std::setw(11) << "stat_med" << std::setw(9) << "stat_sp"
              << std::setw(11) << "tile_med" << std::setw(9) << "tile_sp"
              << std::setw(9)  << "eff(%)"   << "tile_MT/s\n";

    double t1_stat = 0.0, t1_tile = 0.0;
    for (int t : t_list) {
        auto ts_stat = benchmark_fn([&]() {
            return perm_glynn_static<true, true, false, false>(soa_sc, t).value;
        }, reps, (scale_n <= 24));
        auto ts_tile = benchmark_fn([&]() {
            return perm_glynn_dynamic<true>(soa_sc, t);
        }, reps, (scale_n <= 24));

        if (t == 1) { t1_stat = ts_stat.med_s; t1_tile = ts_tile.med_s; }
        double sp_s = t1_stat / ts_stat.med_s;
        double sp_d = t1_tile / ts_tile.med_s;
        double eff_s = (sp_s / static_cast<double>(t)) * 100.0;
        double eff_d = (sp_d / static_cast<double>(t)) * 100.0;
        double mt_s = (terms_sc / ts_stat.med_s) / 1e6;
        double mt_d = (terms_sc / ts_tile.med_s) / 1e6;

        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << std::left << std::setw(6) << t << std::fixed << std::setprecision(4)
                  << std::setw(11) << ts_stat.med_s << std::setprecision(2) << std::setw(9) << sp_s
                  << std::setprecision(4) << std::setw(11) << ts_tile.med_s
                  << std::setprecision(2) << std::setw(9) << sp_d
                  << std::setprecision(1) << std::setw(9) << eff_d
                  << mt_d << "\n";
        std::cout.flags(fl); std::cout.precision(pr);

        sc_csv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
               << scale_n << "," << (scale_n * scale_n) << ",static," << t << "," << reps << ","
               << std::fixed << std::setprecision(6) << ts_stat.med_s << "," << ts_stat.min_s << "," << ts_stat.max_s << ","
               << std::setprecision(3) << sp_s << "," << std::setprecision(2) << eff_s << ","
               << std::setprecision(3) << mt_s << "\n";
        sc_csv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
               << scale_n << "," << (scale_n * scale_n) << ",atomic_tile," << t << "," << reps << ","
               << std::fixed << std::setprecision(6) << ts_tile.med_s << "," << ts_tile.min_s << "," << ts_tile.max_s << ","
               << std::setprecision(3) << sp_d << "," << std::setprecision(2) << eff_d << ","
               << std::setprecision(3) << mt_d << "\n";
    }
    sc_csv.flush();
    std::cout << "\n";

    // ------------------------------------------------------------------------
    // PART 4: SPEED & DRIFT BENCHMARK (N = 20..28, WITH FAIR RYSER UP TO N=28)
    // ------------------------------------------------------------------------
    std::cout << "[PART 4] Speed & Drift Benchmark (Regime B: M=N^2, N=" << speed_min_n << ".." << max_n
              << ", reps=" << reps << ", T=" << threads << ")\n";
    std::ofstream spd_csv(out_dir + "/speed_benchmark.csv");
    spd_csv << "device,thermal,source_sha256,simd,fast_math,regime,N,M,seed,checksum_hex,threads,reps,"
            << "algorithm,med_s,min_s,max_s,med_MT_per_s,temp_before_C,temp_after_C,"
            << "perm_re,perm_im,abs_perm,rel_diff_vs_glynn_tile\n";

    std::cout << std::left << std::setw(4) << "N"
              << std::setw(9)  << "G_v1"   << std::setw(9)  << "G_1T"
              << std::setw(9)  << "G_stat" << std::setw(24) << "G_tile med[min-max]"
              << std::setw(24) << "R_tile med[min-max]"
              << std::setw(6)  << "R/G"    << std::setw(7)  << "MT/s" << "|perm|\n";

    std::vector<ArchiveSpeedRow> archive_rows;
    double n28_glynn_med_s = -1.0;

    for (int N = speed_min_n; N <= max_n; N += 2) {
        int M = N * N;
        auto inst = generate_haar_submatrix(N, M, seed0, "boson_submat");
        ColMajorSoA soa(inst.A);
        bool warmup = (N <= 24);
        double terms_g = static_cast<double>(1ULL << (N - 1));
        double terms_r = static_cast<double>(1ULL << N);

        if (N >= 26) {
            smart_thermal_guard("N" + std::to_string(N) + "_GTILE", 39.0, 40.5, (N >= 28 ? 5 : 0), 50, no_thermal_wait);
        }
        auto t_gtile = benchmark_fn([&]() {
            return perm_glynn_dynamic<true>(soa, threads);
        }, reps, warmup);
        cd ref_val = t_gtile.last_val;
        double ref_mag = std::abs(ref_val);
        if (N == 28) n28_glynn_med_s = t_gtile.med_s;

        if (N >= 28) {
            smart_thermal_guard("N" + std::to_string(N) + "_GSTAT", 39.0, 40.5, 5, 50, no_thermal_wait);
        }
        auto t_gstat = benchmark_fn([&]() {
            return perm_glynn_static<true, true, false, false>(soa, threads).value;
        }, reps, warmup);

        auto log_row = [&](const std::string& algo, int T_used, int r_used,
                           const TimingSummary& ts, double terms) {
            double mtps = (terms / ts.med_s) / 1e6;
            double rdiff = (ref_mag > 0.0) ? (std::abs(ts.last_val - ref_val) / ref_mag) : 0.0;
            spd_csv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
                    << (fast_math ? "ON" : "OFF") << ",boson_submat," << N << "," << M << ","
                    << seed0 << "," << hex64(inst.checksum) << ","
                    << T_used << "," << r_used << "," << algo << ","
                    << std::fixed << std::setprecision(6) << ts.med_s << "," << ts.min_s << "," << ts.max_s << ","
                    << std::setprecision(3) << mtps << ","
                    << std::setprecision(1) << ts.temp_before_c << "," << ts.temp_after_c << ","
                    << std::scientific << std::setprecision(17)
                    << ts.last_val.real() << "," << ts.last_val.imag() << "," << std::abs(ts.last_val) << ","
                    << std::setprecision(3) << rdiff << "\n";
            spd_csv.flush();
            archive_rows.push_back(ArchiveSpeedRow{
                N, T_used, r_used, algo, ts.med_s, ts.min_s, ts.max_s, mtps,
                ts.temp_before_c, ts.temp_after_c, ts.last_val, rdiff
            });
        };

        log_row("glynn_v2_5_tile_2way_MT", threads, reps, t_gtile, terms_g);
        log_row("glynn_v2_5_static_2way_MT", threads, reps, t_gstat, terms_g);

        double v1_med = -1.0, g1_med = -1.0, r_med = -1.0;
        std::string r_str = "-";
        if (N <= 24) {
            auto t_v1 = benchmark_fn([&]() { return perm_glynn_v1(inst.A, threads); }, reps, warmup);
            v1_med = t_v1.med_s;
            log_row("glynn_v1_orig_MT", threads, reps, t_v1, terms_g);

            auto t_g1 = benchmark_fn([&]() {
                return perm_glynn_dynamic<true>(soa, 1);
            }, reps, warmup);
            g1_med = t_g1.med_s;
            log_row("glynn_v2_5_tile_2way_1T", 1, reps, t_g1, terms_g);
        }
        if (N <= ryser_max_n) {
            if (N >= 26) {
                smart_thermal_guard("N" + std::to_string(N) + "_RTILE", 39.0, 40.5, (N >= 28 ? 8 : 0), 55, no_thermal_wait);
            }
            auto t_ry = benchmark_fn([&]() {
                return perm_ryser_dynamic<true>(soa, threads);
            }, reps, warmup);
            r_med = t_ry.med_s;
            log_row("ryser_v2_5_tile_2way_MT", threads, reps, t_ry, terms_r);
            std::ostringstream rmm;
            rmm << std::fixed << std::setprecision(4) << t_ry.med_s
                << "[" << t_ry.min_s << "-" << t_ry.max_s << "]";
            r_str = rmm.str();
        }
        if (N >= 24) {
            auto t_gnoref = benchmark_fn([&]() {
                return perm_glynn_static<true, false, false, false>(soa, threads).value;
            }, 1, false);
            log_row("glynn_v2_5_static_noref_MT", threads, 1, t_gnoref, terms_g);
        }

        double mtps_best = (terms_g / t_gtile.med_s) / 1e6;
        std::ostringstream gmm;
        gmm << std::fixed << std::setprecision(4) << t_gtile.med_s
            << "[" << t_gtile.min_s << "-" << t_gtile.max_s << "]";

        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << std::left << std::setw(4) << N << std::fixed << std::setprecision(4);
        if (v1_med > 0) std::cout << std::setw(9) << v1_med; else std::cout << std::setw(9) << "-";
        if (g1_med > 0) std::cout << std::setw(9) << g1_med; else std::cout << std::setw(9) << "-";
        std::cout << std::setw(9) << t_gstat.med_s << std::setw(24) << gmm.str()
                  << std::setw(24) << r_str;
        if (r_med > 0) std::cout << std::setprecision(2) << std::setw(6) << (r_med / t_gtile.med_s);
        else           std::cout << std::setw(6) << "-";
        std::cout << std::setprecision(1) << std::setw(7) << mtps_best
                  << std::scientific << std::setprecision(3) << ref_mag << "\n";
        std::cout.flags(fl); std::cout.precision(pr);
    }
    std::cout << "\n";

    // ------------------------------------------------------------------------
    // PART 5: INTEGRATED COLD FRONTIER N=30 (THERMALLY PACED REPS + DRIFT)
    // ------------------------------------------------------------------------
    if (run_frontier) {
        const int N = frontier_n;
        const int M = N * N;
        std::cout << "[PART 5] Integrated Cold Frontier N=" << N << " (M=" << M
                  << ", reps=" << reps << ", T=" << threads << ", Auto-Thermal Paced)\n";
        auto inst = generate_haar_submatrix(N, M, seed0, "boson_submat");
        ColMajorSoA soa(inst.A);
        double terms_g = static_cast<double>(1ULL << (N - 1));

        std::ofstream fcsv(out_dir + "/frontier_n30.csv");
        fcsv << "device,thermal,source_sha256,simd,N,M,seed,checksum_hex,threads,"
             << "rep,algorithm,time_s,MT_per_s,temp_before_C,temp_after_C,"
             << "perm_re,perm_im,abs_perm,rel_diff_vs_rep1\n";

        std::vector<double> times;
        cd ref_val(0.0, 0.0);
        double tb_first = -1.0, ta_last = -1.0;

        for (int r = 1; r <= reps; ++r) {
            smart_thermal_guard("N" + std::to_string(N) + "_REP" + std::to_string(r),
                                38.8, 39.5, (r == 1 ? 15 : 20), 65, no_thermal_wait);
            double tb = read_temp_celsius();
            if (r == 1) tb_first = tb;
            auto t0 = Clock::now();
            cd val = perm_glynn_dynamic<true>(soa, threads);
            double dt = std::chrono::duration<double>(Clock::now() - t0).count();
            double ta = read_temp_celsius();
            ta_last = ta;
            if (r == 1) ref_val = val;
            double rdiff = std::abs(val - ref_val) / std::abs(ref_val);
            double mtps = (terms_g / dt) / 1e6;
            times.push_back(dt);

            auto fl = std::cout.flags(); auto pr = std::cout.precision();
            std::cout << "  rep=" << r << "/" << reps
                      << " | time=" << std::fixed << std::setprecision(4) << dt << "s"
                      << " | MT/s=" << std::setprecision(1) << mtps
                      << " | T=" << std::setprecision(1) << tb << "->" << ta << "C"
                      << " | perm=(" << std::scientific << std::setprecision(17)
                      << val.real() << "," << val.imag() << ")"
                      << " | rdiff=" << std::setprecision(2) << rdiff << "\n";
            std::cout.flags(fl); std::cout.precision(pr);

            fcsv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
                 << N << "," << M << "," << seed0 << "," << hex64(inst.checksum) << "," << threads << ","
                 << r << ",glynn_v2_5_tile_2way_MT,"
                 << std::fixed << std::setprecision(6) << dt << ","
                 << std::setprecision(3) << mtps << ","
                 << std::setprecision(1) << tb << "," << ta << ","
                 << std::scientific << std::setprecision(17) << val.real() << "," << val.imag() << ","
                 << std::abs(val) << "," << std::setprecision(3) << rdiff << "\n";
            fcsv.flush();
        }

        // 1 thermally-cooled pass without row-sum refresh to quantify N=30 drift
        smart_thermal_guard("N" + std::to_string(N) + "_NOREF", 38.8, 39.8, 18, 60, no_thermal_wait);
        double tb_nr = read_temp_celsius();
        auto t0_nr = Clock::now();
        cd val_nr = perm_glynn_static<true, false, false, false>(soa, threads).value;
        double dt_nr = std::chrono::duration<double>(Clock::now() - t0_nr).count();
        double ta_nr = read_temp_celsius();
        double rdiff_nr = std::abs(val_nr - ref_val) / std::abs(ref_val);
        double mtps_nr = (terms_g / dt_nr) / 1e6;

        {
            auto fl = std::cout.flags(); auto pr = std::cout.precision();
            std::cout << "  noref | time=" << std::fixed << std::setprecision(4) << dt_nr << "s"
                      << " | MT/s=" << std::setprecision(1) << mtps_nr
                      << " | T=" << std::setprecision(1) << tb_nr << "->" << ta_nr << "C"
                      << " | drift_vs_tile=" << std::scientific << std::setprecision(3) << rdiff_nr << "\n";
            std::cout.flags(fl); std::cout.precision(pr);
        }

        fcsv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
             << N << "," << M << "," << seed0 << "," << hex64(inst.checksum) << "," << threads << ","
             << 1 << ",glynn_v2_5_static_noref_MT,"
             << std::fixed << std::setprecision(6) << dt_nr << ","
             << std::setprecision(3) << mtps_nr << ","
             << std::setprecision(1) << tb_nr << "," << ta_nr << ","
             << std::scientific << std::setprecision(17) << val_nr.real() << "," << val_nr.imag() << ","
             << std::abs(val_nr) << "," << std::setprecision(3) << rdiff_nr << "\n";
        fcsv.flush();

        std::vector<double> stimes = times;
        std::sort(stimes.begin(), stimes.end());
        auto ds = summarize_dist(stimes);
        double med_mtps = (terms_g / ds.med) / 1e6;

        // Also record N=30 summary into speed_benchmark.csv & console archive
        spd_csv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
                << (fast_math ? "ON" : "OFF") << ",boson_submat," << N << "," << M << ","
                << seed0 << "," << hex64(inst.checksum) << ","
                << threads << "," << reps << ",glynn_v2_5_tile_2way_MT,"
                << std::fixed << std::setprecision(6) << ds.med << "," << stimes.front() << "," << stimes.back() << ","
                << std::setprecision(3) << med_mtps << ","
                << std::setprecision(1) << tb_first << "," << ta_last << ","
                << std::scientific << std::setprecision(17)
                << ref_val.real() << "," << ref_val.imag() << "," << std::abs(ref_val) << ",0.000e+00\n";
        spd_csv << device << "," << thermal << "," << source_sha << "," << SIMD_BACKEND << ","
                << (fast_math ? "ON" : "OFF") << ",boson_submat," << N << "," << M << ","
                << seed0 << "," << hex64(inst.checksum) << ","
                << threads << ",1,glynn_v2_5_static_noref_MT,"
                << std::fixed << std::setprecision(6) << dt_nr << "," << dt_nr << "," << dt_nr << ","
                << std::setprecision(3) << mtps_nr << ","
                << std::setprecision(1) << tb_nr << "," << ta_nr << ","
                << std::scientific << std::setprecision(17)
                << val_nr.real() << "," << val_nr.imag() << "," << std::abs(val_nr) << ","
                << std::setprecision(3) << rdiff_nr << "\n";
        spd_csv.flush();

        archive_rows.push_back(ArchiveSpeedRow{
            N, threads, reps, "glynn_v2_5_tile_2way_MT", ds.med, stimes.front(), stimes.back(),
            med_mtps, tb_first, ta_last, ref_val, 0.0
        });
        archive_rows.push_back(ArchiveSpeedRow{
            N, threads, 1, "glynn_v2_5_static_noref_MT", dt_nr, dt_nr, dt_nr,
            mtps_nr, tb_nr, ta_nr, val_nr, rdiff_nr
        });

        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << "  [FRONTIER SUMMARY] N=" << N << " chk=0x" << hex64(inst.checksum)
                  << " | med=" << std::fixed << std::setprecision(4) << ds.med
                  << "s [" << stimes.front() << "-" << stimes.back() << "s] ("
                  << std::setprecision(1) << med_mtps << " MT/s)";
        if (n28_glynn_med_s > 0.0 && N == 30) {
            std::cout << " | ratio_N30/N28=" << std::setprecision(2) << (ds.med / n28_glynn_med_s) << "x";
        }
        std::cout << "\n\n";
        std::cout.flags(fl); std::cout.precision(pr);
    }

    // ------------------------------------------------------------------------
    // PART 6: SELF-CONTAINED CONSOLE ARCHIVE (ONE COPY-PASTE HAS 100% OF DATA)
    // ------------------------------------------------------------------------
    std::cout << "[PART 6A] Compact Speed & Drift Archive (N,T,reps,algo,med_s,min_s,max_s,MT/s,Tb,Ta,|perm|,rdiff)\n";
    for (const auto& r : archive_rows) {
        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << "  SPD," << r.N << "," << r.T << "," << r.reps << "," << r.algo << ","
                  << std::fixed << std::setprecision(6) << r.med_s << "," << r.min_s << "," << r.max_s << ","
                  << std::setprecision(2) << r.mtps << ","
                  << std::setprecision(1) << r.temp_b << "," << r.temp_a << ","
                  << std::scientific << std::setprecision(17) << std::abs(r.val) << ","
                  << std::setprecision(3) << r.rdiff << "\n";
        std::cout.flags(fl); std::cout.precision(pr);
    }

    std::cout << "\n[PART 6B] Cross-Platform 17-Digit Reference (N=8, M=64: r,c,re,im)\n";
    {
        auto fl = std::cout.flags(); auto pr = std::cout.precision();
        std::cout << std::scientific << std::setprecision(17);
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                std::cout << "  X8," << r << "," << c << ","
                          << xplat_A8[r][c].real() << "," << xplat_A8[r][c].imag() << "\n";
            }
        }
        std::cout << "  X8,-1,-1," << xplat_permG.real() << "," << xplat_permG.imag() << "\n";
        std::cout << "  X8,-2,-2," << xplat_permR.real() << "," << xplat_permR.imag() << "\n";
        std::cout.flags(fl); std::cout.precision(pr);
    }

    std::cout << "\n[AUTOPILOT COMPLETE] All CSVs written to: " << out_dir << "\n";
    return 0;
}
