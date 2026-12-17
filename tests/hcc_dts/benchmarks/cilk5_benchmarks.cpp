// ============================================================================
// Cilk-5 Dynamic Task-Parallel Benchmarks (ISCA 2020 Table III)
//
// Implements all 5 Cilk-5 kernels ported to the HCC/DTS work-stealing runtime:
//   - cilk5-cs : Parallel Mergesort (cilksort, recursive spawn-and-sync)
//   - cilk5-lu : Blocked LU Matrix Decomposition (recursive spawn-and-sync)
//   - cilk5-mm : Blocked Matrix Multiplication (recursive spawn-and-sync)
//   - cilk5-mt : Cache-Oblivious Matrix Transpose (recursive spawn-and-sync)
//   - cilk5-nq : Backtracking N-Queens (parallel_for / recursive)
//
// Usage:
//   cilk5_bench_<mode> -a <cs|lu|mm|mt|nq> -n <input> -g <grain> -t <threads>
// ============================================================================

#include "../runtime/ws_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace hcc_ws;

// ----------------------------------------------------------------------------
// 1. cilk5-cs : Parallel Mergesort (Cilk-5 cilksort)
// ----------------------------------------------------------------------------
static int64_t cs_binsearch(const int32_t *arr, int64_t lo, int64_t hi, int32_t key) {
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void cs_merge(const int32_t *a, int64_t na,
                     const int32_t *b, int64_t nb,
                     int32_t *dst, int64_t grain) {
    if (na < nb) {
        cs_merge(b, nb, a, na, dst, grain);
        return;
    }
    if (na == 0) return;
    if (na + nb <= grain) {
        int64_t i = 0, j = 0, k = 0;
        while (i < na && j < nb) {
            dst[k++] = (a[i] <= b[j]) ? a[i++] : b[j++];
        }
        while (i < na) dst[k++] = a[i++];
        while (j < nb) dst[k++] = b[j++];
        return;
    }
    int64_t ma = na / 2;
    int32_t pivot = a[ma];
    int64_t mb = cs_binsearch(b, 0, nb, pivot);
    dst[ma + mb] = pivot;
    parallel_invoke(
        [&]() { cs_merge(a, ma, b, mb, dst, grain); },
        [&]() { cs_merge(a + ma + 1, na - ma - 1, b + mb, nb - mb, dst + ma + mb + 1, grain); }
    );
}

static void cs_sort(int32_t *arr, int32_t *tmp, int64_t n, int64_t grain) {
    if (n <= grain) {
        std::sort(arr, arr + n);
        return;
    }
    int64_t q1 = n / 4;
    int64_t q2 = n / 2;
    int64_t q3 = q2 + (n - q2) / 2;

    parallel_invoke(
        [&]() {
            parallel_invoke(
                [&]() { cs_sort(arr, tmp, q1, grain); },
                [&]() { cs_sort(arr + q1, tmp + q1, q2 - q1, grain); }
            );
        },
        [&]() {
            parallel_invoke(
                [&]() { cs_sort(arr + q2, tmp + q2, q3 - q2, grain); },
                [&]() { cs_sort(arr + q3, tmp + q3, n - q3, grain); }
            );
        }
    );

    parallel_invoke(
        [&]() { cs_merge(arr, q1, arr + q1, q2 - q1, tmp, grain); },
        [&]() { cs_merge(arr + q2, q3 - q2, arr + q3, n - q3, tmp + q2, grain); }
    );

    cs_merge(tmp, q2, tmp + q2, n - q2, arr, grain);
}

static uint64_t run_cilk5_cs(int64_t n, int64_t grain, int nthreads) {
    std::vector<int32_t> arr(n), tmp(n);
    uint32_t s = 0xCAFEBABEu;
    for (int64_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        arr[i] = static_cast<int32_t>(s);
    }

    run_with_runtime(nthreads, [&]() {
        cs_sort(arr.data(), tmp.data(), n, grain);
    });

    bool ok = true;
    uint64_t cksum = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (i > 0 && arr[i] < arr[i - 1]) ok = false;
        cksum = cksum * 131u + static_cast<uint32_t>(arr[i]);
    }
    printf("[cilk5-cs] n=%lld grain=%lld sorted=%d checksum=%llx\n",
           (long long)n, (long long)grain, (int)ok, (unsigned long long)cksum);
    if (!ok) std::exit(2);
    return cksum;
}

// ----------------------------------------------------------------------------
// 2. cilk5-lu : Blocked Recursive LU Matrix Decomposition (Cilk-5 lu)
// ----------------------------------------------------------------------------
static constexpr int LU_BS = 16;

static void lu_block_factor(double *A, int n, int bi, int bj) {
    for (int k = 0; k < LU_BS; ++k) {
        double piv = A[(bi + k) * n + (bj + k)];
        for (int i = k + 1; i < LU_BS; ++i) {
            A[(bi + i) * n + (bj + k)] /= piv;
            double lik = A[(bi + i) * n + (bj + k)];
            for (int j = k + 1; j < LU_BS; ++j) {
                A[(bi + i) * n + (bj + j)] -= lik * A[(bi + k) * n + (bj + j)];
            }
        }
    }
}

static void lu_lower_solve(double *A, int n, int bRow, int bCol, int bDiag) {
    for (int i = 0; i < LU_BS; ++i) {
        for (int k = 0; k < i; ++k) {
            double lik = A[(bDiag + i) * n + (bDiag + k)];
            for (int j = 0; j < LU_BS; ++j) {
                A[(bRow + i) * n + (bCol + j)] -= lik * A[(bRow + k) * n + (bCol + j)];
            }
        }
    }
}

static void lu_upper_solve(double *A, int n, int bRow, int bCol, int bDiag) {
    for (int i = 0; i < LU_BS; ++i) {
        for (int k = 0; k < LU_BS; ++k) {
            double ukk = A[(bDiag + k) * n + (bDiag + k)];
            A[(bRow + i) * n + (bCol + k)] /= ukk;
            double lik = A[(bRow + i) * n + (bCol + k)];
            for (int j = k + 1; j < LU_BS; ++j) {
                A[(bRow + i) * n + (bCol + j)] -= lik * A[(bDiag + k) * n + (bDiag + j)];
            }
        }
    }
}

static void lu_schur_block(double *A, int n, int r, int c, int k) {
    for (int i = 0; i < LU_BS; ++i) {
        for (int t = 0; t < LU_BS; ++t) {
            double a_it = A[(r + i) * n + (k + t)];
            for (int j = 0; j < LU_BS; ++j) {
                A[(r + i) * n + (c + j)] -= a_it * A[(k + t) * n + (c + j)];
            }
        }
    }
}

static void lu_schur_rec(double *A, int n, int r0, int c0, int k0, int nb, int grain) {
    if (nb <= grain) {
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < nb; ++j)
                lu_schur_block(A, n, (r0 + i) * LU_BS, (c0 + j) * LU_BS, k0 * LU_BS);
        return;
    }
    int h = nb / 2;
    parallel_invoke(
        [&]() {
            parallel_invoke(
                [&]() { lu_schur_rec(A, n, r0, c0, k0, h, grain); },
                [&]() { lu_schur_rec(A, n, r0, c0 + h, k0, nb - h, grain); }
            );
        },
        [&]() {
            parallel_invoke(
                [&]() { lu_schur_rec(A, n, r0 + h, c0, k0, h, grain); },
                [&]() { lu_schur_rec(A, n, r0 + h, c0 + h, k0, nb - h, grain); }
            );
        }
    );
}

static uint64_t run_cilk5_lu(int64_t n, int64_t grain, int nthreads) {
    int nb = static_cast<int>((n + LU_BS - 1) / LU_BS);
    int N = nb * LU_BS;
    std::vector<double> A(static_cast<size_t>(N) * N, 0.0);
    uint32_t s = 0x13579BDFu;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            s = s * 1664525u + 1013904223u;
            double v = static_cast<double>(s & 0xFFu) / 256.0;
            A[i * N + j] = (i == j) ? (v + static_cast<double>(N)) : v;
        }
    }

    run_with_runtime(nthreads, [&]() {
        for (int k = 0; k < nb; ++k) {
            lu_block_factor(A.data(), N, k * LU_BS, k * LU_BS);
            if (k + 1 < nb) {
                parallel_invoke(
                    [&]() {
                        parallel_for(k + 1, nb, grain, [&](int64_t j) {
                            lu_lower_solve(A.data(), N, k * LU_BS, static_cast<int>(j) * LU_BS, k * LU_BS);
                        });
                    },
                    [&]() {
                        parallel_for(k + 1, nb, grain, [&](int64_t i) {
                            lu_upper_solve(A.data(), N, static_cast<int>(i) * LU_BS, k * LU_BS, k * LU_BS);
                        });
                    }
                );
                int rem = nb - (k + 1);
                if ((rem & (rem - 1)) == 0) {
                    lu_schur_rec(A.data(), N, k + 1, k + 1, k, rem, static_cast<int>(grain));
                } else {
                    parallel_for(0, static_cast<int64_t>(rem) * rem, grain, [&](int64_t idx) {
                        int ii = static_cast<int>(idx / rem);
                        int jj = static_cast<int>(idx % rem);
                        lu_schur_block(A.data(), N, (k + 1 + ii) * LU_BS, (k + 1 + jj) * LU_BS, k * LU_BS);
                    });
                }
            }
        }
    });

    double diag_sum = 0.0;
    for (int i = 0; i < N; ++i) diag_sum += A[i * N + i];
    uint64_t cksum = static_cast<uint64_t>(std::llround(diag_sum * 100.0));
    printf("[cilk5-lu] n=%d grain=%lld diag_sum=%.4f checksum=%llx\n",
           N, (long long)grain, diag_sum, (unsigned long long)cksum);
    return cksum;
}

// ----------------------------------------------------------------------------
// 3. cilk5-mm : Blocked Recursive Matrix Multiplication (Cilk-5 matmul)
// ----------------------------------------------------------------------------
static void mm_rec(const float *A, const float *B, float *C,
                   int n, int ar, int ac, int br, int bc, int cr, int cc,
                   int sz, int grain) {
    if (sz <= grain) {
        for (int i = 0; i < sz; ++i) {
            for (int k = 0; k < sz; ++k) {
                float a_ik = A[(ar + i) * n + (ac + k)];
                for (int j = 0; j < sz; ++j) {
                    C[(cr + i) * n + (cc + j)] += a_ik * B[(br + k) * n + (bc + j)];
                }
            }
        }
        return;
    }
    int h = sz / 2;
    // First 4 quadrants in parallel
    parallel_invoke(
        [&]() {
            parallel_invoke(
                [&]() { mm_rec(A, B, C, n, ar, ac, br, bc, cr, cc, h, grain); },
                [&]() { mm_rec(A, B, C, n, ar, ac, br, bc + h, cr, cc + h, h, grain); }
            );
        },
        [&]() {
            parallel_invoke(
                [&]() { mm_rec(A, B, C, n, ar + h, ac, br, bc, cr + h, cc, h, grain); },
                [&]() { mm_rec(A, B, C, n, ar + h, ac, br, bc + h, cr + h, cc + h, h, grain); }
            );
        }
    );
    // Second 4 quadrants accumulated in parallel
    parallel_invoke(
        [&]() {
            parallel_invoke(
                [&]() { mm_rec(A, B, C, n, ar, ac + h, br + h, bc, cr, cc, h, grain); },
                [&]() { mm_rec(A, B, C, n, ar, ac + h, br + h, bc + h, cr, cc + h, h, grain); }
            );
        },
        [&]() {
            parallel_invoke(
                [&]() { mm_rec(A, B, C, n, ar + h, ac + h, br + h, bc, cr + h, cc, h, grain); },
                [&]() { mm_rec(A, B, C, n, ar + h, ac + h, br + h, bc + h, cr + h, cc + h, h, grain); }
            );
        }
    );
}

static uint64_t run_cilk5_mm(int64_t n, int64_t grain, int nthreads) {
    int N = static_cast<int>(n);
    std::vector<float> A(static_cast<size_t>(N) * N);
    std::vector<float> B(static_cast<size_t>(N) * N);
    std::vector<float> C(static_cast<size_t>(N) * N, 0.0f);
    for (int i = 0; i < N * N; ++i) {
        A[i] = static_cast<float>((i * 7 + 3) % 19) * 0.25f;
        B[i] = static_cast<float>((i * 11 + 5) % 17) * 0.25f;
    }

    run_with_runtime(nthreads, [&]() {
        mm_rec(A.data(), B.data(), C.data(), N, 0, 0, 0, 0, 0, 0, N, static_cast<int>(grain));
    });

    double sum = 0.0;
    for (int i = 0; i < N * N; ++i) sum += C[i];
    uint64_t cksum = static_cast<uint64_t>(std::llround(sum));
    printf("[cilk5-mm] n=%d grain=%lld sum=%.2f checksum=%llx\n",
           N, (long long)grain, sum, (unsigned long long)cksum);
    return cksum;
}

// ----------------------------------------------------------------------------
// 4. cilk5-mt : Recursive Matrix Transpose (Cilk-5 mattranspose)
// ----------------------------------------------------------------------------
static void mt_rec(const int32_t *src, int32_t *dst, int n,
                   int r0, int r1, int c0, int c1, int grain) {
    int dr = r1 - r0;
    int dc = c1 - c0;
    if (dr <= grain && dc <= grain) {
        for (int i = r0; i < r1; ++i) {
            for (int j = c0; j < c1; ++j) {
                dst[static_cast<size_t>(j) * n + i] = src[static_cast<size_t>(i) * n + j];
            }
        }
        return;
    }
    if (dr >= dc) {
        int rm = r0 + dr / 2;
        parallel_invoke(
            [&]() { mt_rec(src, dst, n, r0, rm, c0, c1, grain); },
            [&]() { mt_rec(src, dst, n, rm, r1, c0, c1, grain); }
        );
    } else {
        int cm = c0 + dc / 2;
        parallel_invoke(
            [&]() { mt_rec(src, dst, n, r0, r1, c0, cm, grain); },
            [&]() { mt_rec(src, dst, n, r0, r1, cm, c1, grain); }
        );
    }
}

static uint64_t run_cilk5_mt(int64_t n, int64_t grain, int nthreads) {
    int N = static_cast<int>(n);
    std::vector<int32_t> src(static_cast<size_t>(N) * N);
    std::vector<int32_t> dst(static_cast<size_t>(N) * N, 0);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            src[static_cast<size_t>(i) * N + j] = i * 31 + j;
        }
    }

    run_with_runtime(nthreads, [&]() {
        mt_rec(src.data(), dst.data(), N, 0, N, 0, N, static_cast<int>(grain));
    });

    bool ok = true;
    uint64_t cksum = 0;
    for (int i = 0; i < N; i += std::max(1, N / 64)) {
        for (int j = 0; j < N; j += std::max(1, N / 64)) {
            int32_t got = dst[static_cast<size_t>(j) * N + i];
            int32_t exp = i * 31 + j;
            if (got != exp) ok = false;
            cksum = cksum * 131u + static_cast<uint32_t>(got);
        }
    }
    printf("[cilk5-mt] n=%d grain=%lld ok=%d checksum=%llx\n",
           N, (long long)grain, (int)ok, (unsigned long long)cksum);
    if (!ok) std::exit(2);
    return cksum;
}

// ----------------------------------------------------------------------------
// 5. cilk5-nq : Backtracking N-Queens (Cilk-5 nqueens)
// ----------------------------------------------------------------------------
static int64_t nq_serial(int n, int row, uint32_t cols, uint32_t d1, uint32_t d2) {
    if (row == n) return 1;
    int64_t count = 0;
    uint32_t avail = ((1u << n) - 1u) & ~(cols | d1 | d2);
    while (avail) {
        uint32_t bit = avail & (~avail + 1u);
        avail ^= bit;
        count += nq_serial(n, row + 1, cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1);
    }
    return count;
}

static int64_t nq_par(int n, int row, uint32_t cols, uint32_t d1, uint32_t d2, int cutoff) {
    if (row == n) return 1;
    if (row >= cutoff) {
        return nq_serial(n, row, cols, d1, d2);
    }
    int64_t sub[32];
    for (int c = 0; c < n; ++c) sub[c] = 0;
    parallel_for(0, n, 1, [&](int64_t c) {
        uint32_t bit = 1u << c;
        if (((cols | d1 | d2) & bit) == 0) {
            sub[c] = nq_par(n, row + 1, cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1, cutoff);
        }
    });
    int64_t total = 0;
    for (int c = 0; c < n; ++c) total += sub[c];
    return total;
}

static uint64_t run_cilk5_nq(int64_t n, int64_t grain, int nthreads) {
    int N = static_cast<int>(n);
    int cutoff = static_cast<int>(grain);
    int64_t solutions = 0;

    run_with_runtime(nthreads, [&]() {
        solutions = nq_par(N, 0, 0, 0, 0, cutoff);
    });

    printf("[cilk5-nq] n=%d cutoff=%d solutions=%lld\n",
           N, cutoff, (long long)solutions);
    return static_cast<uint64_t>(solutions);
}

// ----------------------------------------------------------------------------
// Main CLI Entrypoint
// ----------------------------------------------------------------------------
int main(int argc, char **argv) {
    const char *app = "cs";
    int64_t n = 65536;
    int64_t grain = 1024;
    int nthreads = 64;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-a") == 0 && i + 1 < argc) app = argv[++i];
        else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "-g") == 0 && i + 1 < argc) grain = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) nthreads = std::atoi(argv[++i]);
    }

    if (std::strcmp(app, "cs") == 0) run_cilk5_cs(n, grain, nthreads);
    else if (std::strcmp(app, "lu") == 0) run_cilk5_lu(n, grain, nthreads);
    else if (std::strcmp(app, "mm") == 0) run_cilk5_mm(n, grain, nthreads);
    else if (std::strcmp(app, "mt") == 0) run_cilk5_mt(n, grain, nthreads);
    else if (std::strcmp(app, "nq") == 0) run_cilk5_nq(n, grain, nthreads);
    else {
        fprintf(stderr, "Unknown cilk5 app: %s\n", app);
        return 1;
    }
    return 0;
}
