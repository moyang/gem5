// ============================================================================
// Ligra Graph Processing Benchmarks (ISCA 2020 Table III)
//
// Implements all 8 Ligra kernels ported to the HCC/DTS work-stealing runtime
// with an integrated deterministic RMAT CSR graph generator (matching Ligra's
// rMatGraph distribution: a=0.5, b=0.1, c=0.1, avg degree ~10):
//   - ligra-bc    : Betweenness Centrality (Brandes)
//   - ligra-bf    : Bellman-Ford Single-Source Shortest Paths
//   - ligra-bfs   : Breadth-First Search
//   - ligra-bfsbv : Bit-Vector Optimized Breadth-First Search
//   - ligra-cc    : Connected Components (Label Propagation)
//   - ligra-mis   : Maximal Independent Set (Luby)
//   - ligra-radii : Graph Radii Estimation
//   - ligra-tc    : Triangle Counting
//
// Usage:
//   ligra_bench_<mode> -a <bc|bf|bfs|bfsbv|cc|mis|radii|tc> -n <verts> -g <grain> -t <threads>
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
// Deterministic RMAT CSR Graph Generator (generated serially before ROI)
// ----------------------------------------------------------------------------
struct CSRGraph {
    int32_t n = 0;
    int64_t m = 0;
    std::vector<int32_t> row_ptr;
    std::vector<int32_t> col_idx;
    std::vector<int32_t> weights; // for Bellman-Ford
};

static inline uint32_t rmat_hash(uint32_t a) {
    a = (a + 0x7ed55d16u) + (a << 12);
    a = (a ^ 0xc761c23cu) ^ (a >> 19);
    a = (a + 0x165667b1u) + (a << 5);
    a = (a + 0xd3a2646cu) ^ (a << 9);
    a = (a + 0xfd7046c5u) + (a << 3);
    a = (a ^ 0xb55a4f09u) ^ (a >> 16);
    return a;
}

static CSRGraph generate_rmat(int32_t num_verts, int avg_deg, bool undirected, bool sort_adj) {
    // Round up to power of 2 for RMAT recursive quadrants, then clamp to num_verts
    int32_t p2 = 1;
    while (p2 < num_verts) p2 <<= 1;
    int64_t target_edges = static_cast<int64_t>(num_verts) * avg_deg;

    std::vector<std::pair<int32_t, int32_t>> edges;
    edges.reserve(static_cast<size_t>(undirected ? target_edges * 2 : target_edges));

    for (int64_t e = 0; e < target_edges; ++e) {
        int32_t u = 0, v = 0;
        int32_t step = p2 >> 1;
        uint32_t h = rmat_hash(static_cast<uint32_t>(e) ^ 0x9E3779B9u);
        while (step > 0) {
            h = rmat_hash(h);
            uint32_t r = h & 0x3FFu; // 0..1023 (a=0.5->512, b=0.1->102, c=0.1->102, d=0.3->308)
            if (r < 512u) {
                // top-left
            } else if (r < 614u) {
                v |= step;
            } else if (r < 716u) {
                u |= step;
            } else {
                u |= step;
                v |= step;
            }
            step >>= 1;
        }
        u %= num_verts;
        v %= num_verts;
        if (u != v) {
            edges.emplace_back(u, v);
            if (undirected) edges.emplace_back(v, u);
        }
    }

    CSRGraph g;
    g.n = num_verts;
    g.row_ptr.assign(num_verts + 1, 0);
    for (const auto &p : edges) g.row_ptr[p.first + 1]++;
    for (int32_t i = 0; i < num_verts; ++i) g.row_ptr[i + 1] += g.row_ptr[i];

    g.m = g.row_ptr[num_verts];
    g.col_idx.resize(static_cast<size_t>(g.m));
    std::vector<int32_t> cur = g.row_ptr;
    for (const auto &p : edges) {
        g.col_idx[cur[p.first]++] = p.second;
    }

    if (sort_adj) {
        // Deduplicate & sort adjacency lists (required for Triangle Counting)
        std::vector<int32_t> new_row(num_verts + 1, 0);
        std::vector<int32_t> new_col;
        new_col.reserve(g.col_idx.size());
        for (int32_t u = 0; u < num_verts; ++u) {
            int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
            std::sort(g.col_idx.begin() + s, g.col_idx.begin() + e);
            int32_t prev = -1;
            for (int32_t idx = s; idx < e; ++idx) {
                int32_t v = g.col_idx[idx];
                if (v != prev && v != u) {
                    new_col.push_back(v);
                    prev = v;
                }
            }
            new_row[u + 1] = static_cast<int32_t>(new_col.size());
        }
        g.row_ptr.swap(new_row);
        g.col_idx.swap(new_col);
        g.m = static_cast<int64_t>(g.col_idx.size());
    }

    g.weights.resize(static_cast<size_t>(g.m));
    for (int64_t i = 0; i < g.m; ++i) {
        g.weights[i] = static_cast<int32_t>((i * 17 + 3) % 16) + 1;
    }
    return g;
}

// Find a high-degree start vertex so BFS/BC/BF explore the giant component
static int32_t pick_source_vertex(const CSRGraph &g) {
    int32_t best = 0, best_deg = -1;
    for (int32_t u = 0; u < g.n; ++u) {
        int32_t deg = g.row_ptr[u + 1] - g.row_ptr[u];
        if (deg > best_deg) {
            best_deg = deg;
            best = u;
        }
    }
    return best;
}

// ----------------------------------------------------------------------------
// 1. ligra-bfs : Breadth-First Search
// ----------------------------------------------------------------------------
static void run_ligra_bfs(const CSRGraph &g, int64_t grain, int nthreads) {
    int32_t src = pick_source_vertex(g);
    std::vector<int32_t> parents(g.n, -1);
    std::vector<int32_t> frontier_a(g.n), frontier_b(g.n);
    std::vector<uint8_t> in_next(g.n, 0);

    run_with_runtime(nthreads, [&]() {
        parents[src] = src;
        frontier_a[0] = src;
        int32_t f_size = 1;
        volatile int32_t next_cnt = 0;

        while (f_size > 0) {
            next_cnt = 0;
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t u = frontier_a[idx];
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    if (parents[v] == -1 && cas_i32(&parents[v], -1, u)) {
                        int32_t pos = amo_add_w(&next_cnt, 1);
                        frontier_b[pos] = v;
                    }
                }
            });
            f_size = amo_or_w(&next_cnt, 0);
            frontier_a.swap(frontier_b);
        }
    });

    int32_t visited = 0;
    for (int32_t u = 0; u < g.n; ++u) if (parents[u] != -1) visited++;
    printf("[ligra-bfs] n=%d m=%lld grain=%lld visited=%d\n",
           g.n, (long long)g.m, (long long)grain, visited);
}

// ----------------------------------------------------------------------------
// 2. ligra-bfsbv : Bit-Vector Optimized Breadth-First Search
// ----------------------------------------------------------------------------
static void run_ligra_bfsbv(const CSRGraph &g, int64_t grain, int nthreads) {
    int32_t src = pick_source_vertex(g);
    int32_t nwords = (g.n + 31) / 32;
    std::vector<uint32_t> visited_bv(nwords, 0);
    std::vector<int32_t> parents(g.n, -1);
    std::vector<int32_t> frontier_a(g.n), frontier_b(g.n);

    run_with_runtime(nthreads, [&]() {
        parents[src] = src;
        visited_bv[src >> 5] = (1u << (src & 31));
        frontier_a[0] = src;
        int32_t f_size = 1;
        volatile int32_t next_cnt = 0;

        while (f_size > 0) {
            next_cnt = 0;
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t u = frontier_a[idx];
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    uint32_t mask = 1u << (v & 31);
                    uint32_t w = visited_bv[v >> 5];
                    if ((w & mask) == 0) {
                        uint32_t prev = amo_or_u32(&visited_bv[v >> 5], mask);
                        if ((prev & mask) == 0) {
                            parents[v] = u;
                            int32_t pos = amo_add_w(&next_cnt, 1);
                            frontier_b[pos] = v;
                        }
                    }
                }
            });
            f_size = amo_or_w(&next_cnt, 0);
            frontier_a.swap(frontier_b);
        }
    });

    int32_t visited = 0;
    for (int32_t u = 0; u < g.n; ++u) if (parents[u] != -1) visited++;
    printf("[ligra-bfsbv] n=%d m=%lld grain=%lld visited=%d\n",
           g.n, (long long)g.m, (long long)grain, visited);
}

// ----------------------------------------------------------------------------
// 3. ligra-bc : Brandes Betweenness Centrality
// ----------------------------------------------------------------------------
static void run_ligra_bc(const CSRGraph &g, int64_t grain, int nthreads) {
    int32_t src = pick_source_vertex(g);
    std::vector<int32_t> dist(g.n, -1);
    std::vector<float> num_paths(g.n, 0.0f);
    std::vector<float> deps(g.n, 0.0f);
    std::vector<std::vector<int32_t>> levels;
    std::vector<int32_t> cur_f(g.n), next_f(g.n);

    run_with_runtime(nthreads, [&]() {
        dist[src] = 0;
        num_paths[src] = 1.0f;
        cur_f[0] = src;
        int32_t f_size = 1;
        int32_t level = 0;
        volatile int32_t next_cnt = 0;

        // Forward BFS phase accumulating shortest-path counts
        while (f_size > 0) {
            levels.emplace_back(cur_f.begin(), cur_f.begin() + f_size);
            next_cnt = 0;
            int32_t next_lvl = level + 1;
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t u = cur_f[idx];
                float pu = num_paths[u];
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    int32_t dv = dist[v];
                    if (dv == -1) {
                        if (cas_i32(&dist[v], -1, next_lvl)) {
                            int32_t pos = amo_add_w(&next_cnt, 1);
                            next_f[pos] = v;
                        }
                        dv = amo_or_w(&dist[v], 0);
                    }
                    if (dv == next_lvl) {
                        atomic_add_f32(&num_paths[v], pu);
                    }
                }
            });
            f_size = amo_or_w(&next_cnt, 0);
            cur_f.swap(next_f);
            level = next_lvl;
        }

        // Backward dependency accumulation phase
        for (int32_t lvl = static_cast<int32_t>(levels.size()) - 2; lvl >= 0; --lvl) {
            const auto &lf = levels[lvl];
            int32_t next_lvl = lvl + 1;
            parallel_for(0, static_cast<int64_t>(lf.size()), grain, [&](int64_t idx) {
                int32_t u = lf[idx];
                float pu = num_paths[u];
                float acc = 0.0f;
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    if (dist[v] == next_lvl && num_paths[v] > 0.0f) {
                        acc += (pu / num_paths[v]) * (1.0f + deps[v]);
                    }
                }
                deps[u] = acc;
            });
        }
    });

    double sum = 0.0;
    for (float d : deps) sum += d;
    printf("[ligra-bc] n=%d m=%lld grain=%lld levels=%zu dep_sum=%.2f\n",
           g.n, (long long)g.m, (long long)grain, levels.size(), sum);
}

// ----------------------------------------------------------------------------
// 4. ligra-bf : Bellman-Ford Single-Source Shortest Paths
// ----------------------------------------------------------------------------
static void run_ligra_bf(const CSRGraph &g, int64_t grain, int nthreads) {
    int32_t src = pick_source_vertex(g);
    static constexpr int32_t INF = 0x3fffffff;
    std::vector<int32_t> dist(g.n, INF);
    std::vector<int32_t> in_next(g.n, 0);
    std::vector<int32_t> frontier_a(g.n), frontier_b(g.n);

    run_with_runtime(nthreads, [&]() {
        dist[src] = 0;
        frontier_a[0] = src;
        int32_t f_size = 1;
        volatile int32_t next_cnt = 0;
        int iter = 0;

        while (f_size > 0 && iter < g.n) {
            next_cnt = 0;
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t u = frontier_a[idx];
                int32_t du = dist[u];
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    int32_t nd = du + g.weights[k];
                    if (nd < dist[v] && write_min_i32(&dist[v], nd)) {
                        if (cas_i32(&in_next[v], 0, 1)) {
                            int32_t pos = amo_add_w(&next_cnt, 1);
                            frontier_b[pos] = v;
                        }
                    }
                }
            });
            f_size = amo_or_w(&next_cnt, 0);
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                in_next[frontier_b[idx]] = 0;
            });
            frontier_a.swap(frontier_b);
            iter++;
        }
    });

    int64_t sum = 0;
    int32_t reached = 0;
    for (int32_t d : dist) {
        if (d < INF) { sum += d; reached++; }
    }
    printf("[ligra-bf] n=%d m=%lld grain=%lld reached=%d dist_sum=%lld\n",
           g.n, (long long)g.m, (long long)grain, reached, (long long)sum);
}

// ----------------------------------------------------------------------------
// 5. ligra-cc : Connected Components (Label Propagation)
// ----------------------------------------------------------------------------
static void run_ligra_cc(const CSRGraph &g, int64_t grain, int nthreads) {
    std::vector<int32_t> comp(g.n);
    std::vector<int32_t> in_next(g.n, 0);
    std::vector<int32_t> frontier_a(g.n), frontier_b(g.n);
    for (int32_t i = 0; i < g.n; ++i) {
        comp[i] = i;
        frontier_a[i] = i;
    }

    run_with_runtime(nthreads, [&]() {
        int32_t f_size = g.n;
        volatile int32_t next_cnt = 0;

        while (f_size > 0) {
            next_cnt = 0;
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t u = frontier_a[idx];
                int32_t cu = comp[u];
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    if (cu < comp[v] && write_min_i32(&comp[v], cu)) {
                        if (cas_i32(&in_next[v], 0, 1)) {
                            int32_t pos = amo_add_w(&next_cnt, 1);
                            frontier_b[pos] = v;
                        }
                    }
                }
            });
            f_size = amo_or_w(&next_cnt, 0);
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                in_next[frontier_b[idx]] = 0;
            });
            frontier_a.swap(frontier_b);
        }
    });

    int32_t num_comps = 0;
    for (int32_t i = 0; i < g.n; ++i) if (comp[i] == i) num_comps++;
    printf("[ligra-cc] n=%d m=%lld grain=%lld components=%d\n",
           g.n, (long long)g.m, (long long)grain, num_comps);
}

// ----------------------------------------------------------------------------
// 6. ligra-mis : Maximal Independent Set (Luby / Blelloch-style)
// ----------------------------------------------------------------------------
static void run_ligra_mis(const CSRGraph &g, int64_t grain, int nthreads) {
    // 0 = undecided, 1 = in MIS, 2 = excluded
    std::vector<int32_t> status(g.n, 0);
    std::vector<int32_t> selected(g.n, 0);
    std::vector<int32_t> active(g.n), next_active(g.n);
    for (int32_t i = 0; i < g.n; ++i) active[i] = i;

    run_with_runtime(nthreads, [&]() {
        int32_t a_size = g.n;
        volatile int32_t next_cnt = 0;

        while (a_size > 0) {
            // Phase 1 (race-free): vertices with lowest ID among undecided neighbors
            // mark themselves in selected[] while status[] is strictly read-only.
            parallel_for(0, a_size, grain, [&](int64_t idx) {
                int32_t u = active[idx];
                if (status[u] != 0) return;
                bool is_min = true;
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    if (status[v] == 0 && v < u) {
                        is_min = false;
                        break;
                    }
                }
                selected[u] = is_min ? 1 : 0;
            });

            // Phase 2: commit selected MIS vertices and exclude their neighbors
            parallel_for(0, a_size, grain, [&](int64_t idx) {
                int32_t u = active[idx];
                if (selected[u]) {
                    status[u] = 1;
                    int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                    for (int32_t k = s; k < e; ++k) {
                        int32_t v = g.col_idx[k];
                        if (status[v] == 0) {
                            cas_i32(&status[v], 0, 2);
                        }
                    }
                }
            });

            // Phase 3: compact remaining undecided vertices
            next_cnt = 0;
            parallel_for(0, a_size, grain, [&](int64_t idx) {
                int32_t u = active[idx];
                if (status[u] == 0) {
                    int32_t pos = amo_add_w(&next_cnt, 1);
                    next_active[pos] = u;
                }
            });
            a_size = amo_or_w(&next_cnt, 0);
            active.swap(next_active);
        }
    });

    int32_t mis_cnt = 0;
    for (int32_t st : status) if (st == 1) mis_cnt++;
    printf("[ligra-mis] n=%d m=%lld grain=%lld mis_size=%d\n",
           g.n, (long long)g.m, (long long)grain, mis_cnt);
}

// ----------------------------------------------------------------------------
// 7. ligra-radii : Graph Radii Estimation (64-source parallel bitmask BFS)
// ----------------------------------------------------------------------------
static void run_ligra_radii(const CSRGraph &g, int64_t grain, int nthreads) {
    std::vector<int32_t> radii(g.n, -1);
    std::vector<uint64_t> visited(g.n, 0);
    std::vector<uint64_t> next_visited(g.n, 0);
    std::vector<int32_t> frontier_a(g.n), frontier_b(g.n);
    std::vector<int32_t> in_next(g.n, 0);

    run_with_runtime(nthreads, [&]() {
        int32_t num_src = std::min<int32_t>(64, g.n);
        for (int32_t s = 0; s < num_src; ++s) {
            int32_t v = static_cast<int32_t>((static_cast<uint64_t>(s) * 2654435761ULL) % g.n);
            visited[v] |= (1ULL << s);
            next_visited[v] |= (1ULL << s);
            radii[v] = 0;
            frontier_a[s] = v;
        }
        int32_t f_size = num_src;
        int32_t round = 0;
        volatile int32_t next_cnt = 0;

        while (f_size > 0) {
            round++;
            next_cnt = 0;
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t u = frontier_a[idx];
                uint64_t vu = visited[u];
                int32_t s = g.row_ptr[u], e = g.row_ptr[u + 1];
                for (int32_t k = s; k < e; ++k) {
                    int32_t v = g.col_idx[k];
                    uint64_t old_v = next_visited[v];
                    if ((old_v | vu) != old_v) {
                        uint64_t prev = amo_or_u64(&next_visited[v], vu);
                        if ((prev | vu) != prev) {
                            radii[v] = round;
                            if (cas_i32(&in_next[v], 0, 1)) {
                                int32_t pos = amo_add_w(&next_cnt, 1);
                                frontier_b[pos] = v;
                            }
                        }
                    }
                }
            });
            f_size = amo_or_w(&next_cnt, 0);
            parallel_for(0, f_size, grain, [&](int64_t idx) {
                int32_t v = frontier_b[idx];
                visited[v] = next_visited[v];
                in_next[v] = 0;
            });
            frontier_a.swap(frontier_b);
        }
    });

    int32_t max_r = 0;
    int64_t sum_r = 0;
    for (int32_t r : radii) {
        if (r > max_r) max_r = r;
        if (r >= 0) sum_r += r;
    }
    printf("[ligra-radii] n=%d m=%lld grain=%lld max_radius=%d sum_radii=%lld\n",
           g.n, (long long)g.m, (long long)grain, max_r, (long long)sum_r);
}

// ----------------------------------------------------------------------------
// 8. ligra-tc : Triangle Counting (Sorted Adjacency Intersection)
// ----------------------------------------------------------------------------
static void run_ligra_tc(const CSRGraph &g, int64_t grain, int nthreads) {
    std::vector<int64_t> counts(g.n, 0);

    run_with_runtime(nthreads, [&]() {
        parallel_for(0, g.n, grain, [&](int64_t u) {
            int32_t su = g.row_ptr[u], eu = g.row_ptr[u + 1];
            int64_t local_tri = 0;
            for (int32_t i = su; i < eu; ++i) {
                int32_t v = g.col_idx[i];
                if (v <= u) continue;
                // Intersect adj(u) and adj(v) for w > v
                int32_t p = i + 1;
                int32_t q = g.row_ptr[v], ev = g.row_ptr[v + 1];
                while (p < eu && q < ev) {
                    int32_t a = g.col_idx[p];
                    int32_t b = g.col_idx[q];
                    if (a == b) {
                        if (a > v) local_tri++;
                        p++; q++;
                    } else if (a < b) {
                        p++;
                    } else {
                        q++;
                    }
                }
            }
            counts[u] = local_tri;
        });
    });

    int64_t total_tri = 0;
    for (int64_t c : counts) total_tri += c;
    printf("[ligra-tc] n=%d m=%lld grain=%lld triangles=%lld\n",
           g.n, (long long)g.m, (long long)grain, (long long)total_tri);
}

// ----------------------------------------------------------------------------
// Main CLI Entrypoint
// ----------------------------------------------------------------------------
int main(int argc, char **argv) {
    const char *app = "bfs";
    int32_t n = 8192;
    int avg_deg = 10;
    int64_t grain = 32;
    int nthreads = 64;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-a") == 0 && i + 1 < argc) app = argv[++i];
        else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-d") == 0 && i + 1 < argc) avg_deg = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-g") == 0 && i + 1 < argc) grain = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) nthreads = std::atoi(argv[++i]);
    }

    bool undirected = (std::strcmp(app, "cc") == 0 ||
                       std::strcmp(app, "mis") == 0 ||
                       std::strcmp(app, "tc") == 0);
    bool sort_adj = (std::strcmp(app, "tc") == 0);

    CSRGraph g = generate_rmat(n, avg_deg, undirected, sort_adj);

    if (std::strcmp(app, "bc") == 0) run_ligra_bc(g, grain, nthreads);
    else if (std::strcmp(app, "bf") == 0) run_ligra_bf(g, grain, nthreads);
    else if (std::strcmp(app, "bfs") == 0) run_ligra_bfs(g, grain, nthreads);
    else if (std::strcmp(app, "bfsbv") == 0) run_ligra_bfsbv(g, grain, nthreads);
    else if (std::strcmp(app, "cc") == 0) run_ligra_cc(g, grain, nthreads);
    else if (std::strcmp(app, "mis") == 0) run_ligra_mis(g, grain, nthreads);
    else if (std::strcmp(app, "radii") == 0) run_ligra_radii(g, grain, nthreads);
    else if (std::strcmp(app, "tc") == 0) run_ligra_tc(g, grain, nthreads);
    else {
        fprintf(stderr, "Unknown ligra app: %s\n", app);
        return 1;
    }
    return 0;
}
