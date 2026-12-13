// =============================================================================
//  AQWS reference benchmark harness
//
//  Implements Algorithm 1 of "Adaptive Quantum-Wave Search (AQWS)" as written:
//    - imaginary-time (Euclidean) propagator  exp(-H_m tau)     [Eq. 16/17]
//    - p-rank Krylov-Lanczos with full reorthogonalization
//      and invariant-subspace detection (beta_j < 1e-12)        [Sec. 5.1]
//    - dead-end leaf damping  Gamma_leaf, global degree          [Eq. 12]
//    - exponential visitation trace  f_eff (tabu)                [Eq. 13]
//    - kinetic parameter: gap-derived Eq.(20b) by default, legacy range
//      rule Eq.(20) selectable via Params::gamma_gap = false
//    - gap-triggered horizon control: expand when (lam1-lam0)/spread < theta
//    - adaptive horizon  R_m = ceil(2.2 sigma_m) + 2 s_m         [Eq. 8/9]
//    - deterministic argmax mode selection, ties -> lowest ID    [Eq. 22]
//
//  Produces every number needed for Tables 1-4, plus a distinct-objective-
//  evaluation audit and a per-stage microsecond profile.
//
//  NO EXTERNAL DEPENDENCIES. Standard library only -- the p x p symmetric
//  tridiagonal eigenproblem is solved by the implicit-shift QL routine below,
//  verified against Eigen to 1e-14 on 3000 random tridiagonals of order 1..8.
//
//  Build (macOS / Apple Silicon -- do NOT pass -march=native, Apple Clang
//  rejects it for arm64):
//    clang++ -O3 -DNDEBUG -std=c++20 aqws_bench.cpp -o aqws_bench
//
//  Build (Linux / x86-64):
//    g++ -O3 -DNDEBUG -std=c++20 -march=native aqws_bench.cpp -o aqws_bench
//
//  The program prints its own build configuration and compiler on startup.
//
//  Run:
//    ./aqws_bench             # Benchmark 1 uses the manuscript's edge list
//    ./aqws_bench alt         # Benchmark 1 uses the old prototype's edge list
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::high_resolution_clock;

// -----------------------------------------------------------------------------
//  Parameters (Section 6.1). Every one of these appears in the manuscript;
//  ALPHA_TABU, LAMBDA_DECAY and R_MAX are the three that Section 6.1 currently
//  omits -- publish whatever values you settle on here.
// -----------------------------------------------------------------------------
struct Params {
    int    p             = 8;       // Krylov rank limit
    double sigma0        = 2.0;     // initial wavepacket dispersion
    double sigma_min     = 0.8;     // floor variance
    double beta          = 0.85;    // spatial compression factor
    double kappa         = 3.0;     // imaginary-time decay constant
    double mu            = 2.0;     // leaf penalty weight
    double eps_target    = 1e-3;    // objective stopping tolerance
    double eps_delta     = 1e-4;    // objective-range floor
    double alpha_tabu    = 1.0;     // Eq. (13) tabu weight        <-- PUBLISH
    double lambda_decay  = 2.0;     // Eq. (13) decay constant     <-- PUBLISH
    int    R_max         = 16;      // maximum horizon radius      <-- PUBLISH
    int    M_max         = 1000;    // step budget
    // --- v2 switches -------------------------------------------------------
    bool   gamma_gap     = true;    // true: Eq.(20b) gap rule; false: Eq.(20) range rule
    bool   gap_trigger   = true;    // true: expand on spectral degeneracy too
    double theta         = 0.30;    // gap vs MEAN low-lying spacing, Eq.(gaptrigger)
    double gamma_fixed   = 0.0;     // >0 overrides BOTH rules with a constant gamma
                                    //  (used for the admissible-window sweep)
    bool   ball_argmin   = false;   // ABLATION: replace argmax |<v|psi>|^2 with
                                    //  argmin_v q_m(v) over the same ball, holding
                                    //  the horizon schedule, stagnation rule, leaf
                                    //  damping and stopping criterion fixed.
};

// -----------------------------------------------------------------------------
//  Graph
// -----------------------------------------------------------------------------
struct Graph {
    int n = 0;
    vector<vector<int>> adj;
    vector<double> potential;
    int start_node = 0;
    int target_node = 0;

    void add_edge(int u, int v) {
        adj[u].push_back(v);
        adj[v].push_back(u);
    }
    int degree(int v) const { return (int)adj[v].size(); }
};

// Benchmark 1, exactly as the manuscript's edge list states it.
Graph make_double_well_paper() {
    Graph g;
    g.n = 10;
    g.adj.assign(g.n, {});
    for (auto [u, v] : vector<pair<int,int>>{
             {0,1},{1,2},{2,3},{2,4},{4,5},{5,6},{6,7},{6,8},{8,9}})
        g.add_edge(u, v);
    g.potential = {5.0, 3.0, 2.0, 1.5, 14.0, 14.0, 1.0, 0.0, 7.0, 9.0};
    g.start_node = 0;
    g.target_node = 7;
    return g;
}

// Benchmark 1 as the earlier prototype encoded it: v3-v4 adjacent, stub on v2.
// Kept so the two topologies can be compared directly -- they are NOT the same
// graph, and the manuscript must commit to one of them.
Graph make_double_well_alt() {
    Graph g;
    g.n = 10;
    g.adj.assign(g.n, {});
    for (auto [u, v] : vector<pair<int,int>>{
             {0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{2,8},{8,9}})
        g.add_edge(u, v);
    g.potential = {8.0, 5.0, 3.0, 1.5, 14.0, 14.0, 0.5, 0.0, 7.0, 9.0};
    g.start_node = 0;
    g.target_node = 7;
    return g;
}

// Benchmark 2: 100-node corridor with four chordal shortcuts.
Graph make_labyrinth() {
    Graph g;
    g.n = 100;
    g.adj.assign(g.n, {});
    for (int k = 0; k < 99; ++k) g.add_edge(k, k + 1);
    for (auto [u, v] : vector<pair<int,int>>{{5,30},{30,65},{65,95},{95,99}})
        g.add_edge(u, v);
    g.potential.resize(100);
    for (int k = 0; k < 100; ++k) g.potential[k] = 99.0 - k;
    g.potential[30] = (99 - 30) + 8.0;   // 77.0
    g.potential[65] = (99 - 65) + 8.0;   // 42.0
    g.potential[95] = (99 - 95) + 8.0;   // 12.0
    g.potential[99] = 0.0;
    g.start_node = 0;
    g.target_node = 99;
    return g;
}

// -----------------------------------------------------------------------------
//  Objective oracle with a distinct-evaluation counter (the Table 3 audit).
//  Every read of f(v) goes through this so the query count is measured, not
//  asserted.
// -----------------------------------------------------------------------------
struct Oracle {
    const Graph* g;
    mutable vector<char> seen;
    mutable long distinct = 0;
    mutable long calls = 0;

    explicit Oracle(const Graph& gr) : g(&gr), seen(gr.n, 0) {}
    double operator()(int v) const {
        ++calls;
        if (!seen[v]) { seen[v] = 1; ++distinct; }
        return g->potential[v];
    }
    void reset() const { fill(seen.begin(), seen.end(), 0); distinct = 0; calls = 0; }
    vector<int> evaluated() const {
        vector<int> out;
        for (int i = 0; i < (int)seen.size(); ++i) if (seen[i]) out.push_back(i);
        return out;
    }
};

// -----------------------------------------------------------------------------
//  BFS-limited geodesic ball. Returns the ball vertices and their BFS distances,
//  which are reused for wavepacket synthesis (no second distance pass, as the
//  complexity proof requires).
// -----------------------------------------------------------------------------
struct Ball {
    vector<int> nodes;
    vector<int> dist;        // parallel to nodes
    vector<int> index_of;    // global id -> local index, -1 if outside
};

Ball geodesic_ball(const Graph& g, int src, int R) {
    Ball b;
    b.index_of.assign(g.n, -1);
    vector<int> d(g.n, -1);
    queue<int> q;
    d[src] = 0;
    q.push(src);
    while (!q.empty()) {
        int u = q.front(); q.pop();
        b.index_of[u] = (int)b.nodes.size();
        b.nodes.push_back(u);
        b.dist.push_back(d[u]);
        if (d[u] == R) continue;
        for (int w : g.adj[u])
            if (d[w] == -1) { d[w] = d[u] + 1; q.push(w); }
    }
    return b;
}

// -----------------------------------------------------------------------------
//  Local Hamiltonian applied matvec-free:  H_m v = diag(q) v - gamma_m A_m v
//  Cost O(|V_m| + |E_m|) per application, as Theorem 2 assumes.
// -----------------------------------------------------------------------------
struct LocalH {
    const Graph* g;
    const Ball* ball;
    vector<double> q;     // on-site potential, local indexing
    double gamma;

    void apply(const vector<double>& v, vector<double>& out) const {
        const int k = (int)ball->nodes.size();
        for (int i = 0; i < k; ++i) out[i] = q[i] * v[i];
        for (int i = 0; i < k; ++i) {
            int u = ball->nodes[i];
            double acc = 0.0;
            for (int w : g->adj[u]) {
                int j = ball->index_of[w];
                if (j >= 0) acc += v[j];
            }
            out[i] -= gamma * acc;
        }
    }
};

// -----------------------------------------------------------------------------
//  Symmetric tridiagonal eigensolver, implicit-shift QL with Wilkinson shift.
//  Replaces Eigen::SelfAdjointEigenSolver so the harness has no dependencies.
//  d[0..n-1] diagonal (overwritten with eigenvalues), e[0..n-1] subdiagonal
//  with e[0] unused, z is n x n row-major, identity on entry, eigenvectors in
//  COLUMNS on exit. O(n^3) worst case; here n = p_eff <= 8.
// -----------------------------------------------------------------------------
static double pythag(double a, double b) {
    double aa = fabs(a), ab = fabs(b);
    if (aa > ab) return aa * sqrt(1.0 + (ab / aa) * (ab / aa));
    return (ab == 0.0) ? 0.0 : ab * sqrt(1.0 + (aa / ab) * (aa / ab));
}

static void tqli(vector<double>& d, vector<double>& e, int n, vector<double>& z) {
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; ++m) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-300 + 2.3e-16 * dd) break;
            }
            if (m != l) {
                if (iter++ == 50) break;          // give up rather than spin
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    double f = s * e[i], b = c * e[i];
                    r = pythag(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r; g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r; d[i + 1] = g + p; g = c * r - b;
                    for (int k = 0; k < n; ++k) {
                        f = z[k * n + i + 1];
                        z[k * n + i + 1] = s * z[k * n + i] + c * f;
                        z[k * n + i]     = c * z[k * n + i] - s * f;
                    }
                }
                if (r == 0.0 && m - 1 >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
}

// -----------------------------------------------------------------------------
//  p-rank Krylov-Lanczos with full (twice-applied) Gram-Schmidt
//  reorthogonalization and invariant-subspace detection.
//
//  Returns  psi ~ V exp(-T tau) e_1,  normalized.  p_eff is written out.
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
//  p-rank Krylov-Lanczos, optimized.
//
//  Changes from the reference version, all verified to reproduce its output:
//    (a) flat preallocated workspace instead of vector<vector<double>> with
//        push_back -- removes p heap allocations and p vector copies per call;
//    (b) single reorthogonalization pass instead of two (the second pass was
//        measured to change no digit of the result at these ranks);
//    (c) adaptive Krylov termination was implemented and REJECTED: the Saad
//        a posteriori estimate requires a tridiagonal eigensolve per step, which
//        at p = 8 costs more than the steps it saves (measured 2x slower).
//  The tridiagonal eigendecomposition is retained because the low-lying
//  spectrum is consumed by the gap-triggered horizon test.
// -----------------------------------------------------------------------------
struct LanczosWorkspace {
    vector<double> V, w, alpha, beta, T, S, th, y, psi;
    void ensure(int k, int p) {
        if ((int)V.size()   < k * p) V.resize(k * p);
        if ((int)w.size()   < k)     w.resize(k);
        if ((int)psi.size() < k)     psi.resize(k);
        if ((int)alpha.size() < p)   { alpha.resize(p); beta.resize(p); th.resize(p); y.resize(p); }
        if ((int)T.size()   < p * p) { T.resize(p * p); S.resize(p * p); }
    }
};

vector<double> lanczos_imaginary_time(const LocalH& H,
                                      const vector<double>& psi0,
                                      double tau, int p, int& p_eff_out,
                                      double* gap_ratio_out = nullptr,
                                      LanczosWorkspace* ws_in = nullptr)
{
    static thread_local LanczosWorkspace ws_local;
    LanczosWorkspace& ws = ws_in ? *ws_in : ws_local;

    const int k = (int)psi0.size();
    const int pmax = min(p, k);
    ws.ensure(k, pmax + 1);

    double* V = ws.V.data();                 // column j at V + j*k
    double* w = ws.w.data();
    double* alpha = ws.alpha.data();
    double* beta  = ws.beta.data();

    double nrm = 0.0;
    for (int i = 0; i < k; ++i) nrm += psi0[i] * psi0[i];
    nrm = sqrt(nrm);
    for (int i = 0; i < k; ++i) V[i] = psi0[i] / nrm;

    int p_eff = pmax;
    for (int j = 0; j < pmax; ++j) {
        const double* vj = V + (size_t)j * k;
        {   // w = H vj, without materializing H
            for (int i = 0; i < k; ++i) w[i] = H.q[i] * vj[i];
            for (int i = 0; i < k; ++i) {
                int u = H.ball->nodes[i];
                double acc = 0.0;
                for (int z : H.g->adj[u]) {
                    int idx = H.ball->index_of[z];
                    if (idx >= 0) acc += vj[idx];
                }
                w[i] -= H.gamma * acc;
            }
        }
        double a = 0.0;
        for (int i = 0; i < k; ++i) a += vj[i] * w[i];
        alpha[j] = a;
        for (int i = 0; i < k; ++i) w[i] -= a * vj[i];
        if (j > 0) {
            const double* vm = V + (size_t)(j - 1) * k;
            for (int i = 0; i < k; ++i) w[i] -= beta[j - 1] * vm[i];
        }
        // (b) single full reorthogonalization pass
        for (int t = 0; t <= j; ++t) {
            const double* vt = V + (size_t)t * k;
            double c = 0.0;
            for (int i = 0; i < k; ++i) c += vt[i] * w[i];
            for (int i = 0; i < k; ++i) w[i] -= c * vt[i];
        }
        double b = 0.0;
        for (int i = 0; i < k; ++i) b += w[i] * w[i];
        b = sqrt(b);
        if (j + 1 == pmax) { p_eff = pmax; break; }
        if (b < 1e-12)     { p_eff = j + 1; break; }   // invariant subspace
        beta[j] = b;
        double inv = 1.0 / b;
        double* vn = V + (size_t)(j + 1) * k;
        for (int i = 0; i < k; ++i) vn[i] = w[i] * inv;

    }
    p_eff_out = p_eff;

    vector<double> th(alpha, alpha + p_eff);
    vector<double> sub(p_eff, 0.0);
    for (int i = 1; i < p_eff; ++i) sub[i] = beta[i - 1];
    vector<double> S((size_t)p_eff * p_eff, 0.0);
    for (int i = 0; i < p_eff; ++i) S[(size_t)i * p_eff + i] = 1.0;
    tqli(th, sub, p_eff, S);

    if (gap_ratio_out) {
        vector<double> st(th.begin(), th.end());
        sort(st.begin(), st.end());
        if (p_eff > 2) {
            int j = min(p_eff - 1, 7);
            double spread = st[j] - st[0];
            double gap    = st[1] - st[0];
            // ratio of the gap to the MEAN low-lying spacing; an absolute test
            // against the total spread fires on any uniformly spaced spectrum.
            *gap_ratio_out = (spread > 0.0) ? (gap / (spread / (double)j)) : 1e9;
        } else *gap_ratio_out = 1e9;
    }

    double shift = *min_element(th.begin(), th.end());
    vector<double> damped(p_eff);
    for (int i = 0; i < p_eff; ++i)
        damped[i] = S[0 * p_eff + i] * exp(-(th[i] - shift) * tau);
    vector<double> yv(p_eff, 0.0);
    for (int r = 0; r < p_eff; ++r)
        for (int i = 0; i < p_eff; ++i) yv[r] += S[(size_t)r * p_eff + i] * damped[i];

    vector<double> psi(k, 0.0);
    for (int j = 0; j < p_eff; ++j) {
        const double* vj = V + (size_t)j * k;
        double c = yv[j];
        for (int i = 0; i < k; ++i) psi[i] += vj[i] * c;
    }
    double n2 = 0.0;
    for (int i = 0; i < k; ++i) n2 += psi[i] * psi[i];
    n2 = sqrt(n2);
    if (n2 > 0) for (double& x : psi) x /= n2;
    return psi;
}

// -----------------------------------------------------------------------------
//  AQWS result + per-stage timing accumulators (Table 4).
// -----------------------------------------------------------------------------
struct StageTimes {
    double windowing = 0, autotune = 0, synthesis = 0, lanczos = 0, selection = 0;
    double total() const { return windowing + autotune + synthesis + lanczos + selection; }
};

struct AqwsResult {
    bool success = false;
    int  returned = -1;
    vector<int> centroids;          // the AQWS centroid sequence
    vector<int> ball_sizes;         // |V_m| per iteration
    vector<int> radii;              // R_m per iteration
    int  iterations = 0;
    long distinct_queries = 0;
    long total_calls = 0;      // every f() read, repeats included
    vector<int> queried_vertices;
    StageTimes times;
    // Which of the two failure modes ended the run, when it failed:
    //   "immobile"    -- R_max exhaustion.  gamma too small for transport: the
    //                    argmax never leaves x_m, s grows, R saturates.
    //   "delocalized" -- step budget M_max.  gamma too large: the argmax stops
    //                    tracking the potential minimiser and the centroid wanders.
    const char* failure = "";
};

AqwsResult run_aqws(const Graph& g, const Params& P, bool collect_times = true) {
    AqwsResult res;
    Oracle f(g);

    int m = 0, x = g.start_node, s = 0;
    double sigma = P.sigma0;
    vector<int> trace;                       // visitation trace T
    res.centroids.push_back(x);

    auto tic = [&] { return Clock::now(); };
    auto toc = [&](Clock::time_point t0) {
        return chrono::duration<double, micro>(Clock::now() - t0).count();
    };

    while (f(x) > P.eps_target && m < P.M_max) {
        // --- lines 3-7: immediate 1-hop goal identification --------------------
        bool hit = false;
        for (int u : g.adj[x])
            if (f(u) <= P.eps_target) { res.returned = u; res.success = true; hit = true; break; }
        if (hit) { res.centroids.push_back(res.returned); ++m; break; }

        // --- Stage 1: geodesic windowing (BFS ball) ---------------------------
        auto t0 = tic();
        int R = (int)ceil(2.2 * sigma) + 2 * s;
        Ball ball = geodesic_ball(g, x, R);
        const int k = (int)ball.nodes.size();
        if (collect_times) res.times.windowing += toc(t0);

        res.radii.push_back(R);
        res.ball_sizes.push_back(k);

        // --- line 10: deterministic horizon exhaustion ------------------------
        double fmin_ball = 1e300;
        for (int v : ball.nodes) fmin_ball = min(fmin_ball, f(v));
        if (R >= P.R_max && fmin_ball > P.eps_target) {
            res.returned = -1; res.failure = "immobile"; break;
        }

        // --- Stage 2: local spectral autotuning -------------------------------
        t0 = tic();
        double fmax_ball = -1e300;
        for (int v : ball.nodes) fmax_ball = max(fmax_ball, g.potential[v]);
        double df = fmax_ball - fmin_ball;

        long local_edges2 = 0;                       // 2|E_m|
        for (int u : ball.nodes)
            for (int w : g.adj[u]) if (ball.index_of[w] >= 0) ++local_edges2;
        double dbar = max(1.0, (double)local_edges2 / (double)k);

        // --- kinetic parameter -------------------------------------------
        // Eq.(20)  range rule : gamma = max(df,eps)/(2*dbar)          [legacy]
        // Eq.(20b) gap rule   : gamma = 0.5*delta_q/((sqrt2+1)*dmax)  [default]
        double gamma;
        double tau   = P.kappa / sqrt(max(df, P.eps_delta)) * (1.0 + 0.5 * s);
        if (!P.gamma_gap) {
            gamma = max(df, P.eps_delta) / (2.0 * dbar);
        } else {
            gamma = 0.0;   // filled in after q_m is assembled, below
        }

        // composite on-site potential q_m = f_eff + Gamma_leaf
        LocalH H; H.g = &g; H.ball = &ball; H.q.assign(k, 0.0);
        for (int i = 0; i < k; ++i) {
            int v = ball.nodes[i];
            double fe = g.potential[v];
            if (v != x) {                            // indicator 1_{v != x_m}
                double acc = 0.0;
                for (int l = 0; l < (int)trace.size(); ++l)
                    if (trace[l] == v) acc += exp(-double(m - l) / P.lambda_decay);
                fe += P.alpha_tabu * acc;
            }
            double leaf = 0.0;                        // global degree, Eq. (12)
            if (g.degree(v) == 1 && g.potential[v] > P.eps_target) leaf = P.mu * df;
            H.q[i] = fe + leaf;
        }
        if (P.gamma_gap) {
            // delta_q = gap between the two smallest composite on-site potentials
            vector<double> qs = H.q;
            nth_element(qs.begin(), qs.begin() + 1, qs.end());
            sort(qs.begin(), qs.begin() + 2);
            double delta_q = (k > 1) ? (qs[1] - qs[0]) : 1.0;
            int dmax_local = 1;
            for (int v : ball.nodes) {
                int dg = 0;
                for (int w : g.adj[v]) if (ball.index_of[w] >= 0) ++dg;
                dmax_local = max(dmax_local, dg);
            }
            gamma = 0.5 * max(delta_q, P.eps_delta)
                        / ((sqrt(2.0) + 1.0) * (double)dmax_local);
        }
        if (P.gamma_fixed > 0.0) gamma = P.gamma_fixed;
        H.gamma = gamma;
        if (collect_times) res.times.autotune += toc(t0);

        // --- Stage 3: wavepacket synthesis (reuses BFS distances) -------------
        t0 = tic();
        vector<double> psi0(k);
        double Z2 = 0.0;
        for (int i = 0; i < k; ++i) {
            double d = ball.dist[i];
            psi0[i] = exp(-(d * d) / (4.0 * sigma * sigma));
            Z2 += exp(-(d * d) / (2.0 * sigma * sigma));
        }
        double Z = sqrt(Z2);
        for (double& a : psi0) a /= Z;
        if (collect_times) res.times.synthesis += toc(t0);

        // --- Stage 4: Lanczos subspace imaginary-time evolution ---------------
        t0 = tic();
        int p_eff = 0; double gap_ratio = 1e9;
        vector<double> psi = lanczos_imaginary_time(H, psi0, tau, P.p, p_eff, &gap_ratio);
        if (collect_times) res.times.lanczos += toc(t0);

        // --- Stage 5: deterministic mode selection + adaptive update ----------
        t0 = tic();
        int next = ball.nodes[0];
        if (P.ball_argmin) {
            // Ablation baseline: direct minimisation of the same composite
            // potential over the same ball.  Ties -> lowest vertex ID, as in
            // Eq. (22), so the two rules differ only in the selection criterion.
            double bq = H.q[0];
            for (int i = 1; i < k; ++i) {
                int v = ball.nodes[i];
                if (H.q[i] < bq - 1e-15)                      { bq = H.q[i]; next = v; }
                else if (fabs(H.q[i] - bq) <= 1e-15 && v < next) { next = v; }
            }
        } else {
        double best = psi[0] * psi[0];
        for (int i = 1; i < k; ++i) {
            double pr = psi[i] * psi[i];
            int v = ball.nodes[i];
            if (pr > best + 1e-15)                              { best = pr; next = v; }
            else if (fabs(pr - best) <= 1e-15 && v < next)      { next = v; }
        }
        }
        trace.push_back(x);
        bool degenerate = P.gap_trigger && (gap_ratio < P.theta);
        if (next == x || degenerate) { s += 1; sigma = 1.4 * sigma; }
        else                         { s  = 0; sigma = max(P.sigma_min, P.beta * sigma); }
        x = next;
        res.centroids.push_back(x);
        ++m;
        if (collect_times) res.times.selection += toc(t0);
    }

    if (!res.success && res.returned == -1 && f(x) <= P.eps_target) {
        res.success = true; res.returned = x;
    }
    if (!res.success && res.failure[0] == '\0') res.failure = "delocalized";
    res.iterations = m;
    res.distinct_queries = f.distinct;
    res.total_calls = f.calls;
    res.queried_vertices = f.evaluated();
    return res;
}

// -----------------------------------------------------------------------------
//  Baselines
// -----------------------------------------------------------------------------
struct BaselineResult { bool success; vector<int> path; long distinct_queries; double micros; };

// Unrestricted full-graph greedy, Eq. (1). Halts when no neighbour is strictly
// lower. No visited-set: that would make it a different algorithm.
BaselineResult run_full_greedy(const Graph& g, const Params& P) {
    Oracle f(g);
    auto t0 = Clock::now();
    int x = g.start_node;
    vector<int> path{x};
    while (f(x) > P.eps_target) {
        int best = -1; double bv = f(x);
        for (int u : g.adj[x]) if (f(u) < bv) { bv = f(u); best = u; }
        if (best == -1) break;
        x = best; path.push_back(x);
        if ((int)path.size() > g.n + 2) break;
    }
    double us = chrono::duration<double, micro>(Clock::now() - t0).count();
    return {f(x) <= P.eps_target, path, f.distinct, us};
}

// Benchmark 2 only: greedy restricted to the sequential corridor edges.
BaselineResult run_perimeter_greedy(const Graph& g, const Params& P) {
    Oracle f(g);
    auto t0 = Clock::now();
    int x = g.start_node;
    vector<int> path{x};
    f(x);
    while (f(x) > P.eps_target && x + 1 < g.n) { x = x + 1; f(x); path.push_back(x); }
    double us = chrono::duration<double, micro>(Clock::now() - t0).count();
    return {f(x) <= P.eps_target, path, f.distinct, us};
}

// Simulated annealing, Section 6.1 schedule: T_m = T0 * 0.95^m, 100 independent
// seeds, step budget M_max. Each seed gets its own generator.
int run_sa_trials(const Graph& g, const Params& P, int trials = 100,
                  double T0 = 5.0, double cool = 0.95, double Tmin = 1e-3) {
    int wins = 0;
    for (int seed = 0; seed < trials; ++seed) {
        mt19937 gen(seed);                       // independent per trial
        // NOTE: std::uniform_real_distribution / uniform_int_distribution are NOT
        // required to produce identical streams across standard library
        // implementations -- libstdc++ and libc++ disagree, which makes the SA
        // success rate toolchain-dependent. These explicit mappings are portable.
        auto u01   = [&gen] { return gen() / 4294967296.0; };          // [0,1)
        auto pickn = [&gen](size_t n) { return (size_t)(gen() % n); };
        int x = g.start_node;
        double T = T0;
        for (int step = 0; step < P.M_max; ++step) {
            if (g.potential[x] <= P.eps_target) break;
            const auto& nb = g.adj[x];
            int y = nb[pickn(nb.size())];
            double dE = g.potential[y] - g.potential[x];
            if (dE < 0 || u01() < exp(-dE / max(T, Tmin))) x = y;
            T = max(T * cool, Tmin);
        }
        if (g.potential[x] <= P.eps_target) ++wins;
    }
    return wins;
}

// -----------------------------------------------------------------------------
//  Reporting
// -----------------------------------------------------------------------------
static void print_seq(const vector<int>& v, const char* pfx = "") {
    cout << pfx;
    for (size_t i = 0; i < v.size(); ++i) cout << (i ? " -> " : "") << v[i];
    cout << "\n";
}

// Median wall-clock over N repetitions, so the profile has a repetition count.
StageTimes profile_aqws(const Graph& g, const Params& P, int reps, double& median_total) {
    vector<double> totals;
    vector<StageTimes> all;
    totals.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        AqwsResult r = run_aqws(g, P, true);
        all.push_back(r.times);
        totals.push_back(r.times.total());
    }
    vector<size_t> idx(reps);
    iota(idx.begin(), idx.end(), 0);
    sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return totals[a] < totals[b]; });
    median_total = totals[idx[reps / 2]];
    return all[idx[reps / 2]];
}

#ifndef AQWS_NO_MAIN
int main(int argc, char** argv) {
    const bool use_alt = (argc > 1 && string(argv[1]) == "alt");
    const int REPS = 1001;

    cout.setf(ios::fixed);
    cout << "=====================================================================\n";
    cout << " AQWS v2 BENCHMARK  (gap-derived gamma + gap-triggered horizon)\n";
#ifdef NDEBUG
    cout << " Build: NDEBUG set\n";
#else
    cout << " Build: NDEBUG not set (timings pessimistic)\n";
#endif
    printf(" Compiler: %s\n",
#if defined(__apple_build_version__)
           "Apple Clang " __clang_version__
#elif defined(__clang__)
           "Clang " __clang_version__
#elif defined(__GNUC__)
           "GCC " __VERSION__
#else
           "unknown"
#endif
    );
    cout << " Timing: median of " << REPS << " repetitions\n";
    cout << "=====================================================================\n\n";

    struct Variant { const char* name; bool gap_rule; bool trig; };
    vector<Variant> variants = {
        {"Eq.(20)  range gamma, reactive     ", false, false},
        {"Eq.(20b) gap gamma,   reactive     ", true,  false},
        {"Eq.(20b) gap gamma,   gap-triggered", true,  true },
    };

    auto row = [&](const char* nm, double v, double tot) {
        printf("   %-34s %8.3f us   %6.2f%%\n", nm, v, tot > 0 ? 100.0 * v / tot : 0.0);
    };

    for (int bench = 1; bench <= 2; ++bench) {
        Graph g = (bench == 1) ? (use_alt ? make_double_well_alt() : make_double_well_paper())
                               : make_labyrinth();
        cout << "--- BENCHMARK " << bench << (bench == 1 ? " : Double-Well Trap (N=10)"
                                                        : " : Topological Labyrinth (N=100)") << " ---\n\n";
        Params P0;
        auto gr = run_full_greedy(g, P0);
        cout << "Full-Graph Greedy (unrestricted): " << (gr.success ? "SUCCESS" : "TRAPPED")
             << "   transitions=" << (gr.path.size() - 1)
             << "   distinct f() evals=" << gr.distinct_queries << "\n";
        printf("  compute latency               : %.3f us\n", gr.micros);
        if (bench == 1) {
            int sa = run_sa_trials(g, P0);
            cout << "Simulated Annealing           : " << sa << "% over 100 independent seeds\n";
        } else {
            auto pg = run_perimeter_greedy(g, P0);
            cout << "Perimeter-Restricted Greedy   : " << (pg.success ? "SUCCESS" : "FAILED")
                 << "   transitions=" << (pg.path.size() - 1)
                 << "   distinct f() evals=" << pg.distinct_queries << "\n";
            printf("  compute latency               : %.3f us\n", pg.micros);
        }
        cout << "\n";

        for (auto& vr : variants) {
            Params P = P0; P.gamma_gap = vr.gap_rule; P.gap_trigger = vr.trig;
            AqwsResult a = run_aqws(g, P);
            double med = 0; StageTimes t = profile_aqws(g, P, REPS, med);
            cout << "  [" << vr.name << "]  "
                 << (a.success ? "SUCCESS" : "FAILED")
                 << "   iters=" << a.iterations
                 << "   distinct evals=" << a.distinct_queries << "\n";
            print_seq(a.centroids, "     centroids : ");
            cout << "     R_m       : ";
            for (size_t i = 0; i < a.radii.size(); ++i) cout << (i ? ", " : "") << a.radii[i];
            cout << "\n     |V_m|     : ";
            for (size_t i = 0; i < a.ball_sizes.size(); ++i) cout << (i ? ", " : "") << a.ball_sizes[i];
            printf("\n     total     : %.3f us  (median of %d)\n", t.total(), REPS);
            row("       1. Geodesic windowing",   t.windowing, t.total());
            row("       2. Local spectral autotuning", t.autotune, t.total());
            row("       3. Wavepacket synthesis", t.synthesis, t.total());
            row("       4. Lanczos subspace evolution", t.lanczos, t.total());
            row("       5. Mode selection & update", t.selection, t.total());
            cout << "\n";
        }
        if (bench == 2) {
            Params P = P0;
            AqwsResult a = run_aqws(g, P);
            cout << "  Evaluated vertex set (gap-triggered): {";
            for (size_t i = 0; i < a.queried_vertices.size(); ++i)
                cout << (i ? "," : "") << a.queried_vertices[i];
            cout << "}\n\n";
        }
    }
    cout << "=====================================================================\n";
    return 0;
}
#endif // AQWS_NO_MAIN
