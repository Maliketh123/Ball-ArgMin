// Noisy-objective harness, part 2: the four factorial cells plus the four
// baselines of the "methods under the noisy evaluator" table.
//
// Specifications taken from the manuscript: Eq. (5) evaluator, Eq. (6) running
// mean, Eq. (1) potential, Eq. (2) horizon rule, Algorithm 1, and the
// implementations appendix (textbook shell VND; Tabu with frequency memory,
// omega=1; racing descent with c=1, maxpull=6, l=8; confidence ranking with
// n0=2, z=1.64, kappa=3, l=8).
//
// Build: c++ -O3 -std=c++20 -o noise2 noise2.cpp

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <queue>
#include <random>
#include <vector>
#include <cstdlib>

static const double EPS = 1e-3;
static const double ALPHA = 1.0, LAMBDA = 2.0, MU = 2.0, THETA = 0.5;
static const int    JMAX = 7, WMIN = 1, WMAX = 32;
static const double SIGMA0 = 2.0, SIGMAMIN = 0.8, BETA = 0.85, GROWTH = 1.4, COEF = 2.2;
static const long   BUDGET = 20000;
static const double INF = std::numeric_limits<double>::infinity();

struct Graph {
    int n = 0; std::vector<std::vector<int>> adj; std::vector<double> f;
    int start = 0, target = 0;
};

static Graph trap_chain(int k, double h = 25.0) {
    Graph g; g.n = 5 * k + 1; g.adj.assign(g.n, {}); g.f.assign(g.n, 0.0);
    auto link = [&](int a, int b) { g.adj[a].push_back(b); g.adj[b].push_back(a); };
    for (int i = 0; i < k; ++i) {
        int E = 5*i, P1 = 5*i+1, P2 = 5*i+2, P3 = 5*i+3, G = 5*i+4;
        link(E,P1); link(P1,P2); link(P2,P3); link(P3,P1); link(E,G);
        link(G, (i == k-1) ? 5*k : 5*(i+1));
        double fe = 4.0*(k-i) + 3.0;
        g.f[E]=fe; g.f[P1]=fe-1; g.f[P2]=fe-2; g.f[P3]=fe-3; g.f[G]=fe+h;
    }
    g.f[5*k] = 0.0; g.start = 0; g.target = 5*k;
    for (auto& a : g.adj) std::sort(a.begin(), a.end());
    return g;
}

static void bfs_depth(const Graph& g, int x, int w, std::vector<int>& dist) {
    dist.assign(g.n, -1); std::queue<int> q; q.push(x); dist[x] = 0;
    while (!q.empty()) { int v = q.front(); q.pop(); if (dist[v] == w) continue;
        for (int u : g.adj[v]) if (dist[u] < 0) { dist[u] = dist[v]+1; q.push(u); } }
}

struct Oracle {
    const Graph& g; double eta; std::mt19937_64& rng;
    std::normal_distribution<double> nd{0.0, 1.0};
    std::vector<double> sum, sq; std::vector<long> cnt; long calls = 0;
    Oracle(const Graph& gg, double e, std::mt19937_64& r)
        : g(gg), eta(e), rng(r), sum(gg.n,0.0), sq(gg.n,0.0), cnt(gg.n,0) {}
    double read(int v) { double y = g.f[v] + (eta>0 ? eta*nd(rng) : 0.0);
        sum[v]+=y; sq[v]+=y*y; cnt[v]+=1; ++calls; return sum[v]/cnt[v]; }
    double mean(int v) const { return cnt[v] ? sum[v]/cnt[v] : g.f[v]; }
    long   n(int v) const { return cnt[v]; }
    double sd(int v) const { if (cnt[v] < 2) return eta > 0 ? eta : 1e-9;
        double m = sum[v]/cnt[v], var = sq[v]/cnt[v] - m*m;
        return var > 0 ? std::sqrt(var*cnt[v]/(cnt[v]-1)) : 1e-9; }
};

struct Outcome { bool success; long calls; };
enum Geometry { BALL, SHELL };
enum Schedule { SINT, SCONT };

// --------------------------------------------------- the four factorial cells
static Outcome run_cell(const Graph& g, Geometry geom, Schedule sched,
                        double eta, uint64_t seed,
                        double sigma0 = SIGMA0, double theta = THETA, double coef = COEF) {
    std::mt19937_64 rng(seed); Oracle o(g, eta, rng);
    int x = g.start; double sigma = sigma0; int w = WMIN, t = 0;
    std::vector<int> trail, dist;
    for (int m = 0; ; ++m) {
        if (o.calls > BUDGET) return {false, o.calls};
        if (o.read(x) <= EPS) return {x == g.target, o.calls};
        for (int u : g.adj[x]) { if (o.calls > BUDGET) return {false, o.calls};
            if (o.read(u) <= EPS) return {u == g.target, o.calls}; }
        int wm = (sched == SCONT) ? (int)std::ceil(coef*sigma) + 2*t : w;
        int wt = std::min(wm, WMAX);
        bfs_depth(g, x, wt, dist);
        std::vector<int> V;
        for (int v = 0; v < g.n; ++v) { if (dist[v] < 0) continue;
            if (geom == BALL) { if (dist[v] <= wt) V.push_back(v); }
            else { if (dist[v] == wt || v == x) V.push_back(v); } }
        for (int v : V) { if (o.calls > BUDGET) return {false, o.calls};
            o.read(v); }   // charged, but the stop test is the one-hop test above
        if (wt == WMAX) { double best = INF;
            for (int v : V) best = std::min(best, o.mean(v));
            if (best > EPS) return {false, o.calls}; }
        double lo = INF, hi = -INF;
        for (int v : V) { lo = std::min(lo, o.mean(v)); hi = std::max(hi, o.mean(v)); }
        double range = hi - lo;
        std::vector<double> q(V.size());
        for (size_t a = 0; a < V.size(); ++a) { int v = V[a]; double val = o.mean(v);
            if (v != x) { double rec = 0;
                for (size_t l = 0; l < trail.size(); ++l)
                    if (trail[l] == v) rec += std::exp(-(double)(m-(int)l)/LAMBDA);
                val += ALPHA*rec; }
            if ((int)g.adj[v].size() == 1 && o.mean(v) > EPS) val += MU*range;
            q[a] = val; }
        size_t bi = 0;
        for (size_t a = 1; a < V.size(); ++a)
            if (q[a] < q[bi] || (q[a] == q[bi] && V[a] < V[bi])) bi = a;
        int xp = V[bi];
        double rho = INF;
        if (V.size() >= 4) { std::vector<double> s = q; std::sort(s.begin(), s.end());
            int j = std::min((int)V.size()-1, JMAX); double den = s[j]-s[0];
            if (den > 0) rho = j*(s[1]-s[0])/den; }
        trail.push_back(x);
        if (xp == x || rho < theta) { ++t; if (sched == SCONT) sigma *= GROWTH; else ++w; }
        else { t = 0; if (sched == SCONT) sigma = std::max(SIGMAMIN, BETA*sigma); else w = WMIN; }
        x = xp;
    }
}

// ------------------------------------------------------- textbook shell VND
// N_w = S(x,w) without the current vertex; move to the best strictly improving
// vertex if one exists, else widen; reset to w_min on improvement; fail at cap.
static Outcome run_textbook(const Graph& g, double eta, uint64_t seed) {
    std::mt19937_64 rng(seed); Oracle o(g, eta, rng);
    int x = g.start, w = WMIN; std::vector<int> dist;
    if (o.read(x) <= EPS) return {x == g.target, o.calls};
    for (;;) {
        if (o.calls > BUDGET) return {false, o.calls};
        double fx = o.mean(x);
        bfs_depth(g, x, w, dist);
        std::vector<int> S;
        for (int v = 0; v < g.n; ++v) if (dist[v] == w) S.push_back(v);
        int best = -1; double bv = INF;
        for (int v : S) { if (o.calls > BUDGET) return {false, o.calls};
            double mv = o.read(v);
            if (mv <= EPS) return {v == g.target, o.calls};
            if (mv < bv) { bv = mv; best = v; } }
        if (best >= 0 && bv < fx) { x = best; w = WMIN; }
        else { if (w >= WMAX) return {false, o.calls}; ++w; }
    }
}

// shared local move for the tabu-style rules: best non-tabu neighbour by
// running mean, uphill if necessary, recency list of length L
static int tabu_move(const Graph& g, Oracle& o, int x, const std::deque<int>& tl) {
    int best = -1; double bv = INF;
    for (int u : g.adj[x]) {
        if (std::find(tl.begin(), tl.end(), u) != tl.end()) continue;
        double mv = o.mean(u);
        if (mv < bv) { bv = mv; best = u; }
    }
    if (best < 0) { for (int u : g.adj[x]) { double mv = o.mean(u);
        if (mv < bv) { bv = mv; best = u; } } }
    return best;
}

// --------------------------------------------- Tabu Search, frequency memory
static Outcome run_tabu(const Graph& g, double eta, uint64_t seed, int L = 8) {
    std::mt19937_64 rng(seed); Oracle o(g, eta, rng);
    int x = g.start; std::deque<int> tl; std::vector<long> freq(g.n, 0);
    // Lambda: objective range over the source's neighbourhood
    double lo = INF, hi = -INF;
    for (int u : g.adj[g.start]) { lo = std::min(lo, g.f[u]); hi = std::max(hi, g.f[u]); }
    double Lam = (hi > lo) ? hi - lo : 1.0;
    for (;;) {
        if (o.calls > BUDGET) return {false, o.calls};
        ++freq[x];
        int best = -1; double bv = INF;
        for (int u : g.adj[x]) {
            if (o.calls > BUDGET) return {false, o.calls};
            double mv = o.read(u);
            if (mv <= EPS) return {u == g.target, o.calls};   // aspiration
            if (std::find(tl.begin(), tl.end(), u) != tl.end()) continue;
            double sc = mv + 1.0 * (double)freq[u] * Lam;
            if (sc < bv) { bv = sc; best = u; }
        }
        if (best < 0) best = g.adj[x][0];
        tl.push_back(x); while ((int)tl.size() > L) tl.pop_front();
        x = best;
    }
}

// ------------------------------------------------------------ racing descent
static Outcome run_racing(const Graph& g, double eta, uint64_t seed,
                          double c = 1.0, int maxpull = 6, int L = 8) {
    std::mt19937_64 rng(seed); Oracle o(g, eta, rng);
    int x = g.start; std::deque<int> tl;
    for (;;) {
        if (o.calls > BUDGET) return {false, o.calls};
        std::vector<int> arms; arms.push_back(x);
        for (int u : g.adj[x]) arms.push_back(u);
        for (int a : arms) { if (o.calls > BUDGET) return {false, o.calls};
            if (o.read(a) <= EPS) return {a == g.target, o.calls}; }
        for (;;) {
            if (o.calls > BUDGET) return {false, o.calls};
            // two arms with the lowest lower confidence bounds
            int a1 = -1, a2 = -1; double l1 = INF, l2 = INF;
            for (int a : arms) { double lb = o.mean(a) - c*eta/std::sqrt((double)o.n(a));
                if (lb < l1) { l2 = l1; a2 = a1; l1 = lb; a1 = a; }
                else if (lb < l2) { l2 = lb; a2 = a; } }
            if (a2 < 0) break;
            double u1 = o.mean(a1) + c*eta/std::sqrt((double)o.n(a1));
            if (u1 < l2) break;
            int pick = (o.n(a1) <= o.n(a2)) ? a1 : a2;
            if (o.n(pick) >= maxpull) break;
            if (o.read(pick) <= EPS) return {pick == g.target, o.calls};
        }
        int nx = tabu_move(g, o, x, tl);
        if (nx < 0) return {false, o.calls};
        tl.push_back(x); while ((int)tl.size() > L) tl.pop_front();
        x = nx;
    }
}

// ------------------------------------------------- confidence-based ranking
static Outcome run_confrank(const Graph& g, double eta, uint64_t seed,
                            int n0 = 2, double z = 1.64, double kappa = 3.0, int L = 8) {
    std::mt19937_64 rng(seed); Oracle o(g, eta, rng);
    int x = g.start; std::deque<int> tl;
    for (;;) {
        if (o.calls > BUDGET) return {false, o.calls};
        std::vector<int> cand; cand.push_back(x);
        for (int u : g.adj[x]) cand.push_back(u);
        for (int a : cand) for (int r = 0; r < n0; ++r) {
            if (o.calls > BUDGET) return {false, o.calls};
            if (o.read(a) <= EPS) return {a == g.target, o.calls}; }
        for (;;) {
            if (o.calls > BUDGET) return {false, o.calls};
            // significant wins less losses
            std::vector<int> score(cand.size(), 0);
            for (size_t i = 0; i < cand.size(); ++i)
                for (size_t j = 0; j < cand.size(); ++j) {
                    if (i == j) continue;
                    int a = cand[i], b = cand[j];
                    double den = std::sqrt(o.sd(a)*o.sd(a)/o.n(a) + o.sd(b)*o.sd(b)/o.n(b));
                    if (den <= 0) continue;
                    if ((o.mean(b) - o.mean(a)) / den > z) { ++score[i]; --score[j]; }
                }
            int top = *std::max_element(score.begin(), score.end());
            std::vector<size_t> tied;
            for (size_t i = 0; i < cand.size(); ++i) if (score[i] == top) tied.push_back(i);
            if (tied.size() == 1) break;
            // least-read tied candidate under its own cap
            int pick = -1; long least = (long)1e18;
            for (size_t i : tied) { int a = cand[i];
                long cap = (long)std::ceil(kappa * o.sd(a) / (eta > 0 ? eta : 1.0));
                if (cap < n0) cap = n0;
                if (o.n(a) < cap && o.n(a) < least) { least = o.n(a); pick = a; } }
            if (pick < 0) break;
            if (o.read(pick) <= EPS) return {pick == g.target, o.calls};
        }
        int nx = tabu_move(g, o, x, tl);
        if (nx < 0) return {false, o.calls};
        tl.push_back(x); while ((int)tl.size() > L) tl.pop_front();
        x = nx;
    }
}

// ---------------------------------------------------------------------- main
struct Res { double rate, se, calls; };
template <class F> static Res sweep(F fn, int seeds) {
    int ok = 0; double tot = 0;
    for (int s = 0; s < seeds; ++s) { Outcome r = fn(0x9E3779B97F4A7C15ULL*(s+1));
        if (r.success) { ++ok; tot += r.calls; } }
    double p = (double)ok/seeds;
    return {100*p, 100*std::sqrt(p*(1-p)/seeds), ok ? tot/ok : 0.0};
}


static Graph spur_chain(int k, int L, double h = 25.0) {
    const int per = 1+1+L+2;
    Graph g; g.n = per*k+1; g.adj.assign(g.n,{}); g.f.assign(g.n,0.0);
    auto link=[&](int a,int b){ g.adj[a].push_back(b); g.adj[b].push_back(a); };
    auto B=[&](int i){return per*i;}; auto G=[&](int i){return per*i+1;};
    auto S=[&](int i,int j){return per*i+1+j;};
    auto P=[&](int i){return per*i+2+L;}; auto Q=[&](int i){return per*i+3+L;};
    const int tgt=per*k;
    for(int i=0;i<k;++i){
        link(B(i),G(i)); link(G(i),(i+1<k)?B(i+1):tgt); link(B(i),S(i,1));
        for(int j=1;j<L;++j) link(S(i,j),S(i,j+1));
        link(S(i,L),P(i)); link(S(i,L),Q(i)); link(P(i),Q(i));
        const double fb = 4.0*(k-i)+3.0;
        g.f[B(i)]=fb;
        for(int j=1;j<=L;++j) g.f[S(i,j)]=fb-0.4*j;
        g.f[P(i)]=fb-0.4*L-0.5; g.f[Q(i)]=fb-0.4*L-0.4; g.f[G(i)]=fb+h; }
    g.f[tgt]=0; g.start=B(0); g.target=tgt;
    for(auto&a:g.adj) std::sort(a.begin(),a.end());
    return g;
}

struct Cell { const char* name; Graph g; double eta; };

static void sweep_cell(const Cell& c) {
    const int SW = atoi(getenv("SW")?getenv("SW"):"150"), RE = 600;
    double thetas[4] = {0.0, 0.05, 0.2, 0.5};
    struct Pick { int w; double th; double rate; };
    Pick best[2] = {{0,0,-1},{0,0,-1}};
    for (int gm = 0; gm < 2; ++gm) {
        Geometry geom = gm ? SHELL : BALL;
        for (int w = 1; w <= 32; ++w) {
            double coef = w/2.0;
            for (double th : thetas) {
                int ok = 0;
                for (int s = 0; s < SW; ++s)
                    if (run_cell(c.g, geom, SCONT, c.eta, 500000+s, SIGMA0, th, coef).success) ++ok;
                double r = (double)ok/SW;
                if (r > best[gm].rate) best[gm] = {w, th, r}; } } }
    // re-measure on disjoint seeds
    double rate[2]; long long calls[2];
    for (int gm = 0; gm < 2; ++gm) {
        Geometry geom = gm ? SHELL : BALL;
        int ok=0; long long tot=0;
        for (int s = 0; s < RE; ++s) {
            Outcome r = run_cell(c.g, geom, SCONT, c.eta, 800000+s, SIGMA0, best[gm].th, best[gm].w/2.0);
            if (r.success) { ++ok; tot += r.calls; } }
        rate[gm]=100.0*ok/RE; calls[gm]= ok? tot/ok : 0; }
    // ball at published constants, same disjoint seeds
    int ok=0; long long tot=0;
    for (int s = 0; s < RE; ++s) {
        Outcome r = run_cell(c.g, BALL, SCONT, c.eta, 800000+s, SIGMA0, THETA, COEF);
        if (r.success) { ++ok; tot += r.calls; } }
    printf("%-22s %4.1f | %5.1f%% %6lld %3d th=%.2f | %5.1f%% %6lld %3d th=%.2f | %5.1f%% %6lld\n",
           c.name, c.eta, rate[0], calls[0], best[0].w, best[0].th,
           rate[1], calls[1], best[1].w, best[1].th, 100.0*ok/RE, ok? tot/ok : 0LL);
    fflush(stdout);
}


int main() {
    struct In { const char* name; Graph g; };
    std::vector<In> ins;
    ins.push_back({"Trap k=8",     trap_chain(8)});
    ins.push_back({"Trap k=32",    trap_chain(32)});
    ins.push_back({"Trap k=128",   trap_chain(128)});
    ins.push_back({"Spur k=32 L=2",spur_chain(32,2)});
    ins.push_back({"Spur k=32 L=4",spur_chain(32,4)});
    printf("2x2: GEOMETRY x HORIZON RULE under the noisy objective evaluator\n");
    printf("continuous schedule, published constants, 600 seeds per cell\n");
    printf("horizon off = theta 0 (the widen test never fires on the gap structure)\n\n");
    for (double eta : {0.5, 1.0}) {
        printf("eta = %.1f\n", eta);
        printf("%-16s %-18s %-18s %-18s %-18s\n","Instance",
               "ball, horizon","ball, no horizon","shell, horizon","shell, no horizon");
        for (auto& I : ins) {
            printf("%-16s", I.name);
            for (int gm = 0; gm < 2; ++gm)
              for (double th : {0.5, 0.0}) {
                Geometry geom = gm ? SHELL : BALL;
                int ok=0; long long tot=0;
                for (int s=0;s<600;++s) {
                    Outcome r = run_cell(I.g, geom, SCONT, eta, 220000+s, SIGMA0, th, COEF);
                    if (r.success) { ++ok; tot += r.calls; } }
                printf(" %5.1f%% %6lld   ", 100.0*ok/600, ok? tot/ok : 0LL); fflush(stdout); }
            printf("\n"); }
        printf("\n"); }
    return 0;
}
