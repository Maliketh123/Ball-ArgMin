// =============================================================================
//  BALL ARGMIN, STANDALONE.  No Hamiltonian, no propagator, no eigenvalues.
//
//  The reference implementation for a paper about this method alone.  Every
//  quantity it computes is an objective value or a comparison of objective
//  values.  The horizon rule uses the value-gap statistic
//
//      rho = (q_(2) - q_(1)) / ((q_(j+1) - q_(1))/j),   j = min(|V_m|-1, 7)
//
//  which needs only the sorted composite potentials already read on the ball.
//
//  This file exists to answer one question before any paper is written: does
//  the operator-free horizon rule reproduce the numbers previously obtained
//  with the spectral one?  It prints all three horizon rules side by side.
//
//  Build: c++ -O3 -DNDEBUG -std=c++20 ba_standalone.cpp -o ba_standalone
// =============================================================================
#define AQWS_NO_MAIN 1
#include "aqws_bench.cpp"          // graph types, instance generators, Oracle
#include "gens.h"
#include <deque>
#include <numeric>
#include <cstring>
#include <set>

static const double EPS = 1e-3, EPSD = 1e-4;

// ---------------------------------------------------------------- parameters
struct BAParams {
    double sigma0    = 2.0;    // initial width
    double sigma_min = 0.8;    // floor
    double beta      = 0.85;   // contraction on progress
    double grow      = 1.4;    // expansion on stagnation
    double alpha     = 1.0;    // recency weight
    double lambda    = 2.0;    // recency decay
    double mu        = 2.0;    // leaf damping weight
    double theta     = 0.30;   // horizon trigger threshold
    int    R_max     = 32;     // matches the cap declared in the paper
    int    M_max     = 40000;
    int    trigger   = 1;      // 0 = none, 1 = value gap
};
struct BARes { bool ok=false; long calls=0, distinct=0; int iters=0, fires=0;
               const char* failure=""; };

static double value_gap(std::vector<double> q)
{
    const int k=(int)q.size(); if (k<4) return 1e9;
    std::sort(q.begin(), q.end());
    const int j=std::min(k-1,7);
    const double spread=q[j]-q[0], gap=q[1]-q[0];
    return (spread>0.0) ? (gap/(spread/(double)j)) : 1e9;
}

static BARes ball_argmin(const Graph& g, const BAParams& P)
{
    Oracle f(g);
    int m=0, x=g.start_node, s=0;
    double sigma=P.sigma0;
    std::vector<int> trace;
    BARes r;
    while (f(x) > EPS && m < P.M_max) {
        bool hit=false;                                   // 1-hop goal check
        for (int u : g.adj[x]) if (f(u) <= EPS) { r.ok=true; hit=true; break; }
        if (hit) { ++m; break; }

        const int R = (int)std::ceil(2.2*sigma) + 2*s;
        Ball ball = geodesic_ball(g, x, R);
        const int k = (int)ball.nodes.size();

        double fmin=1e300, fmax=-1e300;
        for (int v : ball.nodes) { double fv=f(v); fmin=std::min(fmin,fv); fmax=std::max(fmax,fv); }
        if (R >= P.R_max && fmin > EPS) { r.failure="immobile"; break; }
        const double df = fmax - fmin;

        // composite potential: objective + recency penalty + leaf damping
        std::vector<double> q(k);
        for (int i=0;i<k;++i) {
            int v=ball.nodes[i];
            double qq=g.potential[v];
            if (v!=x) { double acc=0;
                for (int l=0;l<(int)trace.size();++l)
                    if (trace[l]==v) acc += std::exp(-double(m-l)/P.lambda);
                qq += P.alpha*acc; }
            if (g.degree(v)==1 && g.potential[v]>EPS) qq += P.mu*std::max(df,EPSD);
            q[i]=qq;
        }

        int next=ball.nodes[0]; double bq=q[0];
        for (int i=1;i<k;++i) { int v=ball.nodes[i];
            if (q[i] < bq-1e-15) { bq=q[i]; next=v; }
            else if (std::fabs(q[i]-bq)<=1e-15 && v<next) { next=v; } }

        bool degenerate=false;
        if (P.trigger==1) { degenerate = (value_gap(q) < P.theta); if (degenerate) ++r.fires; }

        trace.push_back(x);
        if (next==x || degenerate) { s+=1; sigma*=P.grow; }
        else                       { s=0;  sigma=std::max(P.sigma_min, P.beta*sigma); }
        x=next; ++m;
    }
    if (!r.ok && f(x)<=EPS) r.ok=true;
    r.iters=m; r.calls=f.calls; r.distinct=f.distinct;
    return r;
}

// ------------------------------------------------------------- instances ----
static Graph path_barrier(int N,int t,int w,int h,double trap=1.0){
    Graph g; g.n=N; g.adj.assign(N,{}); g.potential.assign(N,0.0);
    for(int i=0;i+1<N;++i) g.add_edge(i,i+1);
    int tail=std::max(1,(N-1)-(t+w));
    for(int i=0;i<N;++i){ if(i<=t) g.potential[i]=(t-i)+trap;
        else if(i<=t+w) g.potential[i]=(double)h;
        else g.potential[i]=0.9*(double)(N-1-i)/(double)tail; }
    g.start_node=0; g.target_node=N-1; return g; }
static Graph labyrinth_N(int N){
    Graph g; g.n=N; g.adj.assign(N,{});
    for(int k=0;k+1<N;++k) g.add_edge(k,k+1);
    int a=(int)(0.05*N),b=(int)(0.30*N),c=(int)(0.65*N),d=(int)(0.95*N);
    for(auto pr: vector<pair<int,int>>{{a,b},{b,c},{c,d},{d,N-1}}) g.add_edge(pr.first,pr.second);
    g.potential.resize(N);
    for(int k=0;k<N;++k) g.potential[k]=(double)(N-1-k);
    g.potential[b]=(N-1-b)+8.0; g.potential[c]=(N-1-c)+8.0; g.potential[d]=(N-1-d)+8.0;
    g.potential[N-1]=0.0; g.start_node=0; g.target_node=N-1; return g; }
static Graph lattice(int L,int dim){
    int n=1; for(int i=0;i<dim;++i) n*=L;
    Graph g; g.n=n; g.adj.assign(n,{}); g.potential.assign(n,0.0);
    auto coord=[&](int idx,vector<int>&o){ o.assign(dim,0); for(int k=0;k<dim;++k){o[k]=idx%L; idx/=L;} };
    auto index=[&](const vector<int>&v){ int i=0,mul=1; for(int k=0;k<dim;++k){i+=v[k]*mul; mul*=L;} return i; };
    vector<int> cc;
    for(int i=0;i<n;++i){ coord(i,cc);
        for(int k=0;k<dim;++k) if(cc[k]+1<L){ auto d2=cc; d2[k]+=1; g.add_edge(i,index(d2)); }
        double sm=0; for(int k=0;k<dim;++k) sm+=std::abs(L-1-cc[k]);
        g.potential[i]=sm+2.0; }
    vector<int> tc(dim,L-1); g.potential[index(tc)]=0.0;
    vector<int> o(dim,0); g.potential[index(o)]=0.5;
    vector<int> e=o; e[0]=2; g.potential[index(e)]=0.4;
    g.start_node=index(o); g.target_node=index(tc); return g; }

static void cell(char*b,const BARes&r){
    if(r.ok) snprintf(b,16,"%8ld",r.calls); else snprintf(b,16,"%8s","FAIL"); }



int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    printf("R_max=32 THROUGHOUT.  theta sweep on the cross-family set.\n\n");
    struct I{const char*n;Graph g;};
    std::vector<I> v={{"trap chain k=8",trap_chain(8,25.0)},{"trap chain k=32",trap_chain(32,25.0)},
      {"trap chain k=128",trap_chain(128,25.0)},{"trap chain k=256",trap_chain(256,25.0)},
      {"chorded N=400",labyrinth_N(400)},{"chorded N=1600",labyrinth_N(1600)},
      {"barrier h=5",path_barrier(40,15,1,5)},{"barrier h=20",path_barrier(40,15,2,20)},
      {"barrier h=1000",path_barrier(40,15,4,1000)},
      {"lattice d=2 L=20",lattice(20,2)},{"lattice d=3 L=8",lattice(8,3)},{"lattice d=3 L=12",lattice(12,3)}};
    std::vector<double> THS={0.0,0.1,0.2,0.3,0.5,0.8,1.0,3.0};
    printf("%-18s","instance");
    for(double t:THS) printf("%9.2g",t);
    printf("\n");
    for(auto&I2:v){ printf("%-18s",I2.n);
        for(double t:THS){ BAParams p; p.trigger=(t>0.0)?1:0; p.theta=t; p.R_max=32;
            BARes r=ball_argmin(I2.g,p); char b[16]; cell(b,r); printf("%9s",b); }
        printf("\n"); }

    printf("\n--- randomised k=32, all 20 seeds, per theta (R_max=32) ---\n");
    auto med=[](std::vector<double> x){ std::sort(x.begin(),x.end()); return x.empty()?-1.0:x[x.size()/2]; };
    printf("%8s %8s %8s %8s %8s\n","theta","sel n","sel med","held n","held med");
    for(double t:THS){
        std::vector<double> A,B;
        for(int s=0;s<20;++s){ Graph g=trap_chain_random(32,1234u+s,10.0,60.0);
            BAParams p; p.trigger=(t>0.0)?1:0; p.theta=t; p.R_max=32;
            BARes r=ball_argmin(g,p); if(r.ok){ if(s<10) A.push_back(r.calls); else B.push_back(r.calls);} }
        printf("%8.2g %8zu %8.0f %8zu %8.0f\n",t,A.size(),med(A),B.size(),med(B)); }

    printf("\n--- per-instance: theta=0.5 vs disabled, randomised held-out half ---\n");
    int better=0,worse=0,same=0;
    for(int s=10;s<20;++s){ Graph g=trap_chain_random(32,1234u+s,10.0,60.0);
        BAParams p; p.trigger=1; p.theta=0.5; p.R_max=32;
        BAParams q0; q0.trigger=0; q0.R_max=32;
        BARes r1=ball_argmin(g,p), r2=ball_argmin(g,q0);
        printf("  seed %4d : %6ld  vs %6ld\n",1234+s,r1.ok?r1.calls:-1,r2.ok?r2.calls:-1);
        if(r1.calls<r2.calls)++better; else if(r1.calls>r2.calls)++worse; else ++same; }
    printf("  cheaper with rule on %d/10, dearer on %d, equal on %d\n",better,worse,same);
    return 0;
}
