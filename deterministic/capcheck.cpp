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
static int CAPMODE = 0;  // 0 = as published, 1 = strict refuse, 2 = clamp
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
struct BARes { bool ok=false; long calls=0, distinct=0; int iters=0, fires=0; int maxR=0;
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



// ============================================================================
//  THE MATCHED 2x2.  Four rules, identical in everything but the two factors:
//
//                    | integer index          | continuous radius
//      --------------+------------------------+-------------------------
//      ball B(x,R)   | reset to 1, +1          | ceil(2.2 sigma) + 2s
//      shell S(x,R)  | reset to 1, +1          | ceil(2.2 sigma) + 2s
//
//  All four minimise the SAME composite potential q of Eq. (1), run the SAME
//  horizon rule at the SAME theta, cap at the SAME width, read through the SAME
//  counting oracle, and break ties the same way.  The only differences are the
//  two factors.  (The shell VND of Table 1 is a different, textbook rule: it
//  minimises f, accepts only strict improvement, and has no horizon rule.  It
//  stays where it is; this table is the factorial design.)
// ============================================================================
enum Geom { BALL=0, SHELL=1 };
enum Param{ INT=0, CONT=1 };

static Ball geodesic_shell(const Graph& g,int x,int R){
    Ball out; std::vector<int> d(g.n,-1); std::deque<int> Q; d[x]=0; Q.push_back(x);
    while(!Q.empty()){ int u=Q.front(); Q.pop_front();
        if(d[u]==R){ out.nodes.push_back(u); continue; }
        for(int w:g.adj[u]) if(d[w]<0){ d[w]=d[u]+1; Q.push_back(w); } }
    return out; }

static BARes rule2x2(const Graph& g,const BAParams& P,Geom G,Param M)
{
    Oracle f(g);
    int m=0, x=g.start_node, s=0, Rint=1;
    double sigma=P.sigma0;
    std::vector<int> trace;
    BARes r;
    while (f(x) > EPS && m < P.M_max) {
        bool hit=false;
        for (int u : g.adj[x]) if (f(u) <= EPS) { r.ok=true; hit=true; break; }
        if (hit) { ++m; break; }

        int R = (M==CONT) ? (int)std::ceil(2.2*sigma)+2*s : Rint;
        if (CAPMODE==2 && R > P.R_max) R = P.R_max;                 // clamp to cap
        if (CAPMODE==1 && R > P.R_max) { r.failure="overcap"; break; } // refuse to evaluate
        if (R > r.maxR) r.maxR = R;
        Ball nb = (G==BALL) ? geodesic_ball(g,x,R) : geodesic_shell(g,x,R);
        std::vector<int> V = nb.nodes;
        // The ball contains its centre; the shell does not.  Both rules must see
        // the incumbent to know whether the neighbourhood improves on it, so the
        // shell reads it explicitly.  That one read is the only accounting
        // difference between the two geometries and it is charged, not waived.
        if (G==SHELL) V.push_back(x);
        if ((int)V.size()<=1 && G==SHELL) {     // shell ran off the graph
            if (R >= P.R_max) { r.failure="immobile"; break; }
            ++s; if(M==CONT) sigma*=P.grow; else ++Rint; ++m; continue; }
        const int k=(int)V.size();

        double fmin=1e300,fmax=-1e300;
        for (int v:V){ double fv=f(v); fmin=std::min(fmin,fv); fmax=std::max(fmax,fv); }
        if (R >= P.R_max && fmin > EPS) { r.failure="immobile"; break; }
        const double df=fmax-fmin;

        auto pot=[&](int v){                    // Eq. (1), identical for all four
            double qq=g.potential[v];
            if(v!=x){ double acc=0;
                for(int l=0;l<(int)trace.size();++l)
                    if(trace[l]==v) acc += std::exp(-double(m-l)/P.lambda);
                qq += P.alpha*acc; }
            if(g.degree(v)==1 && g.potential[v]>EPS) qq += P.mu*std::max(df,EPSD);
            return qq; };

        std::vector<double> q(k);
        for(int i2=0;i2<k;++i2) q[i2]=pot(V[i2]);

        int next=V[0]; double bq=q[0];
        for(int i2=1;i2<k;++i2){ int v=V[i2];
            if(q[i2] < bq-1e-15){ bq=q[i2]; next=v; }
            else if(std::fabs(q[i2]-bq)<=1e-15 && v<next){ next=v; } }

        bool degenerate=false;
        if(P.trigger==1){ degenerate=(value_gap(q) < P.theta); if(degenerate)++r.fires; }

        trace.push_back(x);
        if(next==x || degenerate){ ++s; if(M==CONT) sigma*=P.grow; else ++Rint; }
        else { s=0; if(M==CONT) sigma=std::max(P.sigma_min,P.beta*sigma); else Rint=1; }
        x=next; ++m;
    }
    if(!r.ok && f(x)<=EPS) r.ok=true;
    r.iters=m; r.calls=f.calls; r.distinct=f.distinct;
    return r;
}

static void cell2(char*b,const BARes&r){
    if(r.ok) snprintf(b,16,"%8ld",r.calls); else snprintf(b,16,"%8s","FAIL"); }


int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    BAParams P; P.trigger=1; P.theta=0.5; P.R_max=32;
    struct I{const char*n;Graph g;};
    std::vector<I> v={{"trap chain k=8",trap_chain(8,25.0)},{"trap chain k=32",trap_chain(32,25.0)},
      {"trap chain k=128",trap_chain(128,25.0)},{"trap chain k=256",trap_chain(256,25.0)},
      {"chorded N=400",labyrinth_N(400)},{"chorded N=1600",labyrinth_N(1600)},
      {"barrier h=5 w=1",path_barrier(40,15,1,5)},{"barrier h=20 w=2",path_barrier(40,15,2,20)},
      {"barrier h=1000 w=4",path_barrier(40,15,4,1000)},
      {"lattice d=2 L=20",lattice(20,2)},{"lattice d=3 L=8",lattice(8,3)},{"lattice d=3 L=12",lattice(12,3)}};
    const char* gn[2]={"ball ","shell"}; const char* sn[2]={"cont","int "};
    printf("MAXIMUM WIDTH ACTUALLY EVALUATED, and the effect of enforcing the cap.\n");
    printf("w_max = 32 as declared.  mode 0 = as published (cap tested AFTER the\n");
    printf("neighbourhood is evaluated); mode 1 = refuse to evaluate above the cap;\n");
    printf("mode 2 = clamp the width to the cap and evaluate there.\n\n");
    printf("%-20s %-6s %-5s %7s %7s | %8s %8s %8s\n","instance","geom","sched",
           "maxR_0","over?","calls_0","calls_1","calls_2");
    int nover=0, ndiff=0;
    for(auto&I2:v) for(int G=0;G<2;++G) for(int S=0;S<2;++S){
        CAPMODE=0; BARes a=rule2x2(I2.g,P,G==0?BALL:SHELL,S==0?CONT:INT);
        CAPMODE=1; BARes b=rule2x2(I2.g,P,G==0?BALL:SHELL,S==0?CONT:INT);
        CAPMODE=2; BARes c=rule2x2(I2.g,P,G==0?BALL:SHELL,S==0?CONT:INT);
        char x[16],y[16],z[16];
        if(a.ok) snprintf(x,16,"%8ld",a.calls); else snprintf(x,16,"%8s","FAIL");
        if(b.ok) snprintf(y,16,"%8ld",b.calls); else snprintf(y,16,"%8s","FAIL");
        if(c.ok) snprintf(z,16,"%8ld",c.calls); else snprintf(z,16,"%8s","FAIL");
        bool over = a.maxR > P.R_max; if(over) ++nover;
        bool diff = (strcmp(x,y)!=0) || (strcmp(x,z)!=0); if(diff) ++ndiff;
        printf("%-20s %-6s %-5s %7d %7s | %8s %8s %8s%s\n",I2.n,gn[G],sn[S],a.maxR,
               over?"YES":"no",x,y,z, diff?"   <-- CHANGES":"");
    }
    printf("\ncells evaluating above the declared cap: %d of 48\n",nover);
    printf("cells whose reported cost changes under strict enforcement: %d of 48\n",ndiff);
    printf("\n--- randomised trap chains, k=32, medians ---\n");
    for(int mode=0;mode<3;++mode){ CAPMODE=mode;
        std::vector<std::vector<long>> M(4);
        int mx=0;
        for(int sd=0;sd<20;++sd){ Graph g=trap_chain_random(32,1234u+sd,10.0,60.0);
            BARes rr[4]={rule2x2(g,P,BALL,CONT),rule2x2(g,P,BALL,INT),
                         rule2x2(g,P,SHELL,CONT),rule2x2(g,P,SHELL,INT)};
            for(int t=0;t<4;++t){ if(rr[t].ok) M[t].push_back(rr[t].calls); if(rr[t].maxR>mx) mx=rr[t].maxR; } }
        auto med=[](std::vector<long> x){ std::sort(x.begin(),x.end()); return x.empty()?-1L:x[x.size()/2]; };
        printf("  mode %d (maxR=%d): ball-cont %ld (%zu/20)  ball-int %ld (%zu/20)  shell-cont %ld (%zu/20)  shell-int %ld (%zu/20)\n",
               mode,mx,med(M[0]),M[0].size(),med(M[1]),M[1].size(),med(M[2]),M[2].size(),med(M[3]),M[3].size());
    }
    return 0;
}
