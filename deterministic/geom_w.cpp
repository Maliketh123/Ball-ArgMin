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
#include <functional>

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
    int    R_max     = 16;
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


// ----------------------------------------------------------- shell VND ------
enum Struct { BALL_N, SHELL };
struct VRes { bool ok=false; long calls=0; int wins=0; };
static VRes vnd(const Graph& g, Struct st, int kmin, int kmax, long budget){
    long calls=0; auto rd=[&](int v){ ++calls; return g.potential[v]; };
    std::vector<int> D(g.n,-1), touched;
    int x=g.start_node; double fx=rd(x); VRes r;
    if(fx<=EPS){ r.ok=(x==g.target_node); r.calls=calls; return r; }
    int k=kmin;
    while(calls<budget){
        for(int v:touched) D[v]=-1; touched.clear();
        std::deque<int> q; q.push_back(x); D[x]=0; touched.push_back(x);
        while(!q.empty()){ int u=q.front(); q.pop_front(); if(D[u]==k) continue;
            for(int w:g.adj[u]) if(D[w]<0){D[w]=D[u]+1;touched.push_back(w);q.push_back(w);} }
        std::vector<int> nb;
        for(int v:touched) if(st==SHELL? D[v]==k : (D[v]>0&&D[v]<=k)) nb.push_back(v);
        int best=-1; double bv=fx; bool done=false;
        for(int v:nb){ double fv=rd(v);
            if(fv<=EPS){best=v;done=true;break;}
            if(fv<bv-1e-12){bv=fv;best=v;}
            if(calls>=budget)break; }
        if(done){ r.ok=(best==g.target_node); r.calls=calls; return r; }
        if(best>=0){ x=best; fx=bv; k=kmin; } else { ++k; if(k>kmax) break; } }
    r.calls=calls; return r; }

// ------------------------------------------------- Tabu, recency + frequency
static VRes tabu(const Graph& g,int L,double w,long budget){
    std::deque<int> tb; std::vector<char> in(g.n,0); std::vector<long> fr(g.n,0);
    double scale=1.0; { double lo=g.potential[g.start_node],hi=lo;
        for(int v:g.adj[g.start_node]){lo=std::min(lo,g.potential[v]);hi=std::max(hi,g.potential[v]);}
        scale=std::max(1.0,hi-lo); }
    long calls=0; int x=g.start_node; ++calls; ++fr[x];
    bool hit=g.potential[x]<=EPS;
    while(!hit&&calls<budget){ int best=-1; double bv=1e300;
        for(int v:g.adj[x]){ ++calls; double fv=g.potential[v];
            if(fv<=EPS){best=v;break;} if(in[v])continue;
            double sc=fv+w*(double)fr[v]*scale; if(sc<bv){bv=sc;best=v;} }
        if(best<0){ if(tb.empty())break; best=tb.front(); }
        tb.push_back(x); in[x]=1;
        while((int)tb.size()>L){ in[tb.front()]=0; tb.pop_front(); }
        x=best; ++fr[x]; if(g.potential[x]<=EPS) hit=true; }
    VRes r; r.ok=hit; r.calls=calls; return r; }

// ------------------------------------------------------- VNS, random shaking
static VRes vns(const Graph& g,int seeds,int kmax,long budget){
    int wins=0; double cs=0; std::vector<int> dist(g.n);
    for(int s=0;s<seeds;++s){ std::mt19937 gen((unsigned)(9000+s)); long calls=0;
        auto rd=[&](int v){ ++calls; return g.potential[v]; };
        std::function<int(int,bool&)> descend=[&](int st,bool&found)->int{
            int y=st; rd(y); if(g.potential[y]<=EPS){found=true;return y;}
            for(int it=0; it<1000000 && calls<budget; ++it){ int b=y; double bv=g.potential[y];
                for(int v:g.adj[y]){ double fv=rd(v); if(fv<=EPS){found=true;return v;}
                    if(fv<bv){bv=fv;b=v;} }
                if(b==y) return y; y=b; } return y; };
        bool found=false; int x=descend(g.start_node,found); int k=1;
        while(!found && calls<budget && k<=kmax){
            std::fill(dist.begin(),dist.end(),-1); std::deque<int> q; q.push_back(x); dist[x]=0;
            std::vector<int> sph;
            while(!q.empty()){ int u=q.front(); q.pop_front();
                if(dist[u]==k){sph.push_back(u);continue;}
                for(int w:g.adj[u]) if(dist[w]<0){dist[w]=dist[u]+1;q.push_back(w);} }
            if(sph.empty()){++k;continue;}
            int y=sph[gen()%sph.size()]; int z=descend(y,found); if(found)break;
            if(g.potential[z]<g.potential[x]-1e-12){x=z;k=1;} else ++k; }
        if(found){ ++wins; cs+=calls; } }
    VRes r; r.ok=wins>0; r.calls = wins? (long)(cs/wins) : 0; r.wins=wins; return r; }

// --------------------------------------------------- non-chain generators ---

// Portable, deterministic Fisher-Yates.  std::shuffle is NOT specified to give
// the same permutation across standard libraries (libstdc++ and libc++ differ),
// so the instances it generates would not match across toolchains.  This does.
template<class It, class G>
static void det_shuffle(It first, It last, G& gen){
    const long n = last - first;
    for (long i = n - 1; i > 0; --i) {
        const long j = (long)(gen() % (unsigned long long)(i + 1));
        std::swap(first[i], first[j]);
    }
}

static void plant_pockets(Graph& g, std::mt19937& gen, int np){
    std::vector<int> cand;
    for(int v=0;v<g.n;++v) if(v!=g.target_node&&v!=g.start_node&&g.potential[v]>1.0) cand.push_back(v);
    det_shuffle(cand.begin(),cand.end(),gen); int placed=0;
    for(int v:cand){ if(placed>=np)break; double lo=1e300;
        for(int u:g.adj[v]) lo=std::min(lo,g.potential[u]);
        if(lo<=0.5)continue; double t=lo-0.35*lo; if(t<=0.2)continue;
        g.potential[v]=t; ++placed; } }
static void plant_barriers(Graph& g, std::mt19937& gen, int nt, double h){
    std::vector<int> d(g.n,-1); std::deque<int> q; d[g.target_node]=0; q.push_back(g.target_node);
    while(!q.empty()){int u=q.front();q.pop_front();
        for(int w:g.adj[u]) if(d[w]<0){d[w]=d[u]+1;q.push_back(w);} }
    std::vector<int> junc;
    for(int v=0;v<g.n;++v) if(v!=g.target_node&&d[v]>2&&(int)g.adj[v].size()>=3) junc.push_back(v);
    det_shuffle(junc.begin(),junc.end(),gen);
    std::vector<char> used(g.n,0); int placed=0;
    for(int j:junc){ if(placed>=nt)break; if(used[j])continue;
        int b=-1,bd=1<<30;
        for(int u:g.adj[j]) if(d[u]>=0&&d[u]<bd&&u!=g.target_node&&!used[u]){bd=d[u];b=u;}
        if(b<0||bd>=d[j])continue;
        std::vector<int> pk;
        for(int u:g.adj[j]) if(u!=b&&u!=g.target_node&&!used[u]&&d[u]>=d[j]) pk.push_back(u);
        if(pk.size()<2)continue;
        g.potential[b]=g.potential[j]+h; double cur=g.potential[j];
        for(int t=0;t<2;++t){ cur-=0.30*cur; if(cur<=0.25)break; g.potential[pk[t]]=cur; used[pk[t]]=1; }
        used[j]=1; used[b]=1; ++placed; } }
static double DEEP_H=0.0;
static Graph gen_randreg(int N,int r,int np,unsigned seed){
    std::mt19937 gen(seed); Graph g; g.n=N; g.adj.assign(N,{}); g.potential.assign(N,0.0);
    std::vector<int> perm(N); for(int i=0;i<N;++i)perm[i]=i;
    det_shuffle(perm.begin(),perm.end(),gen);
    std::set<std::pair<int,int>> have;
    auto add=[&](int a,int b){ if(a==b)return false; auto k=std::minmax(a,b);
        if(have.count({k.first,k.second}))return false;
        have.insert({k.first,k.second}); g.add_edge(a,b); return true; };
    for(int i=0;i<N;++i) add(perm[i],perm[(i+1)%N]);
    int extra=std::max(0,(r-2)*N/2);
    for(int t=0,tr=0;t<extra&&tr<40*extra;++tr) if(add((int)(gen()%N),(int)(gen()%N))) ++t;
    g.target_node=perm[0];
    std::vector<int> d(N,-1); std::deque<int> q; d[g.target_node]=0; q.push_back(g.target_node);
    int far=g.target_node;
    while(!q.empty()){int u=q.front();q.pop_front();far=u;
        for(int w:g.adj[u]) if(d[w]<0){d[w]=d[u]+1;q.push_back(w);} }
    for(int v=0;v<N;++v) g.potential[v]=(d[v]<0)?1e9:2.0*d[v];
    g.potential[g.target_node]=0.0; g.start_node=far;
    if(DEEP_H>0) plant_barriers(g,gen,np,DEEP_H); else plant_pockets(g,gen,np);
    return g; }
static Graph gen_prox(int N,int k,int dim,int np,unsigned seed){
    std::mt19937 gen(seed); auto U01=[&]{return (double)gen()/4294967296.0;};
    std::vector<std::vector<double>> X(N,std::vector<double>(dim));
    for(auto&p:X) for(double&c:p) c=U01();
    auto d2=[&](int a,int b){ double s=0; for(int t=0;t<dim;++t){double dd=X[a][t]-X[b][t];s+=dd*dd;} return s; };
    Graph g; g.n=N; g.adj.assign(N,{}); g.potential.assign(N,0.0);
    std::set<std::pair<int,int>> have;
    auto add=[&](int a,int b){ if(a==b)return; auto k2=std::minmax(a,b);
        if(have.count({k2.first,k2.second}))return; have.insert({k2.first,k2.second}); g.add_edge(a,b); };
    std::vector<std::pair<double,int>> nn(N);
    for(int i=0;i<N;++i){ for(int j=0;j<N;++j) nn[j]={d2(i,j),j};
        std::nth_element(nn.begin(),nn.begin()+k+1,nn.end());
        std::sort(nn.begin(),nn.begin()+k+1);
        for(int t=1;t<=k;++t) add(i,nn[t].second); }
    int tgt=0; double best=1e300;
    for(int i=0;i<N;++i){ double s=0; for(int t=0;t<dim;++t) s+=X[i][t]*X[i][t];
        if(s<best){best=s;tgt=i;} }
    g.target_node=tgt;
    for(int v=0;v<N;++v) g.potential[v]=10.0*std::sqrt(d2(v,tgt));
    g.potential[tgt]=0.0;
    int far=0; double fb=-1; for(int i=0;i<N;++i) if(g.potential[i]>fb){fb=g.potential[i];far=i;}
    g.start_node=far;
    if(DEEP_H>0) plant_barriers(g,gen,np,DEEP_H); else plant_pockets(g,gen,np);
    return g; }
static bool ok_instance(const Graph& g){
    for(int v=0;v<g.n;++v) if((int)g.adj[v].size()==1&&g.potential[v]>EPS) return false;
    std::vector<char> seen(g.n,0); std::deque<int> q; q.push_back(g.start_node); seen[g.start_node]=1;
    while(!q.empty()){int u=q.front();q.pop_front();
        for(int w:g.adj[u]) if(!seen[w]){seen[w]=1;q.push_back(w);} }
    if(!seen[g.target_node]) return false;
    for(int v=0;v<g.n;++v) if(v!=g.target_node&&g.potential[v]<=EPS) return false;
    int x=g.start_node;
    for(int s=0;s<4*g.n+8;++s){ if(g.potential[x]<=EPS) return false;
        int b=x; double bv=g.potential[x];
        for(int u:g.adj[x]) if(g.potential[u]<bv){bv=g.potential[u];b=u;}
        if(b==x) return true; x=b; }
    return false; }
static void cell(char*b,const BARes&r){
    if(r.ok) snprintf(b,16,"%8ld",r.calls); else snprintf(b,16,"%8s","FAIL"); }


static const long CAP=5000000;
static void cellv(char*b,const VRes&r){ if(r.ok) snprintf(b,16,"%8ld",r.calls); else snprintf(b,16,"%8s","FAIL"); }
static VRes best_tabu(const Graph& g,double w){ VRes b; b.ok=false; b.calls=0;
    for(int L:{2,4,8,16,32,64,128,256}){ VRes r=tabu(g,L,w,CAP);
        if(r.ok && (!b.ok || r.calls<b.calls)) b=r; } return b; }
static VRes best_vns(const Graph& g){ VRes b; b.ok=false;
    for(int k:{2,4,8,16}){ VRes r=vns(g,20,k,CAP);
        fprintf(stderr,"    VNS kmax=%2d : %2d/20 seeds solved, mean %ld\n",k,r.wins,r.calls);
        if(r.ok&&(!b.ok||r.calls<b.calls)) b=r; }
    fprintf(stderr,"  --> chosen setting solved %d/20 seeds\n",b.wins); return b; }

int main(int argc,char**argv){
    setvbuf(stdout,nullptr,_IOLBF,0);
    const bool fast=(argc>1&&strcmp(argv[1],"fast")==0);
    BAParams P; P.trigger=1; P.theta=0.5; P.R_max=32;  // theta held-out; R_max matched to k_max
    printf("=====================================================================\n");
    printf(" BALL vs SHELL: every family, one fixed setting per method\n");
    printf(" ball argmin: sigma0=2, beta=0.85, theta=0.5 (held-out), no operator\n");
    printf(" shell VND  : kmin=1, kmax=32.  Tabu/VNS at their best swept setting.\n");
    printf(" calls = every objective read, repeats included, identical accounting\n");
    printf("=====================================================================\n\n");
    printf("%-22s %9s %9s %9s %9s %9s\n","instance","ball","shell VND","Tabu","Tabu+freq","VNS");
    struct I{const char*n;Graph g;};
    std::vector<I> v={{"trap chain k=8",trap_chain(8,25.0)},{"trap chain k=32",trap_chain(32,25.0)},
      {"trap chain k=128",trap_chain(128,25.0)},{"trap chain k=256",trap_chain(256,25.0)},
      {"corridor N=400",labyrinth_N(400)},{"corridor N=1600",labyrinth_N(1600)},
      {"barrier h=5",path_barrier(40,15,1,5)},{"barrier h=20",path_barrier(40,15,2,20)},
      {"barrier h=1000",path_barrier(40,15,4,1000)},
      {"lattice d=2 L=20",lattice(20,2)},{"lattice d=3 L=8",lattice(8,3)},{"lattice d=3 L=12",lattice(12,3)}};
    for(auto&I2:v){ BARes b=ball_argmin(I2.g,P);
        VRes s1=vnd(I2.g,SHELL,1,32,CAP), t0=best_tabu(I2.g,0.0), t1=best_tabu(I2.g,1.0), vn=best_vns(I2.g);
        char c0[16],c1[16],c2[16],c3[16],c4[16];
        cell(c0,b); cellv(c1,s1); cellv(c2,t0); cellv(c3,t1); cellv(c4,vn);
        printf("%-22s %9s %9s %9s %9s %9s\n",I2.n,c0,c1,c2,c3,c4); }

    printf("\n--- 20 randomised trap chains, k=32 (medians over solved) ---\n\n");
    { std::vector<double> A,B,C,D2,E; 
      for(int s=0;s<20;++s){ Graph g=trap_chain_random(32,1234u+s,10.0,60.0);
        BARes b=ball_argmin(g,P); if(b.ok)A.push_back(b.calls);
        VRes s1=vnd(g,SHELL,1,32,CAP); if(s1.ok)B.push_back(s1.calls);
        VRes t0=best_tabu(g,0.0); if(t0.ok)C.push_back(t0.calls);
        VRes t1=best_tabu(g,1.0); if(t1.ok)D2.push_back(t1.calls);
        VRes vn=best_vns(g); if(vn.ok)E.push_back(vn.calls); }
      auto md=[](std::vector<double> x){ std::sort(x.begin(),x.end()); return x.empty()?-1.0:x[x.size()/2]; };
      printf("  ball %.0f (%zu/20)   shell VND %.0f (%zu/20)   Tabu %.0f (%zu/20)   Tabu+freq %.0f (%zu/20)   VNS %.0f (%zu/20)\n",
             md(A),A.size(),md(B),B.size(),md(C),C.size(),md(D2),D2.size(),md(E),E.size()); }

    printf("\n--- non-chain families, 20 instances each, barrier height swept ---\n\n");
    printf("%-34s %8s %9s %9s %9s\n","family","h","ball","shell VND","Tabu+freq");
    struct F{const char*n;int kind,N,a,b;};
    std::vector<F> fams={{"random near-regular r=4, |V|=400",0,400,4,24},
                         {"random near-regular r=6, |V|=400",0,400,6,24},
                         {"random near-regular r=4, |V|=1600",0,1600,4,96},
                         {"proximity 8-NN in R^2, |V|=400",1,400,8,24},
                         {"proximity 8-NN in R^4, |V|=400",2,400,8,24}};
    if(fast) fams.resize(2);
    const int NI = fast?6:20;
    for(auto&F2:fams) for(double h:{0.0,10.0,40.0}){
        DEEP_H=h; std::vector<double> A,B,C; int kept=0; unsigned sd=5000;
        while(kept<NI && sd<9000){
            Graph g = (F2.kind==0)? gen_randreg(F2.N,F2.a,F2.b,sd)
                    : (F2.kind==1)? gen_prox(F2.N,F2.a,2,F2.b,sd) : gen_prox(F2.N,F2.a,4,F2.b,sd);
            ++sd; if(!ok_instance(g)) continue; ++kept;
            BARes b=ball_argmin(g,P); if(b.ok)A.push_back(b.calls);
            VRes s1=vnd(g,SHELL,1,32,CAP); if(s1.ok)B.push_back(s1.calls);
            VRes t1=best_tabu(g,1.0); if(t1.ok)C.push_back(t1.calls); }
        auto md=[](std::vector<double> x){ std::sort(x.begin(),x.end()); return x.empty()?-1.0:x[x.size()/2]; };
        printf("%-34s %8.0f %6.0f/%-2zu %6.0f/%-2zu %6.0f/%-2zu\n",F2.n,h,
               md(A),A.size(),md(B),B.size(),md(C),C.size()); }
    DEEP_H=0.0;
    return 0;
}

