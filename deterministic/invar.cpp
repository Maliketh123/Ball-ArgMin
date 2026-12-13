#define AQWS_NO_MAIN 1
#include "aqws_bench.cpp"
#include "gens.h"
#include "spur.h"
#include <queue>
static const double EPS=1e-3;
// the four invariants the paper asserts on every instance
static void check(const char* nm, const Graph& g){
    int nbad=0;
    // 1. greedy from start stalls (does not reach the target)
    int x=g.start_node; bool solved=false;
    for(int it=0;it<1000000;++it){ if(g.potential[x]<=EPS){solved=true;break;}
        int b=x; double bv=g.potential[x];
        for(int v:g.adj[x]) if(g.potential[v]<bv){bv=g.potential[v];b=v;}
        if(b==x) break; x=b; }
    // 2. target is the unique global minimum
    int argmins=0; double mn=1e300;
    for(int v=0;v<g.n;++v) mn=std::min(mn,g.potential[v]);
    for(int v=0;v<g.n;++v) if(g.potential[v]<=mn+1e-12) ++argmins;
    // 3. target reachable from start
    std::vector<char> seen(g.n,0); std::queue<int> q; q.push(g.start_node); seen[g.start_node]=1;
    while(!q.empty()){int u=q.front();q.pop();for(int v:g.adj[u])if(!seen[v]){seen[v]=1;q.push(v);} }
    // 4. no vertex above tolerance has degree one
    int deg1=0; for(int v=0;v<g.n;++v) if(g.potential[v]>EPS && g.degree(v)==1) ++deg1;
    printf("%-30s n=%5d  greedy_stalls=%s  unique_min=%s  reachable=%s  deg1_above_tol=%d",
           nm,g.n, solved?"NO <-- BAD":"yes",
           (argmins==1 && g.potential[g.target_node]<=mn+1e-12)?"yes":"NO <-- BAD",
           seen[g.target_node]?"yes":"NO <-- BAD", deg1);
    if(solved||argmins!=1||!seen[g.target_node]||deg1>0){ printf("   *** INVARIANT VIOLATED ***"); ++nbad; }
    printf("\n");
    // report where greedy stalls and the escape distance from there
    if(!solved){
        std::vector<int> d(g.n,-1); std::queue<int> qq; qq.push(x); d[x]=0;
        int best=-1;
        while(!qq.empty()){ int u=qq.front();qq.pop();
            for(int v:g.adj[u]) if(d[v]<0){ d[v]=d[u]+1; qq.push(v);
                if(g.potential[v]<g.potential[x]-1e-12 && (best<0||d[v]<d[best])) best=v; } }
        printf("%-30s   greedy stalls at vertex %d (f=%.3f); nearest strictly lower vertex at distance r=%d\n",
               "",x,g.potential[x], best>=0? d[best] : -1);
    }
}
int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    printf("INVARIANT CHECK: spur chain against the paper's four invariants\n");
    printf("(trap chain shown first as the reference it must match in kind)\n\n");
    char nm[64];
    check("trap chain k=32 (reference)", trap_chain(32,25.0));
    for(int L:{1,2,3,4}){ snprintf(nm,64,"spur chain k=32 L=%d",L); check(nm, spur_chain(32,L,25.0)); }
    for(int k:{8,128}){ snprintf(nm,64,"spur chain k=%d L=2",k); check(nm, spur_chain(k,2,25.0)); }
    printf("\n-- randomised variant, first 3 seeds --\n");
    for(int s=0;s<3;++s){ snprintf(nm,64,"spur random k=32 L=2 seed %d",2234+s);
        check(nm, spur_chain_random(32,2,2234u+s,10.0,60.0)); }
    return 0;
}
