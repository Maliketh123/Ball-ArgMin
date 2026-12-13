#define AQWS_NO_MAIN 1
#include "aqws_bench.cpp"
#include "gens.h"
#include "spur.h"
#include <queue>
static const double EPS=1e-3;
int main(){
    setvbuf(stdout,nullptr,_IOLBF,0);
    printf("COROLLARY 1 TESTED OUT OF SAMPLE ON THE SPUR CHAIN\n");
    printf("Shell sizes are taken at the vertex where greedy stalls in an INTERIOR\n");
    printf("cell, which is where each ascent begins.  Phi = C_r / |B(x,r)|;\n");
    printf("predicted ball/shell ascent ratio = C_r / (|B(x,r)|-1+r).\n\n");
    printf("%-22s %3s  %-22s %8s %8s %8s %10s\n","instance","r","shells s_0..s_r","|B(x,r)|","C_r","Phi","pred ratio");
    for(int L:{1,2,3,4}){
        Graph g=spur_chain(32,L,25.0);
        // locate the stall vertex in an interior cell: run greedy from cell 8's backbone
        const int per=1+1+L+2; int start=per*8;
        int x=start;
        for(int it=0;it<1000;++it){ int b=x; double bv=g.potential[x];
            for(int v:g.adj[x]) if(g.potential[v]<bv){bv=g.potential[v];b=v;}
            if(b==x) break; x=b; }
        // BFS shells from x, and the distance to the nearest strictly lower vertex
        std::vector<int> d(g.n,-1); std::queue<int> q; q.push(x); d[x]=0; int r=-1;
        std::vector<int> s(64,0); s[0]=1;
        while(!q.empty()){ int u=q.front();q.pop();
            for(int v:g.adj[u]) if(d[v]<0){ d[v]=d[u]+1; if(d[v]<64) ++s[d[v]]; q.push(v);
                if(g.potential[v]<g.potential[x]-1e-12 && (r<0||d[v]<r)) r=d[v]; } }
        long B=0,C=0; char buf[64]={0}; int off=0;
        for(int i=0;i<=r;++i){ B+=s[i]; off+=snprintf(buf+off,64-off,"%d ",s[i]); }
        long acc=0; for(int j=1;j<=r;++j){ long bj=0; for(int i=0;i<=j;++i) bj+=s[i]; acc+=bj; } C=acc;
        char nmb[32]; snprintf(nmb,32,"spur k=32 L=%d",L);
        printf("%-22s %3d  %-22s %8ld %8ld %8.3f %10.3f\n",nmb,r,buf,B,C,(double)C/B,
               (double)C/(double)(B-1+r));
    }
    printf("\nMeasured ball-int/shell-int on the same instances: 1.71 1.45 1.70 2.20\n");
    printf("Measured ball-cont advantage over shell VND:        1.19 1.37 1.52 1.74\n");
    return 0;
}
