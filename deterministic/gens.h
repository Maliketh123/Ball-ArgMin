static Graph trap_chain(int k,double h){
    Graph g; g.n=5*k+1; g.adj.assign(g.n,{}); g.potential.assign(g.n,0.0);
    auto E=[](int i){return 5*i;};auto T=[](int i){return 5*i+1;};
    auto U=[](int i){return 5*i+2;};auto W=[](int i){return 5*i+3;};auto B=[](int i){return 5*i+4;};
    const int tgt=5*k;
    for(int i=0;i<k;++i){ g.add_edge(E(i),T(i));g.add_edge(T(i),U(i));g.add_edge(U(i),W(i));
        g.add_edge(W(i),T(i));g.add_edge(E(i),B(i)); g.add_edge(B(i),(i+1<k)?E(i+1):tgt);
        double fe=4.0*(k-i)+3.0;
        g.potential[E(i)]=fe;g.potential[T(i)]=fe-1.0;g.potential[U(i)]=fe-2.0;
        g.potential[W(i)]=fe-3.0;g.potential[B(i)]=fe+h; }
    g.potential[tgt]=0; g.start_node=E(0); g.target_node=tgt; return g; }
static Graph trap_chain_random(int k,unsigned seed,double hmin,double hmax){
    std::mt19937 gen(seed); auto U01=[&]{return (double)gen()/4294967296.0;};
    Graph g; g.n=5*k+1; g.adj.assign(g.n,{}); g.potential.assign(g.n,0.0);
    auto E=[](int i){return 5*i;};auto T=[](int i){return 5*i+1;};
    auto U=[](int i){return 5*i+2;};auto W=[](int i){return 5*i+3;};auto B=[](int i){return 5*i+4;};
    const int tgt=5*k; std::vector<double> fe(k); double acc=0;
    for(int i=k-1;i>=0;--i){acc+=3.0+3.0*U01();fe[i]=acc;}
    for(int i=0;i<k;++i){ g.add_edge(E(i),T(i));g.add_edge(T(i),U(i));g.add_edge(U(i),W(i));
        g.add_edge(W(i),T(i));g.add_edge(E(i),B(i)); g.add_edge(B(i),(i+1<k)?E(i+1):tgt);
        const double nxt=(i+1<k)?fe[i+1]:0.0, room=fe[i]-nxt;
        const double d1=0.15*room+0.10*room*U01(),d2=d1+0.15*room,d3=d2+0.15*room;
        g.potential[E(i)]=fe[i];g.potential[T(i)]=fe[i]-d1;g.potential[U(i)]=fe[i]-d2;
        g.potential[W(i)]=fe[i]-d3;g.potential[B(i)]=fe[i]+hmin+(hmax-hmin)*U01(); }
    g.potential[tgt]=0; g.start_node=E(0); g.target_node=tgt; return g; }
struct R_t{bool ok;long calls;};
static R_t tabu_freq(const Graph& g,int L,double w,long budget){
    const double EPS=1e-3; std::deque<int> tb; std::vector<char> in(g.n,0);
    std::vector<long> freq(g.n,0); double scale=1.0;
    { double lo=g.potential[g.start_node],hi=lo;
      for(int v:g.adj[g.start_node]){lo=std::min(lo,g.potential[v]);hi=std::max(hi,g.potential[v]);}
      scale=std::max(1.0,hi-lo); }
    long calls=0;int x=g.start_node;++calls;++freq[x];
    bool hit=g.potential[x]<=EPS;
    while(!hit&&calls<budget){ int best=-1;double bv=1e300;
        for(int v:g.adj[x]){++calls;const double fv=g.potential[v];
            if(fv<=EPS){best=v;break;} if(in[v])continue;
            const double s=fv+w*(double)freq[v]*scale; if(s<bv){bv=s;best=v;} }
        if(best<0){if(tb.empty())break;best=tb.front();}
        tb.push_back(x);in[x]=1;
        while((int)tb.size()>L){in[tb.front()]=0;tb.pop_front();}
        x=best;++freq[x]; if(g.potential[x]<=EPS)hit=true; }
    return {hit,calls}; }
