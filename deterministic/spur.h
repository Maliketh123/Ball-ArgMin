// =============================================================================
//  SECOND CORRIDOR GENERATOR -- spur chain.
//
//  Structurally distinct from the trap chain: the deceptive pocket is a pendant
//  SPUR of tunable length L terminating in a triangle (so no vertex above
//  tolerance has degree one), rather than a fixed three-vertex pocket.  The
//  escape distance is therefore r = L+2 and can be VARIED, which the trap chain
//  cannot do.  Macro topology is a corridor: one geodesic route along the
//  backbone, each cell gated by a raised vertex.
//
//      b_i ---- g_i ---- b_{i+1}        (backbone, g_i raised by h)
//       |
//      s_{i,1} ... s_{i,L}              (descending spur)
//                   |   \
//                  p_i - q_i            (terminal triangle, degree >= 2)
//
//  Greedy from b_i descends the spur to the triangle and stalls there.  The
//  nearest strictly lower vertex is b_{i+1}, at distance L+2.
// =============================================================================
static Graph spur_chain(int k, int L, double h)
{
    const int per = 1 + 1 + L + 2;          // b_i, g_i, spur(L), p_i, q_i
    Graph g; g.n = per*k + 1; g.adj.assign(g.n, {}); g.potential.assign(g.n, 0.0);
    auto B=[&](int i){ return per*i; };
    auto G=[&](int i){ return per*i+1; };
    auto S=[&](int i,int j){ return per*i+1+j; };     // j = 1..L
    auto P=[&](int i){ return per*i+2+L; };
    auto Q=[&](int i){ return per*i+3+L; };
    const int tgt = per*k;

    for(int i=0;i<k;++i){
        g.add_edge(B(i), G(i));
        g.add_edge(G(i), (i+1<k)? B(i+1) : tgt);
        g.add_edge(B(i), S(i,1));
        for(int j=1;j<L;++j) g.add_edge(S(i,j), S(i,j+1));
        g.add_edge(S(i,L), P(i));
        g.add_edge(S(i,L), Q(i));
        g.add_edge(P(i),  Q(i));                      // terminal triangle

        // backbone descends by 4 per cell; spur descends below its own backbone
        const double fb = 4.0*(k-i) + 3.0;
        g.potential[B(i)] = fb;
        for(int j=1;j<=L;++j) g.potential[S(i,j)] = fb - 0.4*j;
        g.potential[P(i)] = fb - 0.4*L - 0.5;
        g.potential[Q(i)] = fb - 0.4*L - 0.4;
        g.potential[G(i)] = fb + h;                   // the gate
    }
    g.potential[tgt]=0; g.start_node=B(0); g.target_node=tgt; return g;
}

static Graph spur_chain_random(int k,int L,unsigned seed,double hmin,double hmax)
{
    std::mt19937 gen(seed); auto U01=[&]{ return (double)gen()/4294967296.0; };
    const int per = 1 + 1 + L + 2;
    Graph g; g.n = per*k + 1; g.adj.assign(g.n, {}); g.potential.assign(g.n, 0.0);
    auto B=[&](int i){ return per*i; };
    auto G=[&](int i){ return per*i+1; };
    auto S=[&](int i,int j){ return per*i+1+j; };
    auto P=[&](int i){ return per*i+2+L; };
    auto Q=[&](int i){ return per*i+3+L; };
    const int tgt = per*k;
    std::vector<double> fb(k); double acc=0;
    for(int i=k-1;i>=0;--i){ acc += 3.0 + 3.0*U01(); fb[i]=acc; }
    for(int i=0;i<k;++i){
        g.add_edge(B(i), G(i));
        g.add_edge(G(i), (i+1<k)? B(i+1) : tgt);
        g.add_edge(B(i), S(i,1));
        for(int j=1;j<L;++j) g.add_edge(S(i,j), S(i,j+1));
        g.add_edge(S(i,L), P(i)); g.add_edge(S(i,L), Q(i)); g.add_edge(P(i), Q(i));
        const double nxt=(i+1<k)? fb[i+1] : 0.0, room=fb[i]-nxt;
        double d=0.0;
        for(int j=1;j<=L;++j){ d += 0.10*room + 0.05*room*U01(); g.potential[S(i,j)]=fb[i]-d; }
        g.potential[B(i)]=fb[i];
        g.potential[Q(i)]=fb[i]-d-0.04*room;
        g.potential[P(i)]=fb[i]-d-0.05*room;
        g.potential[G(i)]=fb[i]+hmin+(hmax-hmin)*U01();
    }
    g.potential[tgt]=0; g.start_node=B(0); g.target_node=tgt; return g;
}
