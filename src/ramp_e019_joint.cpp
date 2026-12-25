// Fixed-threshold marginal summaries. Build with g++ -O3 -std=c++17 -fopenmp.
// Inputs are the unmodified one-partition binaries produced by datasets.py.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using namespace std;
using I = int64_t;
using Wide = __int128;
using F = long double;
using Clock = chrono::steady_clock;
struct Row { I x,y,w; };
struct Query { I a,b; };
struct Answer {
    Wide excess; I count;
    bool operator==(const Answer& z) const {return excess==z.excess && count==z.count;}
};
static void check(bool ok, const string& s) {if(!ok) throw runtime_error(s);}
static double elapsed(Clock::time_point start) {return chrono::duration<double,milli>(Clock::now()-start).count();}
template<class T> static vector<T> read_col(ifstream& f, size_t n) {
    vector<T> v(n);
    f.read(reinterpret_cast<char*>(v.data()), sizeof(T)*n);
    check(bool(f), "short column");
    return v;
}
struct Data {
    vector<Row> s;
    vector<Query> q;
    I H=1;
    void init(const string& file, bool smoke, int scale) {
        if(file=="unique"){
            I n=smoke ? 10000 : 1000000;
            for(I i=0;i<n;++i) s.push_back({4*i,4*i+513,1+i%7});
            for(I i=0;i<n/5;++i) {
                I a=4*((i*104729)%n);
                q.push_back({a,a+517});
            }
        } else {
            ifstream f(file,ios::binary);
            auto header=read_col<uint64_t>(f,2);
            size_t n=header[0],m=header[1];
            check(n && m && n<=30000000 && m<=2000000,"unexpected cardinality");
            auto k=read_col<I>(f,n),x=read_col<I>(f,n),y=read_col<I>(f,n);
            auto w=read_col<double>(f,n);
            auto r=read_col<I>(f,m),a=read_col<I>(f,m),b=read_col<I>(f,m);
            check(f.peek()==EOF,"trailing data");
            I origin=*min_element(x.begin(),x.end());
            for(size_t j=0;j<n;j+=smoke?max<size_t>(1,n/10000):1){
                check(k[j]==k[0] && x[j]<y[j] && isfinite(w[j]) && w[j]>0 && w[j]<1e8,"invalid row");
                I v=llround(w[j]*scale);
                check(abs(v-w[j]*scale)<1e-5,"non-integral scaled weight");
                s.push_back({x[j]-origin,y[j]-origin,v});
            }
            for(size_t i=0;i<m;i+=smoke?max<size_t>(1,m/512):1){
                check(r[i]==k[0] && a[i]<b[i],"invalid probe");
                q.push_back({a[i]-origin,b[i]-origin});
            }
        }
        for(auto v:s) H=max(H,v.y-v.x);
    }
};
struct Event { I key,w; };
struct Ends {
    vector<Event> x,y;
    Ends(const vector<Row>& rows,I t){
        for(const Row& s:rows) if(s.y-s.x>=t){
            x.push_back({s.x,s.w}); y.push_back({s.y-t,s.w});
        }
        auto cmp=[](Event a, Event b){return a.key<b.key;};
        sort(x.begin(),x.end(),cmp); sort(y.begin(),y.end(),cmp);
    }
};
// Prefix slots 1..u represent all events through the corresponding key.
// Inclusive and strict cuts are interchangeable in the integral only.
struct Prefix {
    vector<I> z, w{0}, starts;
    vector<Wide> m;
    void append(I key,I dw,I dx,bool moment,bool keep_starts){
        if(z.empty()){
            if(moment) m.push_back(0);
            if(keep_starts) starts.push_back(0);
        }
        z.push_back(key); w.push_back(w.back()+dw);
        if(moment) m.push_back(m.back()+Wide(key)*dw);
        if(keep_starts) starts.push_back(starts.back()+dx);
    }
    void compact(){
        z.shrink_to_fit();w.shrink_to_fit();m.shrink_to_fit();starts.shrink_to_fit();
    }
    void side(const vector<Event>& a,bool moment){
        for(size_t i=0;i<a.size();){
            I c=a[i].key,v=0;
            do {v+=a[i++].w;} while(i<a.size() && a[i].key==c);
            append(c,v,0,moment,false);
        }
        compact();
    }
    void merge_both(const Ends& e,bool augmented){
        size_t i=0,j=0;
        while(i<e.x.size() || j<e.y.size()){
            I key=min(i<e.x.size()?e.x[i].key:INT64_MAX,j<e.y.size()?e.y[j].key:INT64_MAX);
            I dx=0,dy=0;
            while(i<e.x.size() && e.x[i].key==key) dx+=e.x[i++].w;
            while(j<e.y.size() && e.y[j].key==key) dy+=e.y[j++].w;
            if(augmented || dx!=dy) append(key,dx-dy,dx,true,augmented);
        }
        compact();
    }
    size_t rank(I c,bool closed) const {
        return (closed?upper_bound(z.begin(),z.end(),c):lower_bound(z.begin(),z.end(),c))-z.begin();
    }
    Wide integral(I c,size_t i) const {return i ? Wide(c)*w[i]-m[i]:0;}
    size_t bytes() const {return 8*(z.capacity()+w.capacity()+starts.capacity())+16*m.capacity();}
};
enum Plan {SEPARATE, TL_BITS, JOINT, PURE, COMPILED, GEO_FIXED, CHORD_FIXED};
struct Index {
    Prefix x,y,d;
    I t=0;
    // Fold a hinge coefficient and a threshold jump into the event moment.
    // Only used for nonnegative integer-weight Q8 on the checked domain below.
    Wide slope=0, jump=0;
    static constexpr I scale=I(1)<<56;
    void compile(F alpha,F beta){
        slope=Wide(round(alpha*scale)); jump=Wide(round(beta*scale));
        for(size_t i=0;i<d.m.size();++i)
            d.m[i]=slope*d.m[i]-(jump?jump*d.starts[i]:0);
        vector<I>().swap(d.starts);
    }
    Wide score(Query q) const{
        I a=q.a,b=q.b-t;
        auto l=d.rank(a,false),h=d.rank(b,true);
        if(!h) return 0;
        return slope*(Wide(b)*d.w[h]-Wide(a)*d.w[l]) + jump*d.w[l] - (d.m[h]-d.m[l]);
    }
    void build(const Ends& e,I threshold,Plan plan){
        t=threshold;
        if(plan==SEPARATE || plan==TL_BITS){
            x.side(e.x,plan==SEPARATE); y.side(e.y,plan==SEPARATE);
        }
        if(plan!=SEPARATE) d.merge_both(e,plan==JOINT || plan==COMPILED);
    }
    size_t bytes(Plan p) const{
        return ((p==SEPARATE||p==TL_BITS)?x.bytes()+y.bytes():0)+(p==SEPARATE?0:d.bytes());
    }
    template<Plan p> Answer get(Query q) const {
        I a=q.a,b=q.b-t;
        if(b<a || (p==PURE && b==a)) return {0,0};
        if constexpr(p==SEPARATE){
            auto xa=x.rank(a,false),xb=x.rank(b,t>0),ya=y.rank(a,t==0),yb=y.rank(b,false);
            return {x.integral(b,xb)-y.integral(b,yb)-x.integral(a,xa)+y.integral(a,ya),x.w[xb]-y.w[ya]};
        } else {
            auto l=d.rank(a,t==0),h=d.rank(b,t>0);
            Wide excess=d.integral(b,h)-d.integral(a,l);
            if constexpr(p==PURE) return {excess,0};
            if constexpr(p==TL_BITS) return {excess,x.w[x.rank(b,t>0)]-y.w[y.rank(a,t==0)]};
            return {excess,h ? d.starts[h]-(l?d.starts[l]-d.w[l]:0):0};
        }
    }
};
static Answer direct(const vector<Row>& rows,Query q,I t){
    Answer a{0,0};
    for(auto v:rows){
        I l=min(q.b,v.y)-max(q.a,v.x);
        if(l>0 && l>=t){a.excess+=Wide(l-t)*v.w; a.count+=v.w;}
    }
    return a;
}
template<Plan p> static double run_pair(const Index& idx,const vector<Query>& qs,vector<Answer>& out){
    auto begin=Clock::now();
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<qs.size();++i) out[i]=idx.get<p>(qs[i]);
    return elapsed(begin);
}
static double med(vector<double> t){sort(t.begin(),t.end());return 0.5*(t[(t.size()-1)/2]+t[t.size()/2]);}
static void times(const vector<double>& t){
    cout<<"[";
    for(size_t i=0;i<t.size();++i) cout<<(i?",":"")<<t[i];
    cout<<"]";
}
static void pairs(const Data& a,I t,const string& name){
    auto stamp=Clock::now();
    Ends ends(a.s,t);
    double prep=elapsed(stamp);
    Index idx[3]; double build[3]; vector<double> timing[3];
    vector<Answer> out[3];
    for(int p=0;p<3;++p){
        stamp=Clock::now();
        idx[p].build(ends,t,Plan(p)); build[p]=elapsed(stamp);
        out[p].resize(a.q.size());
    }
    size_t active=0;
    for(int rep=-1;rep<9;++rep){
        for(int k=0;k<3;++k){
            int p=(rep+k+3)%3;
            double ms=p==0 ? run_pair<SEPARATE>(idx[p],a.q,out[p]):
                      p==1 ? run_pair<TL_BITS>(idx[p],a.q,out[p]):run_pair<JOINT>(idx[p],a.q,out[p]);
            if(rep>=0) timing[p].push_back(ms);
        }
        check(out[0]==out[1] && out[0]==out[2],"joint/dual/separate answer mismatch");
    }
    for(auto v:out[0]) active+=(v.count>0);
    size_t nscan=min<size_t>(128,a.q.size());
    int errors=0;
    #pragma omp parallel for reduction(+:errors)
    for(size_t i=0;i<nscan;++i){
        size_t j=i*a.q.size()/nscan;
        errors+=!(direct(a.s,a.q[j],t)==out[0][j]);
    }
    check(!errors && active,"pair reference or coverage failure");
    for(int p=0;p<3;++p){
        cout<<"{\"dataset\":\""<<name<<"\",\"arm\":\""<<array<string,3>{"separate","timeline_bits","joint"}[p]
            <<"\",\"tau\":"<<t<<",\"ns\":"<<a.s.size()<<",\"nq\":"<<a.q.size()<<",\"active\":"<<active
            <<",\"independent_scans\":"<<nscan<<",\"errors\":"<<errors<<",\"sorted_input_ms\":"<<prep
            <<",\"layout_ms\":"<<build[p]<<",\"payload_bytes\":"<<idx[p].bytes(Plan(p))
            <<",\"median_ms\":"<<med(timing[p])<<",\"times_ms\":";
        times(timing[p]); cout<<"}"<<endl;
    }
}

// Tight integer relative error on [a,b], evaluated without subtracting nearly equal roots.
static F err(I a,I b){
    if(b<=a+1) return 0;
    I c=I(sqrt(F(a)*b));
    if(Wide(c)*(c+1)<Wide(a)*b) ++c;
    F v=(sqrt(F(c))+sqrt(F(a)))*(sqrt(F(c))+sqrt(F(b)));
    return F(c-a)*(b-c)/(v*v);
}
struct Term {I t; F slope,jump;};
struct Scheme {
    vector<Term> terms;
    F worst=0;
    vector<I> boundaries;
    // e024: R_t = H_{t+1} + R_{t+1} on the integer lattice. Combine
    // neighbouring hinges AFTER quantization, keeping the original integer sum.
    void pack(){
        vector<Term> out;
        auto quant=[](F a){return round(a*Index::scale)/Index::scale;};
        for(size_t i=0;i<terms.size();++i){
            auto x=terms[i];
            check(x.jump==0,"packing requires a hinge-only input");
            if(i+1<terms.size() && terms[i+1].t==x.t+1){
                auto y=terms[++i];
                check(y.jump==0,"packing a jump");
                out.push_back({y.t,quant(x.slope)+quant(y.slope),quant(x.slope)});
            } else out.push_back(x);
        }
        terms.swap(out);
    }
    // Greedy feasibility certificate. A block includes both of its integer endpoints.
    void discrete(I H,F eps){
        F prev_m=0,prev_d=0;
        for(I a=1;a<=H;){
            I lo=a,hi=H;
            while(lo<hi){
                I b=lo+(hi-lo+1)/2;
                if(err(a,b)<=eps) lo=b; else hi=b-1;
            }
            I b=lo;
            F e=err(a,b), m=(1+e)/(sqrt(F(a))+sqrt(F(b))), d=m*sqrt(F(a)*b);
            worst=max(worst,e);
            terms.push_back({a,m-prev_m,(m-prev_m)*a+d-prev_d});
            boundaries.push_back(b); prev_m=m; prev_d=d; a=b+1;
        }
    }
    // Rounded geometric knots as in the existing spline, calibrated for the integer grid.
    bool geom(I H,int J,F eps){
        vector<I> k{0,1};
        for(int j=1;j<J;++j){
            I c=max(k.back()+1,I(llround(exp(log(F(H))*j/(J-1)))));
            k.push_back(min(H,c));
            worst=max(worst,err(k[k.size()-2],k.back()));
            if(c>=H) break;
        }
        if(worst>eps) return false;
        F prev=0;
        for(size_t j=1;j<k.size();++j){
            F m=(1+worst)/(sqrt(F(k[j-1]))+sqrt(F(k[j])));
            terms.push_back({k[j-1],m-prev,0}); prev=m;
        }
        boundaries=k;
        return true;
    }
    // Stronger, jump-free baseline. Reuse each right knot as the next left knot.
    void continuous(I H,F eps){
        vector<I> k{0,1};
        while(k.back()<H){
            I a=k.back(),lo=a+1,hi=H;
            while(lo<hi){
                I b=lo+(hi-lo+1)/2;
                if(err(a,b)<=eps) lo=b; else hi=b-1;
            }
            worst=max(worst,err(a,lo)); k.push_back(lo);
        }
        F prev=0;
        for(size_t j=1;j<k.size();++j){
            F m=(1+worst)/(sqrt(F(k[j-1]))+sqrt(F(k[j])));
            terms.push_back({k[j-1],m-prev,0});prev=m;
        }
        boundaries=k;
    }
    F scalar(I l) const{
        F z=0;
        for(auto x:terms) if(l>=x.t) z+=x.slope*(l-x.t)+x.jump;
        return z;
    }
};
static Scheme select_scheme(I H,F eps,bool pure){
    if(!pure){Scheme g;g.discrete(H,eps);return g;}
    for(int j=2;j<=512;++j) {Scheme z;if(z.geom(H,j,eps)) return z;}
    throw runtime_error("geometric budget limit");
}
// Independent enumeration. Prefix maxima in the binary hierarchy only skip disjoint runs.
struct Oracle {
    vector<Row> a;
    vector<I> ymax;
    size_t blocks=1;
    explicit Oracle(const vector<Row>& s):a(s){
        sort(a.begin(),a.end(),[](const Row& u,const Row& v){return u.x<v.x;});
        while(blocks*32<a.size()) blocks*=2;
        ymax.assign(2*blocks,INT64_MIN);
        for(size_t i=0;i<a.size();++i) ymax[blocks+i/32]=max(ymax[blocks+i/32],a[i].y);
        for(size_t j=blocks-1;j>0;--j) ymax[j]=max(ymax[2*j],ymax[2*j+1]);
    }
    F visit(Query q,size_t j,size_t lo,size_t hi) const{
        if(lo>=a.size() || a[lo].x>=q.b || ymax[j]<=q.a) return 0;
        if(j<blocks){
            size_t mid=(lo+hi)/2;
            return visit(q,2*j,lo,mid)+visit(q,2*j+1,mid,hi);
        }
        F sum=0;
        for(size_t i=lo;i<min(hi,a.size());++i){
            I l=min(q.b,a[i].y)-max(q.a,a[i].x);
            if(l>0) sum+=sqrt(F(l))*a[i].w;
        }
        return sum;
    }
};
template<Plan P> struct Score {
    Scheme z;
    vector<Index> nodes;
    vector<F> result;
    size_t bytes=0; double build=0;
    vector<double> ts;
    vector<Wide> exact;
    bool packed=false;
    void prepare(const Data& a,F eps,bool collapse=false,bool record=false){
        packed=collapse;
        if(record) exact.resize(a.q.size());
        auto start=Clock::now();
        if constexpr(P==CHORD_FIXED) z.continuous(a.H,eps);
        else z=select_scheme(a.H,eps,P==PURE || P==GEO_FIXED);
        if(packed) z.pack();
        nodes.resize(z.terms.size());
        if constexpr(P==COMPILED || P==GEO_FIXED || P==CHORD_FIXED){
            // 2^56 scale, <=2^30 total weight, <=2^33 shifted coordinates,
            // |slope|<=2, |jump|<=2^18: all intermediate integers fit signed 128.
            Wide total=0;
            for(auto v:a.s){check(v.w>0 && v.x>=0 && v.y<(I(1)<<33),"coordinate range");total+=v.w;}
            check(total<(I(1)<<30),"weight range");
            for(auto q:a.q) check(q.a>-(I(1)<<33) && q.b<(I(1)<<33),"probe range");
            for(auto u:z.terms) check(abs(u.slope)<=2 && abs(u.jump)<(1<<18),"coefficient range");
        }
        #pragma omp parallel for schedule(dynamic,1)
        for(size_t i=0;i<nodes.size();++i){
            I t=z.terms[i].t;
            Ends e(a.s,t);
            nodes[i].build(e,t,z.terms[i].jump!=0 && packed ? COMPILED : P);
            if constexpr(P==COMPILED || P==GEO_FIXED || P==CHORD_FIXED) nodes[i].compile(z.terms[i].slope,z.terms[i].jump);
        }
        build=elapsed(start);
        for(auto& n:nodes) bytes+=n.bytes(P);
        result.resize(a.q.size());
    }
    void run(const vector<Query>& qs,int rep){
        auto start=Clock::now();
        #pragma omp parallel for schedule(static)
        for(size_t j=0;j<qs.size();++j){
            Query q=qs[j]; F s=0; Wide total=0;
            for(size_t i=0;i<nodes.size();++i){
                auto u=z.terms[i];
                if(q.b-q.a<u.t) break;
                if constexpr(P==COMPILED || P==GEO_FIXED || P==CHORD_FIXED) total+=nodes[i].score(q);
                else {
                    Answer v=nodes[i].get<P>(q);
                    s+=u.slope*F(v.excess)+u.jump*v.count;
                }
            }
            if(!exact.empty()) exact[j]=total;
            result[j]=(P==COMPILED || P==GEO_FIXED || P==CHORD_FIXED)?F(total)/Index::scale:s;
        }
        if(rep>=0) ts.push_back(elapsed(start));
    }
    void report(const vector<F>& ref,const string& name,F eps,I H){
        size_t n=0; F mx=0,sum=0;
        for(size_t j=0;j<ref.size();++j){
            check(isfinite(result[j]) && isfinite(ref[j]),"nonfinite");
            if(!ref[j]){check(result[j]==0,"false positive");continue;}
            F e=abs(result[j]/ref[j]-1);mx=max(mx,e); sum+=e; ++n;
        }
        check(n && mx<=z.worst+1e-10L && z.worst<=eps,"certificate violated");
        cout<<"{\"dataset\":\""<<name<<"\",\"arm\":\""<<(P==CHORD_FIXED?(packed?"chord_packed":"chord_compiled"):P==GEO_FIXED?(packed?"geometric_packed":"geometric_compiled"):P==PURE?"geometric_timeline":P==COMPILED?"integer_compiled":"integer_joint")
            <<"\",\"target\":"<<eps<<",\"H\":"<<H<<",\"groups\":"<<nodes.size()<<",\"bound\":"<<z.worst
            <<",\"nq\":"<<ref.size()<<",\"active\":"<<n<<",\"max_error\":"<<mx<<",\"mean_error\":"<<sum/n
            <<",\"build_ms\":"<<build<<",\"payload_bytes\":"<<bytes<<",\"median_ms\":"<<med(ts)<<",\"times_ms\":";
        times(ts);cout<<",\"boundaries\":[";
        for(size_t j=0;j<z.boundaries.size();++j) cout<<(j?",":"")<<z.boundaries[j];
        cout<<"]}"<<endl;
    }
};
static void packed_scores(const Data& a,const string& name){
    vector<F> refs(a.q.size());
    for(F eps:{0.01L,0.001L}){
        Score<GEO_FIXED> g,gp;
        Score<CHORD_FIXED> h,hp;
        Score<COMPILED> c;
        g.prepare(a,eps,false,true);gp.prepare(a,eps,true,true);
        h.prepare(a,eps,false,true);hp.prepare(a,eps,true,true);
        c.prepare(a,eps,false,true);
        // Equal output work, one warmup and five complete rotations.
        for(int rep=-1;rep<25;++rep){
            for(int i=0;i<5;++i) switch((rep+5+i)%5){
                case 0:g.run(a.q,rep);break;
                case 1:hp.run(a.q,rep);break;
                case 2:c.run(a.q,rep);break;
                case 3:gp.run(a.q,rep);break;
                default:h.run(a.q,rep);
            }
            check(g.exact==gp.exact && h.exact==hp.exact,"packed accumulator mismatch");
        }
        if(eps==0.01L){
            Oracle o(a.s);
            #pragma omp parallel for schedule(dynamic,64)
            for(size_t j=0;j<refs.size();++j) refs[j]=o.visit(a.q[j],1,0,o.blocks*32);
        }
        cerr<<"PASS packed parity "<<name<<" target="<<eps<<" qids="<<a.q.size()<<" rounds=26"<<endl;
        g.report(refs,name,eps,a.H);gp.report(refs,name,eps,a.H);
        h.report(refs,name,eps,a.H);hp.report(refs,name,eps,a.H);
        c.report(refs,name,eps,a.H);
    }
}
static void scores(const Data& a,const string& name,bool matched){
    vector<F> refs(a.q.size());
    for(F eps:{0.01L,0.001L}){
        Score<JOINT> d; Score<PURE> g; Score<COMPILED> c; Score<GEO_FIXED> gf; Score<CHORD_FIXED> h;
        if(matched) {gf.prepare(a,eps);h.prepare(a,eps);}
        d.prepare(a,eps);g.prepare(a,eps);c.prepare(a,eps);
        int arms=matched?5:3;
        for(int rep=-1;rep<arms*3;++rep){
            for(int i=0;i<arms;++i) switch((rep+arms+i)%arms){
                case 0:g.run(a.q,rep);break;
                case 1:d.run(a.q,rep);break;
                case 2:c.run(a.q,rep);break;
                case 3:gf.run(a.q,rep);break;
                default:h.run(a.q,rep);
            }
            if(matched) for(size_t j=0;j<a.q.size();++j)
                check(abs(gf.result[j]-g.result[j])<=1e-10L*abs(g.result[j]),"geometric compiled mismatch");
            for(size_t j=0;j<a.q.size();++j)
                check(abs(c.result[j]-d.result[j])<=1e-10L*abs(d.result[j]),"compiled mismatch");
        }
        if(eps==0.01L){
            Oracle o(a.s);
            #pragma omp parallel for schedule(dynamic,64)
            for(size_t j=0;j<refs.size();++j) refs[j]=o.visit(a.q[j],1,0,o.blocks*32);
        }
        if(matched){gf.report(refs,name,eps,a.H);h.report(refs,name,eps,a.H);}
        g.report(refs,name,eps,a.H); d.report(refs,name,eps,a.H); c.report(refs,name,eps,a.H);
    }
}
static void self_test(){
    vector<Row> s{{0,4,1},{4,8,1},{4,8,-2},{4,8,2},{3,7,-1},{9,11,5},{10,14,3}};
    int n=0;
    for(I t=0;t<=6;++t){
        Ends e(s,t);Index j,u,l;
        j.build(e,t,JOINT);u.build(e,t,SEPARATE);l.build(e,t,TL_BITS);
        for(I a=-2;a<15;++a) for(I b=a+1;b<=17;++b){
            Query q{a,b};Answer r=direct(s,q,t);
            check(r==j.get<JOINT>(q) && r==u.get<SEPARATE>(q) && r==l.get<TL_BITS>(q),"endpoint parity");++n;
        }
    }
    for(I t=1;t<=5;++t){
        Index v; v.build(Ends(s,t),t,COMPILED);v.compile(-0.5L,0.75L);
        for(I a=-2;a<15;++a) for(I b=a+t;b<=20;++b){
            auto ans=direct(s,{a,b},t);
            check(v.score({a,b})==(-2*ans.excess+3*ans.count)*(Index::scale/4),"jump compilation");
        }
    }
    Index geom; geom.build(Ends(s,0),0,GEO_FIXED); geom.compile(0.5L,0);
    check(geom.score({-1,12})==direct(s,{-1,12},0).excess*(Index::scale/2),"geometric fixed");
    Scheme h; h.continuous(1000,0.001L);
    for(I i=1;i<=1000;++i) check(abs(h.scalar(i)/sqrt(F(i))-1)<=0.001L+1e-16L,"continuous chord bound");
    auto compressed=h; compressed.pack();
    check(compressed.terms.size()<h.terms.size(),"uncompressed test");
    for(I x=1;x<=1000;++x)
        check(abs(compressed.scalar(x)-h.scalar(x))<1e-12L,"packed value mismatch");
    bool refused=false;
    try {compressed.pack();} catch(const runtime_error&){refused=true;}
    check(refused,"double packing must reject nonzero jumps");
    Index dropped;dropped.build(Ends({{0,4,1},{4,8,1}},0),0,PURE);
    check(dropped.d.z.size()==2 && direct({{0,4,1},{4,8,1}},{0,8},0).count!=1,"net-only sham accepted");
    Index wrong;wrong.build(Ends({{0,4,1}},5),4,JOINT);
    check(!(wrong.get<JOINT>({0,4})==direct({{0,4,1}},{0,4},4)),"strict sham accepted");
    for(I h:{2,3,15,167,10000}) for(bool pure:{false,true}) {
        auto z=select_scheme(h,.01L,pure);
        for(I x=1;x<=h;++x) check(abs(z.scalar(x)/sqrt(F(x))-1)<=z.worst+1e-13L,"scalar certificate");
    }
    cerr<<"PASS self-test "<<n<<" joint probes and two negative controls"<<endl;
}
int main(int argc,char** argv){
    try{
        self_test();
        if(argc==2 && string(argv[1])=="--self-test") return 0;
        bool matched=false, smoke=false, packed=false;
        check(argc>=2,"CANON_DIR [--smoke] [--matched|--packed]");
        for(int i=2;i<argc;++i){
            if(string(argv[i])=="--matched") matched=true;
            else if(string(argv[i])=="--packed") packed=matched=true;
            else if(string(argv[i])=="--smoke") smoke=true;
            else throw runtime_error("bad flag");
        }
        omp_set_dynamic(0);omp_set_num_threads(16);
        cout<<setprecision(14);
        for(string name:{"unique","cb_global","books_20k","tpch_global"}){
            if(matched && (name=="unique" || name=="tpch_global")) continue;
            Data a;
            a.init(name=="unique"?name:string(argv[1])+"/"+name+".bin",smoke,name=="tpch_global"?100:1);
            if(!matched) pairs(a,0,name);
            if(!matched) pairs(a,name=="unique"?128:name=="cb_global"?1800:name=="books_20k"?1:864000,name);
            if(packed) packed_scores(a,name);
            else if(name=="cb_global" || name=="books_20k") scores(a,name,matched);
        }
        return 0;
    } catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}
}
