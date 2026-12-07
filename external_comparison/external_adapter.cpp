// Adapter for Gründler et al.'s pinned residual_kernel.cpp (MIT).
// external_adapter.py --prepare applies the documented coefficient/jet changes.
#define main upstream_residual_entry_point
#include "external_upstream.inc"
#undef main

#include <iomanip>

namespace {
using Clock = std::chrono::steady_clock;

struct Strip {
    Q x0, x1, t0, slope, conductivity;
};

I interval(Q const& lo, Q const& hi) {
    I result;
    mpfr_set_q(result.l, lo.get_mpq_t(), MPFR_RNDD);
    mpfr_set_q(result.h, hi.get_mpq_t(), MPFR_RNDU);
    result.check();
    return result;
}

I boundary_range(Q const& lo, Q const& hi) {
    Q left = lo * (1-lo), right = hi * (1-hi);
    Q top = (2*lo <= 1 && 2*hi >= 1) ? Q(1,4) : std::max(left, right);
    return interval(std::min(left, right), top);
}

I integrand(Network const& model, Strip const& strip, bool reciprocal,
            Q const& xl, Q const& xh, Q const& yl, Q const& yh) {
    Q tl = strip.t0 + strip.slope*(xl-strip.x0);
    Q th = strip.t0 + strip.slope*(xh-strip.x0);
    Jet n = model.eval(interval(tl,th), interval(yl,yh));
    I bt = boundary_range(tl,th), by = boundary_range(yl,yh);
    I dt = interval(1-2*th,1-2*tl), dy = interval(1-2*yh,1-2*yl);
    I v = bt*by*n[0];
    I vx = I(strip.slope)*by*(dt*n[0] + bt*n[1]);
    I vy = bt*(dy*n[0] + by*n[2]);
    I forcing = reciprocal ? interval(1/(1+xh+yh),1/(1+xl+yl)) : I(1);
    I value = I(strip.conductivity)*(sq(vx)+sq(vy)) - I(2)*forcing*v;
    value.check();
    return value;
}

// Upstream Cell stores certified ranges and area-weighted endpoints. Storing
// physical bounds as rationals also supports non-dyadic strip boundaries.
struct Leaf {
    Cell bounds;
    unsigned side;
    Q xl,xh,yl,yh;
};
struct ByGap {
    bool operator()(Leaf const& a, Leaf const& b) const {
        return Order{}(a.bounds,b.bounds);
    }
};

class Integral {
public:
    Integral(Network const& model, std::array<Strip,2> const& strips, bool reciprocal)
        : model_(model), strips_(strips), reciprocal_(reciprocal) {
        for (unsigned side=0; side<strips_.size(); ++side) {
            auto const& strip = strips_[side];
            Leaf root = box(side,0,strip.x0,strip.x1,0,1,nullptr);
            lo += root.bounds.lo;
            hi += root.bounds.hi;
            leaves_.push(std::move(root));
        }
    }
    Q lo = 0, hi = 0;
    unsigned long calls = 0;
    std::size_t cells() const { return leaves_.size(); }

    void refine() {
        Leaf parent = leaves_.top();
        leaves_.pop();
        Q xm=(parent.xl+parent.xh)/2, ym=(parent.yl+parent.yh)/2;
        std::array<Q,3> xs{parent.xl,xm,parent.xh}, ys{parent.yl,ym,parent.yh};
        Q cl=0,ch=0;
        for (unsigned i=0;i<2;++i) for (unsigned j=0;j<2;++j) {
            Leaf child = box(parent.side,parent.bounds.d+1,xs[i],xs[i+1],ys[j],ys[j+1],&parent.bounds);
            cl += child.bounds.lo;
            ch += child.bounds.hi;
            leaves_.push(std::move(child));
        }
        if (cl < parent.bounds.lo || ch > parent.bounds.hi)
            throw std::runtime_error("child enclosures fail nesting");
        lo += cl-parent.bounds.lo;
        hi += ch-parent.bounds.hi;
    }

private:
    Network const& model_;
    std::array<Strip,2> const& strips_;
    bool reciprocal_;
    std::priority_queue<Leaf,std::vector<Leaf>,ByGap> leaves_;

    Leaf box(unsigned side,unsigned depth,Q const& xl,Q const& xh,Q const& yl,Q const& yh,
             Cell const* parent) {
        I f=integrand(model_,strips_[side],reciprocal_,xl,xh,yl,yh);
        Q l=f.low(), h=f.high();
        if (parent) {
            l=std::max(l,parent->rl);
            h=std::min(h,parent->rh);
        }
        if (l>h) throw std::runtime_error("empty local range");
        Q area=(xh-xl)*(yh-yl);
        if (area<=0) throw std::runtime_error("nonpositive cell area");
        Cell bounds{depth,0,0,calls++,l,h,l*area,h*area};
        return {bounds,side,xl,xh,yl,yh};
    }
};

int run(int argc,char** argv) {
    if (argc==7 && std::string(argv[1])=="--jet") {
        Network model(argv[2]);
        Jet n=model.eval(interval(Q(argv[3]),Q(argv[4])),interval(Q(argv[5]),Q(argv[6])));
        for (unsigned i=0;i<3;++i) std::cout<<n[i].low()<<" "<<n[i].high()<<"\n";
        return 0;
    }
    if (argc<8) throw std::runtime_error("expected model alpha kappa coordinate load cap widths...");
    Network model(argv[1]);
    Q alpha(argv[2]), kappa(argv[3]);
    if (!(alpha>0 && alpha<1 && kappa>0)) throw std::runtime_error("invalid PDE");
    std::string coordinate=argv[4],load=argv[5];
    if (coordinate!="resistance" && coordinate!="physical") throw std::runtime_error("coordinate");
    if (load!="constant" && load!="reciprocal") throw std::runtime_error("load");
    unsigned long cap=std::stoul(argv[6]);
    if (cap<2) throw std::runtime_error("cap below materials count");
    std::vector<Q> targets;
    for (int i=7;i<argc;++i) {
        Q target(argv[i]);
        if (target<=0 || (!targets.empty() && target>=targets.back())) throw std::runtime_error("target order");
        targets.push_back(target);
    }
    Q resistance=alpha+(1-alpha)/kappa;
    Q first=1,second=1;
    if (coordinate=="resistance") { first=1/resistance; second=first/kappa; }
    std::array<Strip,2> strips{{{0,alpha,0,first,1},{alpha,1,alpha*first,second,kappa}}};
    std::cout << "ready" << std::endl;
    double seconds;
    if (!(std::cin>>seconds) || seconds<0) throw std::runtime_error("missing remaining seconds");
    auto start=Clock::now();
    auto elapsed=[&]() { return std::chrono::duration<double>(Clock::now()-start).count(); };
    Integral integral(model,strips,load=="reciprocal");
    std::size_t target_index=0;
    auto emit=[&](char const* status) {
        auto const& target=targets[target_index++];
        std::cout << "{\"target\":\"" << target << "\",\"lower\":\"" << integral.lo
                  << "\",\"upper\":\"" << integral.hi << "\",\"width\":\"" << Q(integral.hi-integral.lo)
                  << "\",\"status\":\"" << status
                  << "\",\"active_cells\":" << integral.cells() << ",\"cells\":" << integral.cells()
                  << ",\"box_evals\":" << integral.calls << ",\"point_evals\":0,\"kernel_seconds\":"
                  << std::setprecision(12) << elapsed() << "}" << std::endl;
    };
    while (target_index<targets.size()) {
        while (target_index<targets.size() && integral.hi-integral.lo<=targets[target_index]) emit("reached");
        if (target_index==targets.size()) break;
        bool cap_reached=cap-integral.cells()<3;
        if (cap_reached || elapsed()>=seconds) {
            while (target_index<targets.size()) emit(cap_reached ? "leaf_budget" : "time_budget");
            break;
        }
        integral.refine();
    }
    return 0;
}
} // namespace

int main(int argc,char** argv) {
    try { return run(argc,argv); }
    catch (std::exception const& e) { std::cerr << e.what() << std::endl; return 1; }
}
