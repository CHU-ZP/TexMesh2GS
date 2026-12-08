// Shared covariance-weighted splitting. Include inside a kernel namespace.
M2G_DEVICE bool cov_axes(const double* m,P& major,P& minor,double& lmax,double& lmin){
    double a=m[3],b=m[4],d=m[5],gap=hypot(a-d,2.*b);
    if(!isfinite(gap)||gap<=1e-12*fmax(a+d,1e-300)||fabs(a-d)<=1e-12*gap)return false;
    lmax=.5*(a+d+gap);lmin=.5*(a+d-gap);
    major=a>d?P{lmax-d,b}:P{b,lmax-a};
    double n=hypot(major.x,major.y);if(!(n>0.))return false;
    major.x/=n;major.y/=n;minor={-major.y,major.x};
    return isfinite(lmax)&&isfinite(lmin)&&lmax>0.;
}
M2G_DEVICE double aspect_m(const double* m){
    double a=m[3],b=m[4],d=m[5],gap=hypot(a-d,2.*b);
    double hi=fmax(.5*(a+d+gap),1e-300),lo=fmax(.5*(a+d-gap),fmax(hi*1e-16,1e-300));
    return sqrt(hi/lo);
}
M2G_DEVICE double importance(P e,double lam,const double* J,const double* S){
    double u=J[0]*e.x+J[1]*e.y,v=J[2]*e.x+J[3]*e.y;
    return fmax(lam,0.)*fmax(S[4]*u*u+2.*S[5]*u*v+S[6]*v*v,0.);
}
M2G_DEVICE bool cut_local(const Leaf& in,P dir,double min_child,Leaf& left,Leaf& right){
    const Node& p=in.node;
    if((fabs(dir.x)>=fabs(dir.y)?dir.x:dir.y)<0.){dir.x=-dir.x;dir.y=-dir.y;}
    double lo=dot(p.p[0],dir),hi=lo;
    for(int k=1;k<p.n;++k){double x=dot(p.p[k],dir);lo=fmin(lo,x);hi=fmax(hi,x);}
    double cut=(lo+hi)*.5;
    if(!clip(p,dir,cut,left.node)||!clip(p,{-dir.x,-dir.y},-cut,right.node))return false;
    if(fmin(area(left.node),area(right.node))<min_child*in.m[0])return false;
    if(!moments(left.node,left.m)||!moments(right.node,right.m))return false;
    if(fabs(left.m[0]+right.m[0]-in.m[0])>1e-9*in.m[0])return false;
    right.node.key=p.key|(uint64_t(1)<<(63-p.depth));
    return true;
}
M2G_DEVICE void split_one(const Leaf& p,const double* mappings,const double* stats,
        bool is_texture,double min_child,double guard,Leaf* dst,int& status,int& guards,int& directions){
    status=0;guards=0;directions=0;
    P major,minor;double hi,lo;
    if(p.node.depth>=62||!cov_axes(p.m,major,minor,hi,lo)){status=1;return;}
    bool choose_minor=false;
    if(is_texture){
        double ar=aspect_m(p.m);
        if(fabs(ar-guard)<=1e-10*guard){status=2;return;}
        if(ar>guard)guards=1;
        else{
            double a=importance(major,hi,mappings,stats);
            double b=importance(minor,lo,mappings,stats);
            if(!isfinite(a)||!isfinite(b)||fabs(a-b)<=1e-10*fmax(fmax(a,b),1e-300)){status=3;return;}
            choose_minor=b>a;
        }
    }
    Leaf l,r;
    if(choose_minor){
        ++directions;
        bool ok=cut_local(p,minor,min_child,l,r);
        if(ok){
            double ar=fmax(aspect_m(l.m),aspect_m(r.m));
            if(fabs(ar-guard)<=1e-10*guard){status=2;return;}
            if(ar<=guard){dst[0]=l;dst[1]=r;return;}
        }
        guards=1;
    }
    ++directions;
    if(!cut_local(p,major,min_child,l,r)){status=4;return;}
    dst[0]=l;dst[1]=r;
}
