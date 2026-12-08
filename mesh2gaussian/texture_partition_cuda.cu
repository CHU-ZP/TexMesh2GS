#include "kernel_execution.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <string>
#include <limits>

namespace {
constexpr int V=16;
struct P{double x,y;};
struct Node { int root,n,depth,pad; uint64_t key; P p[V]; };
struct Leaf { Node node; double m[6]; };
static_assert(sizeof(Node)==280 && sizeof(Leaf)==328,"layout");
thread_local std::string last_error;
#ifndef M2G_CPU
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Dev{
    T* p=nullptr;size_t cap=0;
    ~Dev(){if(p)cudaFree(p);}
    void reserve(size_t n){if(n<=cap)return; if(p)ck(cudaFree(p));p=nullptr;cap=0;if(n){ck(cudaMalloc((void**)&p,n*sizeof(T)));cap=n;}}
    void put(const T* a,size_t n){reserve(n);if(n)ck(cudaMemcpy(p,a,n*sizeof(T),cudaMemcpyHostToDevice));}
    void get(T* a,size_t n){if(n)ck(cudaMemcpy(a,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
#endif
M2G_DEVICE inline P sub(P a,P b){return {a.x-b.x,a.y-b.y};}
M2G_DEVICE inline double cross(P a,P b){return a.x*b.y-a.y*b.x;}
M2G_DEVICE inline double dot(P a,P b){return a.x*b.x+a.y*b.y;}
M2G_DEVICE double area(const Node& p){
    if(p.n<3)return 0.;
    double s=0.;for(int i=0;i<p.n;++i)s+=cross(sub(p.p[i],p.p[0]),sub(p.p[(i+1)%p.n],p.p[0]));
    return .5*fabs(s);
}
M2G_DEVICE bool moments(const Node& p,double* out){
    if(p.n<3)return false;
    double mass=0.,mx=0.,my=0.;
    for(int i=1;i+1<p.n;++i){
        double a=.5*fabs(cross(sub(p.p[i],p.p[0]),sub(p.p[i+1],p.p[0])));
        double x=(p.p[0].x+p.p[i].x+p.p[i+1].x)/3.,y=(p.p[0].y+p.p[i].y+p.p[i+1].y)/3.;
        mass+=a;mx+=a*x;my+=a*y;
    }
    if(!(mass>0.)||!isfinite(mass))return false;
    mx/=mass;my/=mass;
    double xx=0.,xy=0.,yy=0.;
    for(int i=1;i+1<p.n;++i){
        P v[3]={p.p[0],p.p[i],p.p[i+1]};
        double a=.5*fabs(cross(sub(v[1],v[0]),sub(v[2],v[0])));
        double x=(v[0].x+v[1].x+v[2].x)/3.,y=(v[0].y+v[1].y+v[2].y)/3.;
        double gx=0.,gy=0.,gz=0.;
        for(int j=0;j<3;++j){double u=v[j].x-x,w=v[j].y-y;gx+=u*u;gy+=u*w;gz+=w*w;}
        xx+=a*(gx/12.+(x-mx)*(x-mx));xy+=a*(gy/12.+(x-mx)*(y-my));yy+=a*(gz/12.+(y-my)*(y-my));
    }
    out[0]=mass;out[1]=mx;out[2]=my;out[3]=xx/mass;out[4]=xy/mass;out[5]=yy/mass;
    for(int i=0;i<6;++i)if(!isfinite(out[i]))return false;
    return true;
}
M2G_DEVICE bool clip(const Node& p,P d,double cut,Node& out){
    out.root=p.root;out.depth=p.depth+1;out.key=p.key;out.pad=0;out.n=0;
    for(int i=0;i<p.n;++i){
        P a=p.p[i],b=p.p[(i+1)%p.n];double u=dot(a,d)-cut,v=dot(b,d)-cut;
        if(u<=0.){if(out.n>=V)return false;out.p[out.n++]=a;}
        if((u<0.&&v>0.)||(v<0.&&u>0.)){
            if(out.n>=V)return false;
            double z=u/(u-v);out.p[out.n++]={a.x+(b.x-a.x)*z,a.y+(b.y-a.y)*z};
        }
    }
    for(int k=out.n;k<V;++k)out.p[k]={0.,0.};
    return out.n>=3;
}
#ifndef M2G_CPU
M2G_KERNEL void wave(M2G_INDEX_ARG(i) const Node* in,int n,Node* next,Leaf* leaves,int* counters,
                     const double* limits,const uint8_t* textured,int* status,int* stats,
                     double area_limit,double scene2,double gw,double tw,double threshold,double min_child){
    M2G_INDEX(i,n);
    Node p=in[i];int root=p.root;if(status[root])return;
    double m[6];if(!moments(p,m)){atomicExch(status+root,1);return;}
    double a=m[3],b=m[4],d=m[5],gap=hypot(a-d,2.*b),extent=6.*(a+d+gap),cap=limits[root];
    // Near hard threshold / ambiguous eigenvector fall back to original CPU tree.
    if(!isfinite(extent)||fabs(extent-cap)<=1e-11*cap){atomicExch(status+root,2);return;}
    if(extent<=cap){
        int j=atomicAdd(counters+1,1);leaves[j].node=p;for(int k=0;k<6;++k)leaves[j].m[k]=m[k];return;
    }
    if(p.depth>=62||gap<=1e-12*fmax(a+d,1e-300)||fabs(a-d)<=1e-12*gap){
        atomicExch(status+root,3);return;
    }
    double lam=.5*(a+d+gap);
    P dir=a>d?P{lam-d,b}:P{b,lam-a};double norm=hypot(dir.x,dir.y);
    if(!(norm>0.)){atomicExch(status+root,3);return;}
    dir.x/=norm;dir.y/=norm;
    if((fabs(dir.x)>=fabs(dir.y)?dir.x:dir.y)<0.){dir.x=-dir.x;dir.y=-dir.y;}
    double lo=dot(p.p[0],dir),hi=lo;
    for(int k=1;k<p.n;++k){double x=dot(p.p[k],dir);lo=fmin(lo,x);hi=fmax(hi,x);}
    double cut=(lo+hi)*.5;Node l,r;
    if(!clip(p,dir,cut,l)||!clip(p,{-dir.x,-dir.y},-cut,r)||fmin(area(l),area(r))<min_child*m[0]){
        atomicExch(status+root,4);return;
    }
    if(fabs(area(l)+area(r)-m[0])>1e-9*m[0]){atomicExch(status+root,5);return;}
    r.key=p.key|(uint64_t(1)<<(63-p.depth));
    int j=atomicAdd(counters,2);next[j]=l;next[j+1]=r;
    bool area_ex=m[0]>area_limit;
    double err=(m[0]/scene2)*(gw*(a+d)/scene2+tw*(textured[root]?.25:0.));
    atomicAdd(stats+root*2,area_ex?1:0);
    atomicAdd(stats+root*2+1,(!area_ex&&err<=threshold)?1:0);
}
#endif
M2G_DEVICE inline int wrap(int x,int n){int v=x%n;return v<0?v+n:v;}
M2G_DEVICE void lookup(const float* tex,int h,int w,double u,double v,double* out){
    u-=floor(u);v-=floor(v);double x=u*w-.5,y=(1.-v)*h-.5;int ix=(int)floor(x),iy=(int)floor(y);
    double fx=x-ix,fy=y-iy;int x0=wrap(ix,w),x1=wrap(ix+1,w),y0=wrap(iy,h),y1=wrap(iy+1,h);
    for(int k=0;k<3;++k)
        out[k]=(1.-fx)*(1.-fy)*tex[(y0*w+x0)*3+k]+fx*(1.-fy)*tex[(y0*w+x1)*3+k]+(1.-fx)*fy*tex[(y1*w+x0)*3+k]+fx*fy*tex[(y1*w+x1)*3+k];
}
M2G_KERNEL void color_kernel(M2G_INDEX_ARG(i) const Leaf* leaves,const double* mappings,int n,const float* tex,int h,int w,
                             const double* weights,double* colors){
    M2G_INDEX(i,n);
    const Node& p=leaves[i].node;const double* J=mappings+i*6;
    const double bary[7][3]={{1./3,1./3,1./3},{.059715871789770,.470142064105115,.470142064105115},
        {.470142064105115,.059715871789770,.470142064105115},{.470142064105115,.470142064105115,.059715871789770},
        {.797426985353087,.101286507323456,.101286507323456},{.101286507323456,.797426985353087,.101286507323456},
        {.101286507323456,.101286507323456,.797426985353087}};
    double mass=0.;for(int j=1;j+1<p.n;++j)mass+=.5*fabs(cross(sub(p.p[j],p.p[0]),sub(p.p[j+1],p.p[0])));
    double sums[3]={0.,0.,0.};
    for(int j=1;j+1<p.n;++j){
        P v[3]={p.p[0],p.p[j],p.p[j+1]};
        double a=.5*fabs(cross(sub(v[1],v[0]),sub(v[2],v[0])))/mass;
        double u[3],z[3];for(int k=0;k<3;++k){u[k]=(v[k].x*J[0]+v[k].y*J[1])+J[4];z[k]=(v[k].x*J[2]+v[k].y*J[3])+J[5];}
        for(int q=0;q<7;++q){
            double x=(bary[q][0]*u[0]+bary[q][1]*u[1])+bary[q][2]*u[2];
            double y=(bary[q][0]*z[0]+bary[q][1]*z[1])+bary[q][2]*z[2],rgb[3];
            lookup(tex,h,w,x,y,rgb);for(int k=0;k<3;++k)sums[k]+=(a*weights[q])*rgb[k];
        }
    }
    for(int k=0;k<3;++k)colors[3*i+k]=sums[k];
}
M2G_KERNEL void direct_color_kernel(M2G_INDEX_ARG(i) const double* uv,int n,const float* tex,int h,int w,const double* weights,double* colors){
 M2G_INDEX(i,n);
 const double* p=uv+size_t(i)*6;
 const double bary[7][3]={{1./3,1./3,1./3},{.059715871789770,.470142064105115,.470142064105115},
 {.470142064105115,.059715871789770,.470142064105115},{.470142064105115,.470142064105115,.059715871789770},
 {.797426985353087,.101286507323456,.101286507323456},{.101286507323456,.797426985353087,.101286507323456},
 {.101286507323456,.101286507323456,.797426985353087}};
 double sums[3]={0.,0.,0.};
 for(int q=0;q<7;++q){
  double u=(bary[q][0]*p[0]+bary[q][1]*p[2])+bary[q][2]*p[4];
  double v=(bary[q][0]*p[1]+bary[q][1]*p[3])+bary[q][2]*p[5],rgb[3];
  lookup(tex,h,w,u,v,rgb);
  for(int k=0;k<3;++k)sums[k]+=weights[q]*rgb[k];
 }
 for(int k=0;k<3;++k)colors[size_t(i)*3+k]=sums[k];
}
}
#ifndef M2G_CPU
extern "C" const char* m2g_cuda_error(){return last_error.c_str();}
extern "C" void m2g_cuda_free(void* p){std::free(p);}
extern "C" int m2g_cuda_geometry(const double* roots,const double* limits,const uint8_t* textured,int n,
                     double area_limit,double scene2,double gw,double tw,double threshold,double min_child,
                     void** result,int64_t* out_n,int* out_status,int* out_stats){
    *result=nullptr;*out_n=0;
    try{
        if(n<=0)return 0;
        std::vector<Node> init(n);
        for(int i=0;i<n;++i){init[i].root=i;init[i].n=3;for(int k=0;k<3;++k)init[i].p[k]={roots[i*6+k*2],roots[i*6+k*2+1]};}
        Dev<Node> a,b;Dev<Leaf> dl;Dev<double> lim;Dev<uint8_t> tex;Dev<int> status,stats,counters;
        a.put(init.data(),n);lim.put(limits,n);tex.put(textured,n);status.reserve(n);stats.reserve(n*2);counters.reserve(2);
        ck(cudaMemset(status.p,0,n*sizeof(int)));ck(cudaMemset(stats.p,0,n*2*sizeof(int)));
        std::vector<Leaf> host;Dev<Node>* cur=&a;Dev<Node>* next=&b;
        int active=n;
        while(active){
            if(active>std::numeric_limits<int>::max()/2)throw std::runtime_error("CUDA frontier capacity overflow");
            next->reserve(size_t(active)*2);dl.reserve(active);ck(cudaMemset(counters.p,0,2*sizeof(int)));
            wave<<<(active+127)/128,128>>>(cur->p,active,next->p,dl.p,counters.p,lim.p,tex.p,status.p,stats.p,
                                            area_limit,scene2,gw,tw,threshold,min_child);
            ck(cudaGetLastError());int count[2];counters.get(count,2);
            size_t start=host.size();host.resize(start+count[1]);if(count[1])dl.get(host.data()+start,count[1]);
            active=count[0];std::swap(cur,next);
        }
        status.get(out_status,n);stats.get(out_stats,n*2);
        *out_n=host.size();if(!host.empty()){
            *result=std::malloc(host.size()*sizeof(Leaf));if(!*result)throw std::bad_alloc();
            std::memcpy(*result,host.data(),host.size()*sizeof(Leaf));
        }
        return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" int m2g_cuda_colors(const void* leaves,const double* mapping,int n,const float* texture,int h,int w,const double* weights,double* out){
    try{
        if(n<=0)return 0;
        Dev<Leaf> l;Dev<double> j,wt,c;Dev<float> t;
        l.put((const Leaf*)leaves,n);j.put(mapping,size_t(n)*6);t.put(texture,size_t(h)*w*3);wt.put(weights,7);c.reserve(size_t(n)*3);
        color_kernel<<<(n+127)/128,128>>>(l.p,j.p,n,t.p,h,w,wt.p,c.p);
        ck(cudaGetLastError());c.get(out,size_t(n)*3);return 0;
    }catch(const std::exception& e){last_error=e.what();return -1;}
}

extern "C" int m2g_cuda_direct_colors(const double* uv,int n,const float* texture,int h,int w,const double* weights,double* out){
 try{
  if(n<=0)return 0;
  Dev<double> d,wt,c;Dev<float> t;
  d.put(uv,size_t(n)*6);t.put(texture,size_t(h)*w*3);wt.put(weights,7);c.reserve(size_t(n)*3);
  direct_color_kernel<<<(n+127)/128,128>>>(d.p,n,t.p,h,w,wt.p,c.p);
  ck(cudaGetLastError());c.get(out,size_t(n)*3);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}

#endif
// Covariance-weighted local texture cuts. Each input leaf produces exactly two
// ordered children or a status requiring the reference original-face CPU path.
namespace {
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
M2G_KERNEL void local_split_kernel(M2G_INDEX_ARG(i) const Leaf* src,const double* mappings,const double* stats,
        const uint8_t* is_texture,int n,double min_child,double guard,
        Leaf* dst,int* status,int* guards,int* directions){
    M2G_INDEX(i,n);
    const Leaf& p=src[i];
    status[i]=0;guards[i]=0;directions[i]=0;
    P major,minor;double hi,lo;
    if(p.node.depth>=62||!cov_axes(p.m,major,minor,hi,lo)){status[i]=1;return;}
    bool choose_minor=false;
    if(is_texture[i]){
        double ar=aspect_m(p.m);
        if(fabs(ar-guard)<=1e-10*guard){status[i]=2;return;}
        if(ar>guard)guards[i]=1;
        else{
            double a=importance(major,hi,mappings+6*i,stats+7*i);
            double b=importance(minor,lo,mappings+6*i,stats+7*i);
            if(!isfinite(a)||!isfinite(b)||fabs(a-b)<=1e-10*fmax(fmax(a,b),1e-300)){status[i]=3;return;}
            choose_minor=b>a;
        }
    }
    Leaf l,r;
    if(choose_minor){
        ++directions[i];
        bool ok=cut_local(p,minor,min_child,l,r);
        if(ok){
            double ar=fmax(aspect_m(l.m),aspect_m(r.m));
            if(fabs(ar-guard)<=1e-10*guard){status[i]=2;return;}
            if(ar<=guard){dst[2*i]=l;dst[2*i+1]=r;return;}
        }
        guards[i]=1;
    }
    ++directions[i];
    if(!cut_local(p,major,min_child,l,r)){status[i]=4;return;}
    dst[2*i]=l;dst[2*i+1]=r;
}
}
#ifndef M2G_CPU
extern "C" int m2g_cuda_local_split(const void* src,const double* mappings,const double* stats,
        const uint8_t* is_texture,int n,double min_child,double guard,
        void* dst,int* status,int* guards,int* directions){
    try{
        Dev<Leaf> in,out;Dev<double> jm,st;Dev<uint8_t> mode;Dev<int> rc,g,d;
        in.put((const Leaf*)src,n);jm.put(mappings,size_t(n)*6);st.put(stats,size_t(n)*7);mode.put(is_texture,n);
        out.reserve(size_t(n)*2);rc.reserve(n);g.reserve(n);d.reserve(n);
        if(n)local_split_kernel<<<(n+127)/128,128>>>(in.p,jm.p,st.p,mode.p,n,min_child,guard,out.p,rc.p,g.p,d.p);
        ck(cudaGetLastError());out.get((Leaf*)dst,size_t(n)*2);rc.get(status,n);g.get(guards,n);d.get(directions,n);
        return 0;
    }catch(const std::exception& e){last_error=e.what();return 1;}
}
#else

extern "C" const char* m2g_cuda_error(){return last_error.c_str();}
extern "C" int m2g_cuda_local_split(const void* src,const double* mappings,const double* stats,
        const uint8_t* is_texture,int n,double min_child,double guard,
        void* dst,int* status,int* guards,int* directions){
    m2g_cpu_rows(n,[&](int i){local_split_kernel(i,(const Leaf*)src,mappings,stats,is_texture,n,min_child,guard,(Leaf*)dst,status,guards,directions);});
    return 0;
}
extern "C" int m2g_cuda_direct_colors(const double* uv,int n,const float* texture,int h,int w,const double* weights,double* out){
    m2g_cpu_rows(n,[&](int i){direct_color_kernel(i,uv,n,texture,h,w,weights,out);});
    return 0;
}
extern "C" int m2g_cuda_colors(const void* leaves,const double* mapping,int n,const float* texture,int h,int w,const double* weights,double* out){
    m2g_cpu_rows(n,[&](int i){color_kernel(i,(const Leaf*)leaves,mapping,n,texture,h,w,weights,out);});
    return 0;
}
#endif
