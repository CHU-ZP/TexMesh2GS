#include "kernel_execution.h"
#include <cstdint>
#include <cmath>
#include <memory>
#include <vector>
#include <stdexcept>
#include <string>
#include <limits>
namespace {
thread_local std::string last_error;
#ifndef M2G_CPU
void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Dev{
 T* p=nullptr;size_t cap=0;
 ~Dev(){if(p)cudaFree(p);}
 Dev()=default;Dev(const Dev&)=delete;Dev&operator=(const Dev&)=delete;
 void reserve(size_t n){if(n<=cap)return;if(p)ck(cudaFree(p));p=nullptr;cap=0;if(n){ck(cudaMalloc((void**)&p,n*sizeof(T)));cap=n;}}
 void put(const T*a,size_t n){reserve(n);if(n)ck(cudaMemcpy(p,a,n*sizeof(T),cudaMemcpyHostToDevice));}
 void get(T*a,size_t n){if(n)ck(cudaMemcpy(a,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
#endif
struct P3{double x,y,z;};
struct Frame{double local[6],basis[6],normal[3],area,mean[2],cov[4],alt[3];};
static_assert(sizeof(Frame)==200,"frame layout");
#ifndef M2G_CPU
struct Frames{Dev<double> triangles;Dev<Frame> data;int n;};
#else
struct Frames{std::vector<double> triangles;const Frame* data;int n;};
#endif
#ifndef M2G_CPU
__host__
#endif
M2G_DEVICE inline P3 sub(P3 a,P3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
M2G_DEVICE inline P3 cross(P3 a,P3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
#ifndef M2G_CPU
__host__
#endif
M2G_DEVICE inline double dot(P3 a,P3 b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
M2G_DEVICE inline double length(P3 a){return sqrt(dot(a,a));}
M2G_DEVICE inline P3 divide(P3 a,double d){return {a.x/d,a.y/d,a.z/d};}
#ifndef M2G_CPU
__host__
#endif
M2G_DEVICE inline P3 load3(const double*p){return {p[0],p[1],p[2]};}
M2G_KERNEL void frames_kernel(M2G_INDEX_ARG(i) const double* tri,int n,Frame* frames,int* status){
 M2G_INDEX(i,n);
 const double* t=tri+size_t(i)*9;P3 p[3]={load3(t),load3(t+3),load3(t+6)};
 P3 edges[3]={sub(p[1],p[0]),sub(p[2],p[1]),sub(p[0],p[2])};
 double q[3]={dot(edges[0],edges[0]),dot(edges[1],edges[1]),dot(edges[2],edges[2])};
 int k=0;for(int j=1;j<3;++j)if(q[j]>q[k])k=j;
 P3 z=cross(sub(p[1],p[0]),sub(p[2],p[0]));double twice=length(z);
 if(!(twice>0.)||!(q[k]>0.)||!isfinite(twice)){status[i]=1;return;}
 P3 first=divide(edges[k],sqrt(q[k])),normal=divide(z,twice);
 P3 second=cross(normal,first);double sn=length(second);
 if(!(sn>0.)){status[i]=1;return;}
 second=divide(second,sn);first=cross(second,normal);
 Frame f;
 f.basis[0]=first.x;f.basis[1]=second.x;f.basis[2]=first.y;f.basis[3]=second.y;f.basis[4]=first.z;f.basis[5]=second.z;
 f.normal[0]=normal.x;f.normal[1]=normal.y;f.normal[2]=normal.z;f.area=twice*.5;
 for(int j=0;j<3;++j){P3 v=sub(p[j],p[0]);f.local[2*j]=dot(v,first);f.local[2*j+1]=dot(v,second);}
 for(int j=0;j<2;++j)f.mean[j]=((f.local[j]+f.local[2+j])+f.local[4+j])/3.;
 double off[6];for(int j=0;j<6;++j)off[j]=f.local[j]-f.mean[j%2];
 for(int a=0;a<2;++a)for(int b=0;b<2;++b)f.cov[a*2+b]=((off[a]*off[b]+off[2+a]*off[2+b])+off[4+a]*off[4+b])/12.;
 f.alt[0]=twice/fmax(sqrt(q[1]),1e-300);f.alt[1]=twice/fmax(sqrt(q[2]),1e-300);f.alt[2]=twice/fmax(sqrt(q[0]),1e-300);
 frames[i]=f;status[i]=0;
}
// Symmetric positive-semidefinite 2x2 eigensystem adapted from LAPACK DLAEV2.
// See THIRD_PARTY_NOTICES for the LAPACK copyright and license.
M2G_DEVICE bool eig2(double a,double b,double d,double& minor,double& major,double& x,double& y){
 if(!isfinite(a)||!isfinite(b)||!isfinite(d))return false;
 if(b==0.){
  if(a>d){major=a;minor=d;x=1.;y=0.;}
  else{major=d;minor=a;x=0.;y=1.;}
  return major>0.;
 }
 double sm=a+d,df=a-d,adf=fabs(df),tb=b+b,ab=fabs(tb),rt;
 if(adf>ab){double q=ab/adf;rt=adf*sqrt(1.+q*q);}
 else if(adf<ab){double q=adf/ab;rt=ab*sqrt(1.+q*q);}
 else rt=ab*sqrt(2.);
 if(!(sm>0.)||!(rt>0.)||!isfinite(rt))return false;
 major=(sm+rt)*.5;
 double acmx=fabs(a)>fabs(d)?a:d,acmn=fabs(a)>fabs(d)?d:a;
 minor=(acmx/major)*acmn-(b/major)*b;
 if(!(major>0.)||!isfinite(minor))return false;
 if(rt<1e-11*major||fabs(df)<1e-12*rt||fabs(b)<1e-15*major)return false;
 double cs=df>=0?df+rt:df-rt,acs=fabs(cs);
 if(acs>ab){double ct=-tb/cs;y=1./sqrt(1.+ct*ct);x=ct*y;}
 else {double tn=-cs/tb;x=1./sqrt(1.+tn*tn);y=tn*x;}
 if(df>=0){double t=x;x=-y;y=t;}
 return true;
}
M2G_DEVICE bool quat(P3 a,P3 b,P3 n,double* q){
 const double R[3][3]={{a.x,b.x,n.x},{a.y,b.y,n.y},{a.z,b.z,n.z}};
 double tr=(R[0][0]+R[1][1])+R[2][2],score[4]={R[0][0],R[1][1],R[2][2],tr};
 int k=0;for(int i=1;i<4;++i)if(score[i]>score[k])k=i;
 for(int i=0;i<4;++i)if(i!=k&&fabs(score[k]-score[i])<1e-12)return false;
 double v[4];
 if(k==3){v[0]=R[2][1]-R[1][2];v[1]=R[0][2]-R[2][0];v[2]=R[1][0]-R[0][1];v[3]=1.+tr;}
 else{
  int j=(k+1)%3,l=(k+2)%3;
  v[k]=1.-tr+2.*R[k][k];v[j]=R[j][k]+R[k][j];v[l]=R[l][k]+R[k][l];v[3]=R[l][j]-R[j][l];
 }
 double s=sqrt(((v[0]*v[0]+v[1]*v[1])+v[2]*v[2])+v[3]*v[3]);
 if(!(s>0.))return false;
 q[0]=v[3]/s;q[1]=v[0]/s;q[2]=v[1]/s;q[3]=v[2]/s;
 return true;
}
M2G_DEVICE bool barycentric(const Frame& f,const double* center,double* b){
 double a=f.local[2]-f.local[0],c=f.local[4]-f.local[0],d=f.local[3]-f.local[1],e=f.local[5]-f.local[1];
 double r=center[0]-f.local[0],s=center[1]-f.local[1];
 if(fabs(d)>fabs(a)){double t=a;a=d;d=t;t=c;c=e;e=t;t=r;r=s;s=t;}
 if(a==0.)return false;
 double m=d*(1./a);e-=m*c;s-=m*r;
 if(e==0.)return false;
 b[2]=s/e;b[1]=(r-c*b[2])/a;b[0]=1.-(b[1]+b[2]);
 if(!isfinite(b[0])||!isfinite(b[1])||!isfinite(b[2])||fmin(b[0],fmin(b[1],b[2]))<-1e-5)return false;
 for(int j=0;j<3;++j)b[j]=fmax(0.,b[j]);
 double w=(b[0]+b[1])+b[2];if(!(w>0.))return false;
 for(int j=0;j<3;++j)b[j]/=w;return true;
}
M2G_DEVICE inline double srgb(double v){v=fmin(fmax(v,0.),1.);return v<=.0031308?v*12.92:1.055*pow(v,1./2.4)-.055;}
M2G_KERNEL void pack_kernel(M2G_INDEX_ARG(i) const double* tri,const Frame* frames,int nt,const int* faces,
 const double* centers,const double* cov,const double* colors,const double* areas,int count,
 double sigma,double opacity,float* rows,double* bary,uint8_t* boundary,uint8_t* frozen,int* status){
 M2G_INDEX(i,count);status[i]=1;
 int face=faces[i];if(face<0||face>=nt)return;
 const Frame& f=frames[face];const double* p=tri+size_t(face)*9;
 const double* c=cov+size_t(i)*4;double minor,major,x,y;
 if(!eig2(c[0],c[1],c[3],minor,major,x,y))return;
 // Extremely thin or near-degenerate leaves keep the reference CPU eigensystem.
 if(minor<1e-12*major){status[i]=2;return;}
 minor=fmax(minor,major*1e-16);
 double s0=sigma*sqrt(major),s1=sigma*sqrt(minor);
 if(!isfinite(s0)||!isfinite(s1)||!(s1>0.))return;
 if(fabs(s1-1e-6)<1e-16||fabs(s1-1e-4*s0)<1e-12*s1){status[i]=2;return;}
 P3 first={f.basis[0]*x+f.basis[1]*y,f.basis[2]*x+f.basis[3]*y,f.basis[4]*x+f.basis[5]*y};
 double l=length(first);if(!(l>0.))return;first=divide(first,l);
 P3 n=load3(f.normal),second=cross(n,first);l=length(second);if(!(l>0.))return;second=divide(second,l);
 double q[4];if(!quat(first,second,n,q)){status[i]=3;return;}
 double b[3];if(!barycentric(f,centers+size_t(i)*2,b)){status[i]=4;return;}
 double test=fmin(b[0]*f.alt[0],fmin(b[1]*f.alt[1],b[2]*f.alt[2]));
 double bound=1.5*sqrt(areas[i]);
 if(fabs(test-bound)<=1e-12*fmax(bound,1e-300)){status[i]=5;return;}
 bool fr=s1<1e-6||s1<1e-4*s0;double thickness=(fr?.02:1e-7)*s1;
 float* row=rows+size_t(i)*17;
 for(int j=0;j<3;++j){
  row[j]=float((b[0]*p[j]+b[1]*p[3+j])+b[2]*p[6+j]);
  row[3+j]=float(f.normal[j]);
  row[6+j]=float((fmin(fmax(srgb(colors[size_t(i)*3+j]),0.),1.)-.5)/.28209479177387814);
 }
 row[9]=float(log(opacity/(1.-opacity)));row[10]=float(log(s0));row[11]=float(log(s1));row[12]=float(log(thickness));
 for(int j=0;j<4;++j)row[13+j]=float(q[j]);
 for(int j=0;j<17;++j)if(!isfinite(row[j]))return;
 bary[size_t(i)*2]=b[0];bary[size_t(i)*2+1]=b[1];boundary[i]=test<bound;frozen[i]=fr;status[i]=0;
}
}
#ifndef M2G_CPU
M2G_API const char* m2g_pack_error(){return last_error.c_str();}
M2G_API void* m2g_frame_create(const double* triangles,int n,void* host_frames,int* host_status){
 try{
  if(n<1)throw std::runtime_error("No triangles");
  auto f=std::make_unique<Frames>();f->n=n;f->triangles.put(triangles,size_t(n)*9);f->data.reserve(n);
  Dev<int> status;status.reserve(n);
  frames_kernel<<<(n+127)/128,128>>>(f->triangles.p,n,f->data.p,status.p);ck(cudaGetLastError());
  f->data.get((Frame*)host_frames,n);status.get(host_status,n);return f.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
M2G_API void m2g_frame_destroy(void* ptr){delete (Frames*)ptr;}
M2G_API int m2g_pack_rows(void* ptr,const int* faces,const double* center,const double* cov,const double* colors,const double* areas,
 int count,double sigma,double opacity,float* rows,double* bary,uint8_t* boundary,uint8_t* frozen,int* status){
 try{
  if(count<=0)return 0;
  Frames* f=(Frames*)ptr;if(!f)throw std::runtime_error("Null CUDA frame cache");
  Dev<int> ids,st;Dev<double> c,cv,co,a,ba;Dev<float> r;Dev<uint8_t> bd,fr;
  ids.put(faces,count);c.put(center,size_t(count)*2);cv.put(cov,size_t(count)*4);co.put(colors,size_t(count)*3);a.put(areas,count);
  r.reserve(size_t(count)*17);ba.reserve(size_t(count)*2);bd.reserve(count);fr.reserve(count);st.reserve(count);
  pack_kernel<<<(count+127)/128,128>>>(f->triangles.p,f->data.p,f->n,ids.p,c.p,cv.p,co.p,a.p,count,sigma,opacity,r.p,ba.p,bd.p,fr.p,st.p);ck(cudaGetLastError());
  r.get(rows,size_t(count)*17);ba.get(bary,size_t(count)*2);bd.get(boundary,count);fr.get(frozen,count);st.get(status,count);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#else

M2G_API const char* m2g_pack_error(){return last_error.c_str();}
M2G_API void* m2g_frame_create(const double* triangles,int n,void* host_frames,int* host_status){
 try {
  if(n<1)throw std::runtime_error("No triangles");
  auto f=std::make_unique<Frames>();f->n=n;
  f->triangles.assign(triangles,triangles+size_t(n)*9);
  auto frames=(Frame*)host_frames;f->data=frames;
  m2g_cpu_rows(n,[&](int i){frames_kernel(i,f->triangles.data(),n,frames,host_status);});
  return f.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
M2G_API void m2g_frame_destroy(void* ptr){delete (Frames*)ptr;}
M2G_API int m2g_pack_rows(void* ptr,const int* faces,const double* center,const double* cov,const double* colors,const double* areas,
 int count,double sigma,double opacity,float* rows,double* bary,uint8_t* boundary,uint8_t* frozen,int* status){
 try {
  auto f=(Frames*)ptr;if(!f)throw std::runtime_error("Null CPU frame cache");
  m2g_cpu_rows(count,[&](int i){pack_kernel(i,f->triangles.data(),f->data,f->n,faces,center,cov,colors,areas,count,sigma,opacity,rows,bary,boundary,frozen,status);});
  return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#endif

// Adaptive surface sampling. Build disjoint patches from actual mesh edges,
// then evaluate each patch in parallel on the same device as the frame cache.
#include <algorithm>
#include <numeric>
namespace {
struct Edge {
    uint64_t key;
    int corner;
};
struct Pool {
    int representative;
    double area, cov[4];
};
struct Cell {
    double level, pos[3], normal[3];
    bool matches(const Cell& other) const {
        if (level != other.level) return false;
        for (int k=0; k<3; ++k)
            if (pos[k] != other.pos[k] || normal[k] != other.normal[k]) return false;
        return true;
    }
};
int leader(int i, int* parent) {
    while (i != parent[i]) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}
#ifndef M2G_CPU
__host__
#endif
M2G_DEVICE inline P3 centroid(const double* t) {
    return {(t[0]+t[3]+t[6])/3.,(t[1]+t[4]+t[7])/3.,(t[2]+t[5]+t[8])/3.};
}
M2G_KERNEL void pool_kernel(M2G_INDEX_ARG(i) const double* tri, const Frame* f,
                            const int* ids, const int* starts, int count, Pool* output) {
    M2G_INDEX(i,count);
    int lo=starts[i], hi=starts[i+1];
    double area=0.;
    P3 center{};
    for (int j=lo; j<hi; ++j) {
        int k=ids[j];
        const double w=f[k].area;
        P3 p=centroid(tri+9*k);
        center.x+=w*p.x; center.y+=w*p.y; center.z+=w*p.z;
        area+=w;
    }
    center=divide(center,area);
    double best=CUDART_INF;
    int rep=ids[lo];
    for (int j=lo; j<hi; ++j) {
        P3 d=sub(centroid(tri+9*ids[j]),center);
        double err=dot(d,d);
        if (err<best) {best=err; rep=ids[j];}
    }
    // Parallel axis theorem around a real source point. Keep barycentrics
    // on that triangle so the same metadata also works for SH relighting.
    const double* basis=f[rep].basis;
    P3 u={basis[0],basis[2],basis[4]},v={basis[1],basis[3],basis[5]};
    P3 origin=centroid(tri+9*rep);
    double xx=0.,xy=0.,yy=0.;
    for (int j=lo; j<hi; ++j) {
        int k=ids[j];
        const double* t=tri+9*k;
        P3 p=centroid(t), d=sub(p,origin);
        double x=dot(d,u), y=dot(d,v);
        double a=x*x,b=x*y,c=y*y;
        for (int l=0; l<3; ++l) {
            d=sub(load3(t+3*l),p);
            x=dot(d,u); y=dot(d,v);
            a+=x*x/12.; b+=x*y/12.; c+=y*y/12.;
        }
        double w=f[k].area/area;
        xx+=w*a; xy+=w*b; yy+=w*c;
    }
    output[i]={rep,area,{xx,xy,xy,yy}};
}

// Match optical depth integrated over the ellipse using the inverse of
// Li2 on [0,.99]. A single table serves every material in the job.
M2G_KERNEL void coverage_kernel(M2G_INDEX_ARG(i) float* rows, int n, const double* rho,
                              const double* areas, const double* alpha, const double* table) {
    M2G_INDEX(i,n);
    float* r=rows+17*i;
    double x=exp(double(r[10])),y=exp(double(r[11]));
    double k=1.-.16*fmin(1.,fmax(0.,x*rho[i]-1.));
    x*=k; y*=k;
    double a=alpha?fmin(1.,fmax(0.,alpha[i])):1.;
    double o=.99, spread=1.;
    if (a<1.) {
        spread=(a*.99>.005 && a*.99<.94)?1.25:1.;
        double target=-log1p(-a)*areas[i]/(6.283185307179586*x*y*spread*spread);
        if (target<table[4096]) {
            int lo=0,hi=4096;
            while (hi-lo>1) {
                int m=(lo+hi)/2;
                if (table[m]<=target) lo=m;
                else hi=m;
            }
            o=(lo+(target-table[lo])/(table[hi]-table[lo]))*(.99/4096.);
        }
    }
    double t=.30+.48*fmax(0.,1.-2.*y/x);
    double p=x*rho[i],q=y*rho[i];
    double w=(p/hypot(p,t))*(q/hypot(q,t));
    o=fmin(.99,fmax(1.e-6,o*fmax(w,p>1.8?.12:.01)));
    r[9]=float(log(o/(1.-o)));
    r[10]+=float(log(k*spread));
    r[11]+=float(log(k*spread));
    r[12]+=float(log(k));
}
}

M2G_API int m2g_surface_groups(void* handle, int start, int n, const double* rho,
    void* host_frames, const double* tri, const int* vertices, const float* uv,
    uint8_t* edges, int* representative, int* ids, int* offsets) {
    try {
        auto cache=static_cast<Frames*>(handle);
        auto frames=static_cast<Frame*>(host_frames);
        if (!cache || start<0 || n<1 || n>262144 || start>cache->n-n)
            throw std::runtime_error("Invalid surface block");
        std::vector<Cell> cells(n);
        std::vector<Edge> links;
        links.reserve(3*n);
        std::vector<int> parent(n),sizes(n,1);
        std::iota(parent.begin(),parent.end(),0);
        std::fill(representative,representative+n,-1);
        const P3 origin=centroid(tri);
        for (int i=0; i<n; ++i) {
            auto& f=frames[i];
            double longest=2.*f.area/std::min({f.alt[0],f.alt[1],f.alt[2]});
            bool small=longest*rho[i]<1.6;
            Cell& c=cells[i];
            c.level=std::numeric_limits<double>::infinity();
            if (small) {
                c.level=std::nearbyint(2.*std::log2(rho[i]));
                double scale=std::exp2(.5*c.level)/1.35;
                P3 p=sub(centroid(tri+i*9),origin);
                c.pos[0]=std::floor(p.x*scale); c.pos[1]=std::floor(p.y*scale);
                c.pos[2]=std::floor(p.z*scale);
                for (int j=0; j<3; ++j) c.normal[j]=std::nearbyint(2.*f.normal[j]);
            }
            if (!small && uv) continue;
            for (int j=0; j<3; ++j) {
                uint32_t a=vertices[3*i+j],b=vertices[3*i+(j+1)%3];
                links.push_back({(uint64_t(std::min(a,b))<<32)|std::max(a,b),3*i+j});
            }
        }
        std::sort(links.begin(),links.end(),[](Edge a,Edge b){return a.key<b.key;});
        for (size_t j=0,k; j<links.size(); j=k) {
            k=j+1;
            while (k<links.size() && links[k].key==links[j].key) ++k;
            if (k-j!=2) continue;
            int a=links[j].corner,b=links[j+1].corner,i=a/3,l=b/3;
            int an=3*i+(a+1)%3,bn=3*l+(b+1)%3;
            if (vertices[a]!=vertices[bn] || vertices[b]!=vertices[an]) continue;
            if (uv && (uv[2*a]!=uv[2*bn] || uv[2*a+1]!=uv[2*bn+1] ||
                       uv[2*b]!=uv[2*an] || uv[2*b+1]!=uv[2*an+1])) continue;
            if (dot(load3(frames[i].normal),load3(frames[l].normal))<.985) continue;
            edges[i]&=~(1<<(a%3)); edges[l]&=~(1<<(b%3));
            if (!std::isfinite(cells[i].level) || !cells[i].matches(cells[l])) continue;
            int x=leader(i,parent.data()),y=leader(l,parent.data());
            if (x!=y) {
                if (sizes[x]<sizes[y]) std::swap(x,y);
                sizes[x]+=sizes[y]; parent[y]=x;
            }
        }
        int count=0;
        offsets[0]=0;
        for (int i=0; i<n; ++i) if (parent[i]==i && sizes[i]>1) {
            offsets[count+1]=offsets[count]+sizes[i];
            sizes[i]=offsets[count++]; // next insertion position for the component
        } else if (parent[i]==i) sizes[i]=-1;
        if (!count) return 0;
        for (int i=0; i<n; ++i) {
            int root=leader(i,parent.data());
            if (sizes[root]>=0) ids[sizes[root]++]=i;
        }
        std::vector<Pool> pools(count);
#ifdef M2G_CPU
        m2g_cpu_rows(count,[&](int i){pool_kernel(i,tri,frames,ids,offsets,count,pools.data());});
#else
        Dev<int> index,starts;
        Dev<Pool> out;
        index.put(ids,offsets[count]); starts.put(offsets,count+1); out.reserve(count);
        pool_kernel<<<(count+127)/128,128>>>(cache->triangles.p+size_t(start)*9,
            cache->data.p+start,index.p,starts.p,count,out.p);
        ck(cudaGetLastError()); out.get(pools.data(),count);
#endif
        for (int i=0; i<count; ++i) {
            const Pool& p=pools[i];
            int rep=p.representative;
            representative[i]=rep;
            frames[rep].area=p.area;
            std::copy(p.cov,p.cov+4,frames[rep].cov);
        }
        return count;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
}

M2G_API int m2g_surface_opacity(float* rows, int n, const double* rho, const double* areas,
                                const double* alpha, const double* table) {
    try {
        if (n<=0) return 0;
#ifdef M2G_CPU
        m2g_cpu_rows(n,[&](int i){coverage_kernel(i,rows,n,rho,areas,alpha,table);});
#else
        Dev<float> r; Dev<double> density,area,mask,lut;
        r.put(rows,size_t(n)*17); density.put(rho,n); area.put(areas,n);
        if (alpha) {mask.put(alpha,n); lut.put(table,4097);}
        coverage_kernel<<<(n+127)/128,128>>>(r.p,n,density.p,area.p,mask.p,lut.p);
        ck(cudaGetLastError()); r.get(rows,size_t(n)*17);
#endif
        return 0;
    } catch(const std::exception& e) {last_error=e.what();return -1;}
}
