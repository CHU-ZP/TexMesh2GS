#include "kernel_execution.h"
#include <cstdint>
#include <cmath>
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <limits>

namespace {
constexpr int NV=16, PV=24, NC=7;
struct P {double x,y;};
struct Node {int root,n,depth,pad;uint64_t key;P p[NV];};
struct Leaf {Node node;double m[6];};
static_assert(sizeof(Leaf)==328,"leaf layout");
struct Poly {int n;P p[PV];};
struct Level {const float* val;const double* pref;int h,w;};
struct TileNode{int x,y,l;};
thread_local std::string last_error;
#ifndef M2G_CPU
void ck(cudaError_t rc){if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}
template<class T>struct Dev{
 T* p=nullptr;size_t cap=0;
 ~Dev(){if(p)cudaFree(p);}
 Dev()=default;Dev(const Dev&)=delete;Dev& operator=(const Dev&)=delete;
 void reserve(size_t n){if(n<=cap)return;if(p)ck(cudaFree(p));p=nullptr;cap=0;if(n){ck(cudaMalloc((void**)&p,n*sizeof(T)));cap=n;}}
 void put(const T* a,size_t n){reserve(n);if(n)ck(cudaMemcpy(p,a,n*sizeof(T),cudaMemcpyHostToDevice));}
 void get(T* a,size_t n){if(n)ck(cudaMemcpy(a,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
#endif
#ifndef M2G_CPU
struct Pyramid{
 std::vector<std::unique_ptr<Dev<float>>> values;
 std::vector<std::unique_ptr<Dev<double>>> prefixes;
 Dev<Level> levels;Dev<double> weights;
 Dev<Leaf> scratch_leaves;Dev<double> scratch_maps,scratch_result;Dev<int> scratch_modes;
 int n=0,h=0,w=0,boundary=0;
};
#else
struct Pyramid {
 std::vector<std::vector<float>> values;
 std::vector<std::vector<double>> prefixes;
 std::vector<Level> levels;
 double weights[7];
 int n=0,h=0,w=0,boundary=0;
};
#endif
M2G_KERNEL void base_stats_kernel(M2G_INDEX_ARG(i) const float* rgb,int h,int w,float* stats){
 M2G_INDEX(i,h*w);
 int y=i/w,x=i%w;int x0=(x+w-1)%w,x1=(x+1)%w,y0=(y+h-1)%h,y1=(y+1)%h;
 float q[3],u[3],v[3];
 for(int k=0;k<3;++k){
  q[k]=rgb[size_t(i)*3+k];
  u[k]=(rgb[(size_t(y)*w+x1)*3+k]-rgb[(size_t(y)*w+x0)*3+k])*(float(w)*.5f);
  v[k]=(rgb[(size_t(y0)*w+x)*3+k]-rgb[(size_t(y1)*w+x)*3+k])*(float(h)*.5f);
 }
 float* out=stats+size_t(i)*NC;
 for(int k=0;k<3;++k)out[k]=q[k];
 out[3]=(q[0]*q[0]+q[1]*q[1])+q[2]*q[2];
 out[4]=(u[0]*u[0]+u[1]*u[1])+u[2]*u[2];
 out[5]=(u[0]*v[0]+u[1]*v[1])+u[2]*v[2];
 out[6]=(v[0]*v[0]+v[1]*v[1])+v[2]*v[2];
}
M2G_KERNEL void pool_kernel(M2G_INDEX_ARG(i) const float* src,int h,int w,float* dst,int nh,int nw){
 M2G_INDEX(i,nh*nw*NC);
 int k=i%NC,x=(i/NC)%nw,y=(i/NC)/nw;
 int sx=x*2,sy=y*2;size_t ix=(size_t(sy)*w+sx)*NC+k;
 float a=src[ix],b=sx+1<w?src[ix+NC]:0.f;
 float c=sy+1<h?src[ix+size_t(w)*NC]:0.f;
 float d=(sx+1<w&&sy+1<h)?src[ix+size_t(w+1)*NC]:0.f;
 dst[i]=((a+b)+c)+d;
}
M2G_KERNEL void prefix_kernel(M2G_INDEX_ARG(j) const float* v,int h,int w,double* p){
 M2G_INDEX(j,h*NC);
 int y=j/NC,k=j%NC;size_t a=size_t(y)*w*NC+k,b=size_t(y)*(w+1)*NC+k;
 double acc=0.;p[b]=0.;
 for(int x=0;x<w;++x){acc+=double(v[a+size_t(x)*NC]);p[b+size_t(x+1)*NC]=acc;}
}
M2G_DEVICE inline P sub(P a,P b){return {a.x-b.x,a.y-b.y};}
M2G_DEVICE inline double cross(P a,P b){return a.x*b.y-a.y*b.x;}
M2G_DEVICE inline double dot(P a,P b){return a.x*b.x+a.y*b.y;}
#ifndef M2G_CPU
constexpr int V=NV;
#include "partition_geometry.h"
#include "partition_cut.h"
#endif
M2G_DEVICE inline double clamp(double x,double lo,double hi){return fmin(fmax(x,lo),hi);}
M2G_DEVICE double area(const Poly& p){
 if(p.n<3)return 0.;double s=0.;
 for(int i=0;i<p.n;++i)s+=cross(sub(p.p[i],p.p[0]),sub(p.p[(i+1)%p.n],p.p[0]));
 return .5*fabs(s);
}
M2G_DEVICE void bounds(const Poly& p,double& lx,double& ly,double& hx,double& hy){
 lx=hx=p.p[0].x;ly=hy=p.p[0].y;
 for(int i=1;i<p.n;++i){lx=fmin(lx,p.p[i].x);ly=fmin(ly,p.p[i].y);hx=fmax(hx,p.p[i].x);hy=fmax(hy,p.p[i].y);}
}
M2G_DEVICE bool clip(const Poly& p,P d,double cut,Poly& out){
 out.n=0;if(!p.n)return true;
 for(int i=0;i<p.n;++i){
  P a=p.p[i],b=p.p[(i+1)%p.n];double u=dot(a,d)-cut,v=dot(b,d)-cut;
  if(u<=0.){if(out.n>=PV)return false;out.p[out.n++]=a;}
  if((u<0.&&v>0.)||(v<0.&&u>0.)){
   if(out.n>=PV)return false;double z=u/(u-v);out.p[out.n++]={a.x+(b.x-a.x)*z,a.y+(b.y-a.y)*z};
  }
 }
 return true;
}
M2G_DEVICE bool clipbox(const Poly& p,double lx,double ly,double hx,double hy,Poly& out){
 Poly a,b;
 if(!clip(p,{1,0},hx,a)||!clip(a,{-1,0},-lx,b))return false;
 if(b.n<3){out.n=0;return true;}
 if(!clip(b,{0,1},hy,a)||!clip(a,{0,-1},-ly,out))return false;
 if(out.n<3)out.n=0;
 return true;
}
M2G_DEVICE int effective(double span,int boundary,int levels){
 double f=fmax(1.,span/8.);
 int level=0;while(level<boundary&&level<levels-1&&f>=2.){f*=.5;++level;}
 return level;
}
M2G_DEVICE inline int wrap(int x,int n){int r=x%n;return r<0?r+n:r;}
M2G_DEVICE void bilinear(const Level& l,double u,double v,double* out){
 u-=floor(u);v-=floor(v);double x=u*l.w-.5,y=(1.-v)*l.h-.5;
 int ix=(int)floor(x),iy=(int)floor(y);
 double fx=x-ix,fy=y-iy;int x0=wrap(ix,l.w),x1=wrap(ix+1,l.w),y0=wrap(iy,l.h),y1=wrap(iy+1,l.h);
 size_t a=(size_t(y0)*l.w+x0)*NC,b=(size_t(y0)*l.w+x1)*NC,c=(size_t(y1)*l.w+x0)*NC,d=(size_t(y1)*l.w+x1)*NC;
 for(int k=0;k<NC;++k)out[k]=(1.-fx)*(1.-fy)*l.val[a+k]+fx*(1.-fy)*l.val[b+k]+(1.-fx)*fy*l.val[c+k]+fx*fy*l.val[d+k];
}
M2G_DEVICE P map_uv(P p,const double* J){return {(p.x*J[0]+p.y*J[1])+J[4],(p.x*J[2]+p.y*J[3])+J[5]};}
M2G_DEVICE bool quad(const Poly& p,const Level& l,const double* weights,const double* J,double* out){
 // J != nullptr corresponds to surface-space quadrature for degenerate UVs.
 if(p.n<=0)return false;
 for(int k=0;k<NC;++k)out[k]=0.;
 double mass=0.;for(int j=1;j+1<p.n;++j)mass+=.5*fabs(cross(sub(p.p[j],p.p[0]),sub(p.p[j+1],p.p[0])));
 if(!(mass>0.)){
  P center={0.,0.};for(int j=0;j<p.n;++j){center.x+=p.p[j].x;center.y+=p.p[j].y;}
  center.x/=p.n;center.y/=p.n;if(J)center=map_uv(center,J);bilinear(l,center.x,center.y,out);return true;
 }
 const double bary[7][3]={{1./3,1./3,1./3},{.059715871789770,.470142064105115,.470142064105115},
 {.470142064105115,.059715871789770,.470142064105115},{.470142064105115,.470142064105115,.059715871789770},
 {.797426985353087,.101286507323456,.101286507323456},{.101286507323456,.797426985353087,.101286507323456},
 {.101286507323456,.101286507323456,.797426985353087}};
 for(int j=1;j+1<p.n;++j){
  P v[3]={p.p[0],p.p[j],p.p[j+1]};
  double a=.5*fabs(cross(sub(v[1],v[0]),sub(v[2],v[0])));
  for(int q=0;q<7;++q){
   P uv={(bary[q][0]*v[0].x+bary[q][1]*v[1].x)+bary[q][2]*v[2].x,
         (bary[q][0]*v[0].y+bary[q][1]*v[1].y)+bary[q][2]*v[2].y};
   if(J)uv=map_uv(uv,J);
   double vals[NC];bilinear(l,uv.x,uv.y,vals);double w=(a*weights[q])/mass;
   for(int k=0;k<NC;++k)out[k]+=w*vals[k];
  }
 }
 return true;
}
M2G_DEVICE bool tile_integral(Poly p,const Level* levels,int n,int w,int h,int cutoff,double* sums,double& mass){
 if(area(p)<=1e-15)return true;
 double signed_area=0.;
 for(int j=0;j<p.n;++j)signed_area+=cross(p.p[j],p.p[(j+1)%p.n]);
 if(signed_area<0.)for(int j=0;j<p.n/2;++j){P t=p.p[j];p.p[j]=p.p[p.n-1-j];p.p[p.n-1-j]=t;}
 P norms[PV];double offsets[PV];double lx,ly,hx,hy;bounds(p,lx,ly,hx,hy);
 for(int j=0;j<p.n;++j){P e=sub(p.p[(j+1)%p.n],p.p[j]);norms[j]={-e.y,e.x};offsets[j]=dot(norms[j],p.p[j]);}
 TileNode stack[128];int top=0,work=0;stack[top++]={0,0,n-1};
 while(top){
  if(++work>200000)return false; // bounded device work; original CPU query handles unusual footprints
  TileNode a=stack[--top];int64_t block=int64_t(1)<<a.l;
  double x0=double(int64_t(a.x)*block),y0=double(int64_t(a.y)*block),x1=fmin(x0+block,double(w)),y1=fmin(y0+block,double(h));
  if(x1<=x0||y1<=y0||x0>hx||y0>hy||x1<lx||y1<ly)continue;
  bool hit=true,full=true;
  for(int j=0;j<p.n;++j){
   P d=norms[j];double lo=d.x*(d.x>=0?x0:x1)+d.y*(d.y>=0?y0:y1)-offsets[j];
   double hi=d.x*(d.x>=0?x1:x0)+d.y*(d.y>=0?y1:y0)-offsets[j];
   if(hi<-1e-10){hit=false;break;}if(lo<-1e-10)full=false;
  }
  if(!hit)continue;
  if(full||a.l<=cutoff){
   double box=(x1-x0)*(y1-y0),fraction=box;
   if(!full){
    fraction=0.;
    if(a.l>0){
     int found=0;
     for(int iy=0;iy<4;++iy)for(int ix=0;ix<4;++ix){
      P p2={x0+(ix+.5)/4*(x1-x0),y0+(iy+.5)/4*(y1-y0)};bool ok=true;
      for(int j=0;j<p.n;++j)if(dot(p2,norms[j])-offsets[j]<-1e-10){ok=false;break;}
      if(ok)++found;
     }
     fraction=box*(double(found)/16.);
    }
    if(fraction==0.){Poly q;if(!clipbox(p,x0,y0,x1,y1,q))return false;fraction=area(q);}
   }
   const Level& l=levels[a.l];const float* v=l.val+(size_t(a.y)*l.w+a.x)*NC;
   double ratio=fraction/box;
   for(int k=0;k<NC;++k)sums[k]+=double(v[k])*ratio;
   mass+=fraction;
  }else{
   const Level& child=levels[a.l-1];
   for(int iy=1;iy>=0;--iy)for(int ix=1;ix>=0;--ix){
    int x=a.x*2+ix,y=a.y*2+iy;
    if(x<child.w&&y<child.h){if(top>=128)return false;stack[top++]={x,y,a.l-1};}
   }
  }
 }
 return true;
}
M2G_DEVICE bool scanline(const Poly& uv,const Level* levels,int n,int w,int h,int boundary,double* sums,double& mass){
 Poly p;p.n=uv.n;for(int j=0;j<p.n;++j)p.p[j]={uv.p[j].x*w,(1.-uv.p[j].y)*h};
 double lx,ly,hx,hy;bounds(p,lx,ly,hx,hy);
 int lev=effective(fmax(hx-lx,hy-ly),boundary,n);
 if(lev==0)return tile_integral(p,levels,n,w,h,0,sums,mass);
 const Level& l=levels[lev];int block=1<<lev,low=max(0,(int)floor(ly/block)),high=min(l.h,(int)ceil(hy/block));
 if(high<=low)return tile_integral(p,levels,n,w,h,lev,sums,mass);
 double accum[NC]={0.,0.,0.,0.,0.,0.,0.},mm=0.;bool found=false;
 for(int row=low;row<high;++row){
  int rh=min(block,h-row*block);
  for(int sy=0;sy<4;++sy){
   double y=row*block+rh*(sy+.5)/4.,xl=CUDART_INF,xr=-CUDART_INF;
   for(int j=0;j<p.n;++j){
    P a=p.p[j],b=p.p[(j+1)%p.n];
    if((a.y<=y&&y<b.y)||(b.y<=y&&y<a.y)){
     double x=a.x+(y-a.y)*(b.x-a.x)/(b.y-a.y);
     xl=fmin(xl,x);xr=fmax(xr,x);
    }
   }
   xl=clamp(xl,0,w);xr=clamp(xr,0,w);
   if(xr<=xl)continue;
   found=true;mm+=(xr-xl)*rh;
   int li=min(l.w-1,(int)floor(xl/block)),ri=min(l.w-1,(int)floor(nextafter(xr,-CUDART_INF)/block));
   int lw=min(block,w-li*block),rw=min(block,w-ri*block);
   size_t lv=(size_t(row)*l.w+li)*NC,rv=(size_t(row)*l.w+ri)*NC,lp=(size_t(row)*(l.w+1)+li+1)*NC,rp=(size_t(row)*(l.w+1)+ri)*NC;
   if(li==ri){double frac=(xr-xl)/lw;for(int k=0;k<NC;++k)accum[k]+=l.val[lv+k]*frac;}
   else {
    double lf=(li*block+lw-xl)/lw,rf=(xr-ri*block)/rw;
    for(int k=0;k<NC;++k){double z=l.pref[rp+k]-l.pref[lp+k];z+=l.val[lv+k]*lf;z+=l.val[rv+k]*rf;accum[k]+=z;}
   }
  }
 }
 if(!found)return tile_integral(p,levels,n,w,h,lev,sums,mass);
 for(int k=0;k<NC;++k)sums[k]+=accum[k]*.25;
 mass+=mm*.25;return true;
}
M2G_DEVICE void query_one(const Node& node,const double* J,const Level* levels,int n,int w,int h,int boundary,
                             const double* weights,double* result,int& mode){
 mode=-1;
 if(node.n<3||node.n>NV)return;
 Poly p,surface;p.n=surface.n=node.n;
 for(int j=0;j<p.n;++j){surface.p[j]=node.p[j];p.p[j]=map_uv(node.p[j],J);if(!isfinite(p.p[j].x)||!isfinite(p.p[j].y))return;}
 double pa=area(p);
 if(pa<=1e-18){if(quad(surface,levels[0],weights,J,result))mode=2;return;}
 double lx,ly,hx,hy;bounds(p,lx,ly,hx,hy);
 double lo_x=floor(lx),lo_y=floor(ly),hi_x=ceil(hx),hi_y=ceil(hy);
 if((boundary>0&&fmax((hx-lx)*w,(hy-ly)*h)<=4.)||
    (hi_x-lo_x)*(hi_y-lo_y)>256.||fmax(fmax(fabs(lo_x),fabs(lo_y)),fmax(fabs(hi_x),fabs(hi_y)))>4503599627370496.){
  if(quad(p,levels[0],weights,nullptr,result))mode=1;return;
 }
 double sums[NC]={0.,0.,0.,0.,0.,0.,0.},mass=0.;
 for(int64_t y=(int64_t)lo_y;y<(int64_t)hi_y;++y)for(int64_t x=(int64_t)lo_x;x<(int64_t)hi_x;++x){
  Poly q;if(!clipbox(p,double(x),double(y),double(x)+1.,double(y)+1.,q))return;
  for(int j=0;j<q.n;++j){q.p[j].x-=double(x);q.p[j].y-=double(y);}
  if(area(q)<=1e-18)continue;
  if(!scanline(q,levels,n,w,h,boundary,sums,mass))return;
 }
 if(!(mass>0.)){if(quad(p,levels[0],weights,nullptr,result))mode=1;return;}
 for(int k=0;k<NC;++k){result[k]=sums[k]/mass;if(!isfinite(result[k]))return;}
 mode=0;
}
M2G_KERNEL void query_kernel(M2G_INDEX_ARG(i) const Leaf* leaves,const double* maps,int count,const Level* levels,int n,int w,int h,int boundary,
                             const double* weights,double* out,int* modes){
 M2G_INDEX(i,count);
 query_one(leaves[i].node,maps+size_t(i)*6,levels,n,w,h,boundary,weights,out+size_t(i)*NC,modes[i]);
}
}
#ifndef M2G_CPU
extern "C" const char* m2g_query_error(){return last_error.c_str();}
extern "C" void* m2g_query_create(const float* const* levels,const int* heights,const int* widths,int n,int boundary,const double* weights){
 try{
  if(n<=0||n>31)throw std::runtime_error("Invalid pyramid level count");
  std::unique_ptr<Pyramid> p(new Pyramid);p->n=n;p->h=heights[0];p->w=widths[0];p->boundary=boundary;
  std::vector<Level> desc;desc.reserve(n);
  for(int l=0;l<n;++l){
   int h=heights[l],w=widths[l];if(h<1||w<1)throw std::runtime_error("Invalid level");
   auto v=std::make_unique<Dev<float>>();v->put(levels[l],size_t(h)*w*NC);
   auto pref=std::make_unique<Dev<double>>();
   if(l>0&&l<=boundary){pref->reserve(size_t(h)*(w+1)*NC);prefix_kernel<<<(h*NC+127)/128,128>>>(v->p,h,w,pref->p);ck(cudaGetLastError());}
   desc.push_back({v->p,pref->p,h,w});
   p->values.push_back(std::move(v));p->prefixes.push_back(std::move(pref));
  }
  p->levels.put(desc.data(),n);p->weights.put(weights,7);ck(cudaDeviceSynchronize());return p.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" void* m2g_query_create_rgb(const float* rgb,int h,int w,int boundary,const double* weights){
 try{
  if(h<1||w<1||int64_t(h)*w>std::numeric_limits<int>::max()/NC)throw std::runtime_error("Invalid CUDA image shape");
  std::unique_ptr<Pyramid> p(new Pyramid);p->h=h;p->w=w;p->boundary=boundary;
  Dev<float> image;image.put(rgb,size_t(h)*w*3);
  std::vector<Level> desc;
  int ph=h,pw=w,l=0;
  while(true){
   auto v=std::make_unique<Dev<float>>();v->reserve(size_t(ph)*pw*NC);
   if(l==0){base_stats_kernel<<<(ph*pw+127)/128,128>>>(image.p,ph,pw,v->p);}
   else{
    const Level& prev=desc.back();int count=ph*pw*NC;
    pool_kernel<<<(count+127)/128,128>>>(prev.val,prev.h,prev.w,v->p,ph,pw);
   }
   ck(cudaGetLastError());
   auto pref=std::make_unique<Dev<double>>();
   if(l>0&&l<=boundary){pref->reserve(size_t(ph)*(pw+1)*NC);prefix_kernel<<<(ph*NC+127)/128,128>>>(v->p,ph,pw,pref->p);ck(cudaGetLastError());}
   desc.push_back({v->p,pref->p,ph,pw});p->values.push_back(std::move(v));p->prefixes.push_back(std::move(pref));
   if(ph==1&&pw==1)break;
   ph=(ph+1)/2;pw=(pw+1)/2;++l;
  }
  p->n=desc.size();p->levels.put(desc.data(),p->n);p->weights.put(weights,7);
  ck(cudaDeviceSynchronize());return p.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
// A leaf-color pyramid needs only the original RGB values at level zero.
extern "C" void* m2g_query_create_color_rgb(const float* rgb,int h,int w,const double* weights){
 try{
  if(h<1||w<1||int64_t(h)*w>std::numeric_limits<int>::max()/NC)throw std::runtime_error("Invalid CUDA RGB shape");
  auto p=std::make_unique<Pyramid>();p->h=h;p->w=w;p->boundary=0;p->n=1;
  Dev<float> image;image.put(rgb,size_t(h)*w*3);
  auto v=std::make_unique<Dev<float>>();v->reserve(size_t(h)*w*NC);
  base_stats_kernel<<<(h*w+127)/128,128>>>(image.p,h,w,v->p);ck(cudaGetLastError());
  Level l{v->p,nullptr,h,w};p->levels.put(&l,1);p->weights.put(weights,7);
  p->values.push_back(std::move(v));ck(cudaDeviceSynchronize());return p.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" int m2g_query_copy_level(void* ptr,int level,float* out,size_t count){
 try{
  Pyramid* p=(Pyramid*)ptr;if(!p||level<0||level>=p->n)throw std::runtime_error("Invalid CUDA pyramid copy");
  int h=p->h,w=p->w;for(int i=0;i<level;++i){h=(h+1)/2;w=(w+1)/2;}
  if(count!=size_t(h)*w*NC)throw std::runtime_error("Invalid CUDA pyramid copy shape");
  p->values[level]->get(out,count);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" void m2g_query_destroy(void* p){delete (Pyramid*)p;}
extern "C" int m2g_query_batch(void* ptr,const void* leaves,const double* maps,int count,double* out,int* modes){
 try{
  if(count<=0)return 0;
  Pyramid* p=(Pyramid*)ptr;if(!p)throw std::runtime_error("Null pyramid");
  auto& d=p->scratch_leaves;auto& j=p->scratch_maps;auto& r=p->scratch_result;auto& m=p->scratch_modes;
  d.put((const Leaf*)leaves,count);j.put(maps,size_t(count)*6);r.reserve(size_t(count)*NC);m.reserve(count);
  query_kernel<<<(count+127)/128,128>>>(d.p,j.p,count,p->levels.p,p->n,p->w,p->h,p->boundary,p->weights.p,r.p,m.p);
  ck(cudaGetLastError());r.get(out,size_t(count)*NC);m.get(modes,count);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}

#else
namespace {
void append_cpu_level(Pyramid& p,int h,int w,std::vector<float>&& val) {
 p.values.push_back(std::move(val));
 const float* v=p.values.back().data();
 p.prefixes.emplace_back();
 double* pref=nullptr;int l=int(p.levels.size());
 if(l>0&&l<=p.boundary){
  auto& q=p.prefixes.back();q.resize(size_t(h)*(w+1)*NC);pref=q.data();
  m2g_cpu_rows(h*NC,[&](int j){prefix_kernel(j,v,h,w,pref);});
 }
 p.levels.push_back({v,pref,h,w});
}
}
extern "C" const char* m2g_query_error(){return last_error.c_str();}
extern "C" void* m2g_query_create(const float* const* levels,const int* heights,const int* widths,int n,int boundary,const double* weights){
 try {
  if(n<=0||n>31)throw std::runtime_error("Invalid pyramid level count");
  auto p=std::make_unique<Pyramid>();p->h=heights[0];p->w=widths[0];p->boundary=boundary;
  std::copy(weights,weights+7,p->weights);
  for(int l=0;l<n;++l){int h=heights[l],w=widths[l];if(h<1||w<1)throw std::runtime_error("Invalid level");
   append_cpu_level(*p,h,w,std::vector<float>(levels[l],levels[l]+size_t(h)*w*NC));}
  p->n=n;return p.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" void* m2g_query_create_rgb(const float* rgb,int h,int w,int boundary,const double* weights){
 try {
  if(h<1||w<1||int64_t(h)*w>std::numeric_limits<int>::max()/NC)throw std::runtime_error("Invalid CPU image shape");
  auto p=std::make_unique<Pyramid>();p->h=h;p->w=w;p->boundary=boundary;std::copy(weights,weights+7,p->weights);
  int ph=h,pw=w,l=0;
  while(true){
   std::vector<float> v(size_t(ph)*pw*NC);
   if(l==0)m2g_cpu_rows(ph*pw,[&](int i){base_stats_kernel(i,rgb,ph,pw,v.data());});
   else {const Level& prev=p->levels.back();m2g_cpu_rows(ph*pw*NC,[&](int i){pool_kernel(i,prev.val,prev.h,prev.w,v.data(),ph,pw);});}
   append_cpu_level(*p,ph,pw,std::move(v));
   if(ph==1&&pw==1)break;ph=(ph+1)/2;pw=(pw+1)/2;++l;
  }
  p->n=int(p->levels.size());return p.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" int m2g_query_copy_level(void* ptr,int level,float* out,size_t count){
 try {
  auto p=(Pyramid*)ptr;if(!p||level<0||level>=p->n||count!=p->values[level].size())throw std::runtime_error("Invalid CPU pyramid copy");
  std::copy(p->values[level].begin(),p->values[level].end(),out);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
extern "C" void m2g_query_destroy(void* p){delete (Pyramid*)p;}
extern "C" int m2g_query_batch(void* ptr,const void* leaves,const double* maps,int count,double* out,int* modes){
 try {
  auto p=(Pyramid*)ptr;if(!p)throw std::runtime_error("Null CPU pyramid");
  m2g_cpu_query_rows(count,[&](int i){query_kernel(i,(const Leaf*)leaves,maps,count,p->levels.data(),p->n,p->w,p->h,p->boundary,p->weights,out,modes);});
  return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#endif
// Read RGB directly from the already resident level-zero texture. This uses
// the same polygon fan and seven-point quadrature as the ordinary color kernel.
namespace {
M2G_DEVICE void color_one(const Node& p,const double* J,const Level* levels,const double* weights,double* colors){
 const double bary[7][3]={{1./3,1./3,1./3},{.059715871789770,.470142064105115,.470142064105115},
 {.470142064105115,.059715871789770,.470142064105115},{.470142064105115,.470142064105115,.059715871789770},
 {.797426985353087,.101286507323456,.101286507323456},{.101286507323456,.797426985353087,.101286507323456},
 {.101286507323456,.101286507323456,.797426985353087}};
 double mass=0.;for(int j=1;j+1<p.n;++j)mass+=.5*fabs(cross(sub(p.p[j],p.p[0]),sub(p.p[j+1],p.p[0])));
 double sums[3]={0.,0.,0.};
 for(int j=1;j+1<p.n;++j){
  P v[3]={p.p[0],p.p[j],p.p[j+1]};
  double a=.5*fabs(cross(sub(v[1],v[0]),sub(v[2],v[0])))/mass;
  P u[3];for(int k=0;k<3;++k)u[k]=map_uv(v[k],J);
  for(int q=0;q<7;++q){
   double x=(bary[q][0]*u[0].x+bary[q][1]*u[1].x)+bary[q][2]*u[2].x;
   double y=(bary[q][0]*u[0].y+bary[q][1]*u[1].y)+bary[q][2]*u[2].y,values[NC];
   bilinear(levels[0],x,y,values);for(int k=0;k<3;++k)sums[k]+=(a*weights[q])*values[k];
  }
 }
 for(int k=0;k<3;++k)colors[k]=sums[k];
}
M2G_KERNEL void resident_color(M2G_INDEX_ARG(i) const Leaf* leaves,const double* maps,int n,const Level* levels,const double* weights,double* colors){
 M2G_INDEX(i,n);
 color_one(leaves[i].node,maps+size_t(i)*6,levels,weights,colors+size_t(i)*3);
}
}
#ifndef M2G_CPU
extern "C" int m2g_query_colors(void* ptr,const void* leaves,const double* maps,int count,double* out){
 try{
  if(count<=0)return 0;
  Pyramid* p=(Pyramid*)ptr;if(!p)throw std::runtime_error("Null pyramid");
  auto& d=p->scratch_leaves;auto& j=p->scratch_maps;auto& r=p->scratch_result;
  d.put((const Leaf*)leaves,count);j.put(maps,size_t(count)*6);r.reserve(size_t(count)*3);
  resident_color<<<(count+127)/128,128>>>(d.p,j.p,count,p->levels.p,p->weights.p,r.p);
  ck(cudaGetLastError());r.get(out,size_t(count)*3);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#else
extern "C" int m2g_query_colors(void* ptr,const void* leaves,const double* maps,int count,double* out){
 try {
  auto p=(Pyramid*)ptr;if(!p)throw std::runtime_error("Null CPU pyramid");
  m2g_cpu_rows(count,[&](int i){resident_color(i,(const Leaf*)leaves,maps,count,p->levels.data(),p->weights,out);});
  return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#endif

#ifndef M2G_CPU
namespace {
__global__ void resident_direct_kernel(const double* uv,int n,const Level* levels,const double* weights,double* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 const double* p=uv+size_t(i)*6;
 const double bary[7][3]={{1./3,1./3,1./3},{.059715871789770,.470142064105115,.470142064105115},
 {.470142064105115,.059715871789770,.470142064105115},{.470142064105115,.470142064105115,.059715871789770},
 {.797426985353087,.101286507323456,.101286507323456},{.101286507323456,.797426985353087,.101286507323456},
 {.101286507323456,.101286507323456,.797426985353087}};
 double sums[3]={0.,0.,0.};
 for(int q=0;q<7;++q){
  double u=(bary[q][0]*p[0]+bary[q][1]*p[2])+bary[q][2]*p[4];
  double v=(bary[q][0]*p[1]+bary[q][1]*p[3])+bary[q][2]*p[5],values[NC];
  bilinear(levels[0],u,v,values);
  for(int k=0;k<3;++k)sums[k]+=weights[q]*values[k];
 }
 for(int k=0;k<3;++k)out[size_t(i)*3+k]=sums[k];
}
}
extern "C" int m2g_query_direct_colors(void* ptr,const double* uv,int n,double* out){
 try{
  if(n<=0)return 0;
  auto p=static_cast<Pyramid*>(ptr);if(!p)throw std::runtime_error("Null RGB pyramid");
  auto& a=p->scratch_maps;auto& b=p->scratch_result;
  a.put(uv,size_t(n)*6);b.reserve(size_t(n)*3);
  resident_direct_kernel<<<(n+127)/128,128>>>(a.p,n,p->levels.p,p->weights.p,b.p);
  ck(cudaGetLastError());b.get(out,size_t(n)*3);return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#endif
#include "resident_refine.h"
