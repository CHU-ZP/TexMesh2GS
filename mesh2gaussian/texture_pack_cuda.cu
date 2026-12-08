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
M2G_DEVICE inline P3 sub(P3 a,P3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
M2G_DEVICE inline P3 cross(P3 a,P3 b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
M2G_DEVICE inline double dot(P3 a,P3 b){return (a.x*b.x+a.y*b.y)+a.z*b.z;}
M2G_DEVICE inline double length(P3 a){return sqrt(dot(a,a));}
M2G_DEVICE inline P3 divide(P3 a,double d){return {a.x/d,a.y/d,a.z/d};}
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
extern "C" const char* m2g_pack_error(){return last_error.c_str();}
extern "C" void* m2g_frame_create(const double* triangles,int n,void* host_frames,int* host_status){
 try{
  if(n<1)throw std::runtime_error("No triangles");
  auto f=std::make_unique<Frames>();f->n=n;f->triangles.put(triangles,size_t(n)*9);f->data.reserve(n);
  Dev<int> status;status.reserve(n);
  frames_kernel<<<(n+127)/128,128>>>(f->triangles.p,n,f->data.p,status.p);ck(cudaGetLastError());
  f->data.get((Frame*)host_frames,n);status.get(host_status,n);return f.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" void m2g_frame_destroy(void* ptr){delete (Frames*)ptr;}
extern "C" int m2g_pack_rows(void* ptr,const int* faces,const double* center,const double* cov,const double* colors,const double* areas,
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

extern "C" const char* m2g_pack_error(){return last_error.c_str();}
extern "C" void* m2g_frame_create(const double* triangles,int n,void* host_frames,int* host_status){
 try {
  if(n<1)throw std::runtime_error("No triangles");
  auto f=std::make_unique<Frames>();f->n=n;
  f->triangles.assign(triangles,triangles+size_t(n)*9);
  auto frames=(Frame*)host_frames;f->data=frames;
  m2g_cpu_rows(n,[&](int i){frames_kernel(i,f->triangles.data(),n,frames,host_status);});
  return f.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" void m2g_frame_destroy(void* ptr){delete (Frames*)ptr;}
extern "C" int m2g_pack_rows(void* ptr,const int* faces,const double* center,const double* cov,const double* colors,const double* areas,
 int count,double sigma,double opacity,float* rows,double* bary,uint8_t* boundary,uint8_t* frozen,int* status){
 try {
  auto f=(Frames*)ptr;if(!f)throw std::runtime_error("Null CPU frame cache");
  m2g_cpu_rows(count,[&](int i){pack_kernel(i,f->triangles.data(),f->data,f->n,faces,center,cov,colors,areas,count,sigma,opacity,rows,bary,boundary,frozen,status);});
  return 0;
 }catch(const std::exception& e){last_error=e.what();return -1;}
}
#endif
