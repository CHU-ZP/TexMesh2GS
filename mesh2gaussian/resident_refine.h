// CUDA-only local-observation refinement. The original polygon/query/split
// arithmetic is shared with the reference kernels in this translation unit.
#ifndef M2G_CPU
#include <cstdlib>
#include <cstring>
namespace {
struct RefineRoot {
 double base[3], basis[6], rho, mapping[6];
};
struct RefineAnchor {double x,y,z,log_distance;};
struct RefineConfig {
 double support,focal_detail,rmax,rmin,min_area,min_uv,rms2,radius_factor,min_child,aspect;
 int anchors,max_depth,constant_distance,adaptive_edges;
 double constant[3];
};
struct RefineView {const Level* levels;const double* weights;int n,w,h,boundary;};
struct CompactLeaf {int root,pad;uint64_t key;double m[6],rgb[3];};
static_assert(sizeof(RefineRoot)==128 && sizeof(CompactLeaf)==88,"refinement ABI");
struct RefineCounts {
 int next,done,bad,geometry,texture,queries,depth,pad;
 unsigned long long radius;
};
M2G_DEVICE inline bool adjacent(double a,double b,double eps=1.e-10) {
 return fabs(a-b)<=eps*fmax(fabs(b),1.e-300);
}
// Exact four-nearest-anchor search, rather than an approximate spatial lookup.
// The host reference resolves ambiguous fourth/fifth-neighbour ties.
M2G_DEVICE bool child_rho(const Leaf& leaf,const RefineRoot& root,
                        const RefineAnchor* anchors,RefineConfig cfg,double& rho) {
 if(!leaf.node.depth){rho=root.rho;return true;}
 // Constant log-distance fields interpolate to exactly the same distance.
 // Pixel-threshold ties are still replayed using the original host reference.
 if(cfg.constant_distance){rho=cfg.focal_detail/exp(anchors[0].log_distance);return isfinite(rho)&&rho>0.;}
 double p[3];for(int k=0;k<3;++k)p[k]=root.base[k]+(root.basis[k*2]*leaf.m[1]+root.basis[k*2+1]*leaf.m[2]);
 double d[5]={CUDART_INF,CUDART_INF,CUDART_INF,CUDART_INF,CUDART_INF};
 int idx[5]={0,0,0,0,0};
 for(int j=0;j<cfg.anchors;++j){
  double dx=p[0]-anchors[j].x,dy=p[1]-anchors[j].y,dz=p[2]-anchors[j].z;
  double v=(dx*dx+dy*dy)+dz*dz;
  if(v>=d[4])continue;
  int k=4;
  while(k>0&&v<d[k-1]){d[k]=d[k-1];idx[k]=idx[k-1];--k;}
  d[k]=v;idx[k]=j;
 }
 if(!cfg.constant_distance&&cfg.anchors>4&&adjacent(d[3],d[4],1.e-12))return false;
 double sum=0.,ws=0.;
 for(int k=0;k<min(cfg.anchors,4);++k){
  double v=sqrt(d[k])/cfg.support+.03;
  double w=1./(v*v);ws+=w;sum+=w*anchors[idx[k]].log_distance;
 }
 rho=cfg.focal_detail/exp(sum/ws);return isfinite(rho)&&rho>0.;
}
M2G_DEVICE double projected_uv_span(const Node& node,const double* J,int w,int h) {
 P p=map_uv(node.p[0],J);double lx=p.x,hx=p.x,ly=p.y,hy=p.y;
 for(int j=1;j<node.n;++j){
  p=map_uv(node.p[j],J);lx=fmin(lx,p.x);hx=fmax(hx,p.x);ly=fmin(ly,p.y);hy=fmax(hy,p.y);
 }
 return fmax((hx-lx)*w,(hy-ly)*h);
}
M2G_DEVICE int warp_allocate(int* counter,int stride){
 unsigned mask=__activemask();int lane=threadIdx.x&31,leader=__ffs(mask)-1;
 int offset=0;if(lane==leader)offset=atomicAdd(counter,stride*__popc(mask));
 offset=__shfl_sync(mask,offset,leader);
 return offset+stride*__popc(mask & ((1u<<lane)-1));
}
M2G_DEVICE void save_exception(const Leaf& p,Leaf* bad,RefineCounts* c){
 int j=warp_allocate(&c->bad,1);bad[j]=p;
}
__global__ void refine_wave(const Leaf* current,int n,const RefineRoot* roots,
 const RefineAnchor* anchors,RefineConfig cfg,RefineView display,
 Leaf* next,Leaf* done,Leaf* bad,RefineCounts* c){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 const Leaf& p=current[i];const RefineRoot& root=roots[p.node.root];double rho;
 if(!child_rho(p,root,anchors,cfg,rho)){save_exception(p,bad,c);return;}
 const double a=p.m[3],b=p.m[4],d=p.m[5];
 double extent=6.*(a+d+hypot(a-d,2.*b));
 double rr=cfg.radius_factor*sqrt(fmax(0.,extent))*rho;
 double area_px=p.m[0]*rho*rho;
 double limit=cfg.rmax;
 if(cfg.adaptive_edges && rr>=8. && rr<=24.){
  // For plain surfaces the unused UV transform carries the root edges.
  // Vertex zero is the origin of the local tangent frame.
  const double* v=root.mapping;
  int mask=int(v[0]);
  for(int j=0;j<3;++j){
   if(!(mask&(1<<j)))continue;
   int k=(j+1)%3;
   double x=j?v[2*j]:0., y=j?v[2*j+1]:0.;
   double nx=y-(k?v[2*k+1]:0.),ny=(k?v[2*k]:0.)-x;
   double dist=nx*(p.m[1]-x)+ny*(p.m[2]-y);
   double variance=nx*nx*a+2.*nx*ny*b+ny*ny*d;
   double width=1.6*cfg.radius_factor*sqrt(12.)/3.;
   if(dist*dist<width*width*variance){limit=8.;break;}
  }
 }
 if(!isfinite(rr)||adjacent(rr,limit)||
    (display.levels&&(adjacent(rr,cfg.rmin)||adjacent(area_px,cfg.min_area)))){
  save_exception(p,bad,c);return;
 }
 bool geom=rr>limit,texture=false,queried=false;
 double st[NC]={};
 if(!geom&&display.levels&&rr>cfg.rmin&&area_px>cfg.min_area){
  double span=projected_uv_span(p.node,root.mapping,display.w,display.h);
  if(adjacent(span,cfg.min_uv)){save_exception(p,bad,c);return;}
  if(span>cfg.min_uv){
   int mode;query_one(p.node,root.mapping,display.levels,display.n,display.w,display.h,display.boundary,display.weights,st,mode);
   bool valid=mode>=0;for(int k=0;k<NC;++k)valid=valid&&isfinite(st[k]);
   double x=clamp(st[0],0,1),y=clamp(st[1],0,1),z=clamp(st[2],0,1);
   double var=clamp((st[3]-((x*x+y*y)+z*z))/3.,0,.25);
   if(!valid||fabs(var-cfg.rms2)<1.e-7){save_exception(p,bad,c);return;}
   queried=true;texture=var>cfg.rms2;
  }
 }
 if((geom||texture)&&p.node.depth<cfg.max_depth){
  Leaf children[2];int status,guards,directions;
  split_one(p,root.mapping,st,texture,cfg.min_child,cfg.aspect,children,status,guards,directions);
  if(status){save_exception(p,bad,c);return;}
  int j=warp_allocate(&c->next,2);next[j]=children[0];next[j+1]=children[1];
  if(geom)warp_allocate(&c->geometry,1);else warp_allocate(&c->texture,1);
 }else{
  int j=warp_allocate(&c->done,1);done[j]=p;
  if(geom||texture)warp_allocate(&c->depth,1);
  atomicMax(&c->radius,static_cast<unsigned long long>(__double_as_longlong(rr)));
 }
 if(queried)warp_allocate(&c->queries,1);
}
__global__ void compact_wave(const Leaf* terminal,int n,const RefineRoot* roots,
                            RefineView linear,RefineConfig cfg,CompactLeaf* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 const Leaf& p=terminal[i];CompactLeaf& q=out[i];q.root=p.node.root;q.pad=0;q.key=p.node.key;
 for(int k=0;k<6;++k)q.m[k]=p.m[k];
 if(linear.levels)color_one(p.node,roots[p.node.root].mapping,linear.levels,linear.weights,q.rgb);
 else for(int k=0;k<3;++k)q.rgb[k]=cfg.constant[k];
}
struct RefineScratch {
 Dev<Leaf> a,b,done,bad;
 Dev<CompactLeaf> compact;
 Dev<RefineRoot> roots;
 Dev<RefineAnchor> anchors;
 Dev<RefineCounts> counters;
};
RefineView view(void* ptr){
 auto p=static_cast<Pyramid*>(ptr);
 return p?RefineView{p->levels.p,p->weights.p,p->n,p->w,p->h,p->boundary}:RefineView{};
}
template<class T>void grow(Dev<T>& b,size_t n){
 if(n>b.cap){size_t cap=256;while(cap<n)cap*=2;b.reserve(cap);}
}
}
M2G_API int m2g_resident_refine_with_progress(void* display,void* linear,const void* input,int n,
 const double* roots,const double* anchors,int anchor_count,const double* settings,const int* ints,
 const double* constant,int max_wave,void** good,int64_t* ngood,void** bad,int64_t* nbad,
 int64_t* stats,double* max_radius,void (*progress)(int64_t)){
 *good=nullptr;*bad=nullptr;*ngood=0;*nbad=0;
 try{
  if(n<=0)return 0;
  if(anchor_count<1||max_wave<1||n>max_wave)throw std::runtime_error("Invalid resident refinement input");
  RefineConfig cfg{};
  cfg.support=settings[0];cfg.focal_detail=settings[1];cfg.rmax=settings[2];cfg.rmin=settings[3];cfg.min_area=settings[4];
  cfg.min_uv=settings[5];cfg.rms2=settings[6];cfg.radius_factor=settings[7];cfg.min_child=settings[8];cfg.aspect=settings[9];
  cfg.anchors=anchor_count;cfg.max_depth=ints[0];cfg.constant_distance=ints[1];cfg.adaptive_edges=ints[2];
  for(int k=0;k<3;++k)cfg.constant[k]=constant[k];
  static thread_local RefineScratch scratch;
  auto& s=scratch;grow(s.a,n);s.a.put(static_cast<const Leaf*>(input),n);
  grow(s.roots,n);s.roots.put(reinterpret_cast<const RefineRoot*>(roots),n);
  grow(s.anchors,anchor_count);s.anchors.put(reinterpret_cast<const RefineAnchor*>(anchors),anchor_count);
  s.counters.reserve(1);
  std::vector<CompactLeaf> finished;std::vector<Leaf> exceptions,pending;
  Dev<Leaf>* cur=&s.a;Dev<Leaf>* next=&s.b;int active=n;
  RefineView dv=view(display),lv=view(linear);
  for(int k=0;k<5;++k)stats[k]=0;*max_radius=0.;
  while(active||!pending.empty()){
   if(!active){
    size_t k=std::min<size_t>(max_wave,pending.size());size_t pos=pending.size()-k;
    grow(*cur,k);cur->put(pending.data()+pos,k);pending.resize(pos);active=int(k);
   }
   if(active>max_wave){
    int spill=active-max_wave;size_t pos=pending.size();pending.resize(pos+spill);
    ck(cudaMemcpy(pending.data()+pos,cur->p+max_wave,size_t(spill)*sizeof(Leaf),cudaMemcpyDeviceToHost));
    active=max_wave;
   }
   grow(*next,size_t(active)*2);grow(s.done,active);grow(s.bad,active);
   ck(cudaMemset(s.counters.p,0,sizeof(RefineCounts)));
   refine_wave<<<(active+127)/128,128>>>(cur->p,active,s.roots.p,s.anchors.p,cfg,dv,next->p,s.done.p,s.bad.p,s.counters.p);
   ck(cudaGetLastError());RefineCounts c;s.counters.get(&c,1);
   ++stats[0];stats[1]+=c.geometry;stats[2]+=c.texture;stats[3]+=c.queries;stats[4]+=c.depth;
   double radius;std::memcpy(&radius,&c.radius,sizeof(radius));*max_radius=std::max(*max_radius,radius);
   if(c.done){
    grow(s.compact,c.done);
    compact_wave<<<(c.done+127)/128,128>>>(s.done.p,c.done,s.roots.p,lv,cfg,s.compact.p);
    ck(cudaGetLastError());size_t pos=finished.size();finished.resize(pos+c.done);s.compact.get(finished.data()+pos,c.done);
   }
   if(c.bad){size_t pos=exceptions.size();exceptions.resize(pos+c.bad);s.bad.get(exceptions.data()+pos,c.bad);}
   if(progress && c.done) progress(static_cast<int64_t>(finished.size()));
   active=c.next;std::swap(cur,next);
  }
  if(!finished.empty()){
   *good=std::malloc(finished.size()*sizeof(CompactLeaf));if(!*good)throw std::bad_alloc();
   std::memcpy(*good,finished.data(),finished.size()*sizeof(CompactLeaf));
  }
  if(!exceptions.empty()){
   *bad=std::malloc(exceptions.size()*sizeof(Leaf));if(!*bad)throw std::bad_alloc();
   std::memcpy(*bad,exceptions.data(),exceptions.size()*sizeof(Leaf));
  }
  *ngood=finished.size();*nbad=exceptions.size();return 0;
 }catch(const std::exception& e){std::free(*good);std::free(*bad);*good=nullptr;*bad=nullptr;last_error=e.what();return -1;}
}
M2G_API int m2g_resident_refine(void* display,void* linear,const void* input,int n,
 const double* roots,const double* anchors,int anchor_count,const double* settings,const int* ints,
 const double* constant,int max_wave,void** good,int64_t* ngood,void** bad,int64_t* nbad,
 int64_t* stats,double* max_radius){
 return m2g_resident_refine_with_progress(display,linear,input,n,roots,anchors,anchor_count,
     settings,ints,constant,max_wave,good,ngood,bad,nbad,stats,max_radius,nullptr);
}
M2G_API void m2g_resident_free(void* p){std::free(p);}
#endif
