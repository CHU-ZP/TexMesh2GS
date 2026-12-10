#include "native_export.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>

namespace {
struct Point { double x, y; };
using Poly = std::vector<Point>;
struct Node { int x, y; };
static inline double dot(Point a,Point b){return a.x*b.x+a.y*b.y;}
static inline Point sub(Point a,Point b){return {a.x-b.x,a.y-b.y};}
static inline double cross(Point a,Point b){return a.x*b.y-a.y*b.x;}
static void clip(const Poly& p, Point direction, double threshold, Poly& out){
    out.clear();
    if(p.empty())return;
    for(size_t i=0;i<p.size();++i){
        const Point a=p[i],b=p[(i+1)%p.size()];
        const double u=dot(a,direction)-threshold,v=dot(b,direction)-threshold;
        if(u<=0.)out.push_back(a);
        if((u<0.&&v>0.)||(v<0.&&u>0.)){
            const double z=u/(u-v);
            out.push_back({a.x+(b.x-a.x)*z,a.y+(b.y-a.y)*z});
        }
    }
}
static double area(const Poly& p){
    if(p.size()<3)return 0.;
    double sum=0.;
    for(size_t i=0;i<p.size();++i)
        sum+=cross(sub(p[i],p[0]),sub(p[(i+1)%p.size()],p[0]));
    return .5*std::abs(sum);
}
static void read_poly(const double* in,int n,Poly& p){
    p.resize(n);
    for(int i=0;i<n;++i)p[i]={in[2*i],in[2*i+1]};
}
static double clipped_area(const Poly& original,double lx,double ly,double hx,double hy,Poly& a,Poly& b){
    clip(original,{1,0},hx,a);clip(a,{-1,0},-lx,b);
    if(b.size()<3)return 0.;
    clip(b,{0,1},hy,a);clip(a,{0,-1},-ly,b);
    return area(b);
}
}
M2G_API int m2g_clip_halfplane(const double* in,int n,const double* dir,double threshold,double* out,int capacity){
    try{
        Poly p,q;read_poly(in,n,p);q.reserve(n+2);
        clip(p,{dir[0],dir[1]},threshold,q);
        if((int)q.size()>capacity)return -1;
        for(size_t i=0;i<q.size();++i){out[2*i]=q[i].x;out[2*i+1]=q[i].y;}
        return (int)q.size();
    }catch(...){return -1;}
}
M2G_API int m2g_clip_box_areas(const double* in,int n,const double* lows,const double* highs,int count,double* out){
    try{
        Poly p,a,b;read_poly(in,n,p);a.reserve(n+4);b.reserve(n+4);
        for(int i=0;i<count;++i)out[i]=clipped_area(p,lows[2*i],lows[2*i+1],highs[2*i],highs[2*i+1],a,b);
        return 0;
    }catch(...){return -1;}
}
M2G_API double m2g_polygon_area(const double* in,int n){
    try{Poly p;read_poly(in,n,p);return area(p);}catch(...){return -1.;}
}
M2G_API int m2g_polygon_moments(const double* in,int n,double* out){
    try{
        if(n<3)return -1;
        Poly p;read_poly(in,n,p);
        double mass=0.,mx=0.,my=0.;
        // Same fan triangulation and two-pass central moment as the Python implementation.
        for(int i=1;i+1<n;++i){
            double a=.5*std::abs(cross(sub(p[i],p[0]),sub(p[i+1],p[0])));
            double x=(p[0].x+p[i].x+p[i+1].x)/3.,y=(p[0].y+p[i].y+p[i+1].y)/3.;
            mass+=a;mx+=a*x;my+=a*y;
        }
        if(!(mass>0.)||!std::isfinite(mass))return -1;
        mx/=mass;my/=mass;
        double xx=0.,xy=0.,yy=0.;
        for(int i=1;i+1<n;++i){
            const Point v[3]={p[0],p[i],p[i+1]};
            double a=.5*std::abs(cross(sub(v[1],v[0]),sub(v[2],v[0])));
            double x=(v[0].x+v[1].x+v[2].x)/3.,y=(v[0].y+v[1].y+v[2].y)/3.;
            double gx=0.,gy=0.,gz=0.;
            for(Point z:v){double u=z.x-x,w=z.y-y;gx+=u*u;gy+=u*w;gz+=w*w;}
            xx+=a*(gx/12.+(x-mx)*(x-mx));
            xy+=a*(gy/12.+(x-mx)*(y-my));
            yy+=a*(gz/12.+(y-my)*(y-my));
        }
        out[0]=mass;out[1]=mx;out[2]=my;out[3]=xx/mass;out[4]=xy/mass;out[5]=yy/mass;
        return 0;
    }catch(...){return -1;}
}
M2G_API int m2g_tile_exact(const double* in,int n,const float* const* levels,const int32_t* hs,const int32_t* ws,
                               int count,int width,int height,double* out){
    try{
        std::fill(out,out+8,0.);
        if(n<3)return 0;
        Poly p,a,b;read_poly(in,n,p);
        if(area(p)<=1e-15)return 0;
        double sign=0.;
        for(int i=0;i<n;++i)sign+=cross(p[i],p[(i+1)%n]);
        if(sign<0)std::reverse(p.begin(),p.end());
        Poly normals;normals.reserve(n);
        std::vector<double> offsets;offsets.reserve(n);
        double lx=p[0].x,ly=p[0].y,hx=lx,hy=ly;
        for(int i=0;i<n;++i){
            Point v=p[i],e=sub(p[(i+1)%n],v),d={-e.y,e.x};
            normals.push_back(d);offsets.push_back(dot(d,v));
            lx=std::min(lx,v.x);ly=std::min(ly,v.y);hx=std::max(hx,v.x);hy=std::max(hy,v.y);
        }
        std::vector<Node> nodes={{0,0}},next;
        a.reserve(n+4);b.reserve(n+4);
        for(int level=count-1;level>=0&&!nodes.empty();--level){
            const int64_t block=int64_t(1)<<level;
            next.clear();
            for(Node node:nodes){
                const double x0=double(int64_t(node.x)*block),y0=double(int64_t(node.y)*block);
                const double x1=std::min(x0+block,double(width)),y1=std::min(y0+block,double(height));
                if(x1<=x0||y1<=y0||x0>hx||y0>hy||x1<lx||y1<ly)continue;
                bool hit=true,full=true;
                for(int i=0;i<n;++i){
                    const Point d=normals[i];
                    double low=d.x*(d.x>=0?x0:x1)+d.y*(d.y>=0?y0:y1)-offsets[i];
                    double high=d.x*(d.x>=0?x1:x0)+d.y*(d.y>=0?y1:y0)-offsets[i];
                    if(high<-1e-10){hit=false;break;}
                    if(low<-1e-10)full=false;
                }
                if(!hit)continue;
                if(full||level==0){
                    double box_area=(x1-x0)*(y1-y0);
                    double fraction=full?box_area:clipped_area(p,x0,y0,x1,y1,a,b);
                    double ratio=fraction/box_area;
                    const float* v=levels[level]+(int64_t(node.y)*ws[level]+node.x)*7;
                    for(int k=0;k<7;++k)out[k]+=double(v[k])*ratio;
                    out[7]+=fraction;
                }else{
                    for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
                        Node child={node.x*2+dx,node.y*2+dy};
                        if(child.x<ws[level-1]&&child.y<hs[level-1])next.push_back(child);
                    }
                }
            }
            nodes.swap(next);
        }
        return 0;
    }catch(...){return -1;}
}
