// Shared convex polygon operations. Include inside a kernel namespace.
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
