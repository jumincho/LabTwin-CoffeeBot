// LabTwin. Orthographic diagnostic of the recorded state in cup coordinates.
// Three equal scales. PBF points carry integer marker identity. No interpolation,
// regeneration, surface reconstruction or inference of removed particles.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
#include <limits>
namespace {
using U=uint8_t;
constexpr float r0=24.5f, rt=32.25f, floorZ=-34.f, rimZ=39.f;
constexpr float si=.1610f,co=.98695493f;
constexpr float c=.79863551f,s=.60181502f;
struct RGB {float r,g,b;};
constexpr RGB white={224,241,246}, pale={116,190,226}, lum={255,188,129};
static inline float clamp(float x){return std::min(1.f,std::max(0.f,x));}
static inline RGB mix(RGB a,RGB b,float t){
  return {a.r+(b.r-a.r)*t,a.g+(b.g-a.g)*t,a.b+(b.b-a.b)*t};
}
static inline void emit(U* o,RGB a){
  o[0]=std::clamp(int(a.r+.5f),0,255);o[1]=std::clamp(int(a.g+.5f),0,255);o[2]=std::clamp(int(a.b+.5f),0,255);
}
static inline RGB read(U* o){return {float(o[0]),float(o[1]),float(o[2])};}
struct Glass{
 int w,h;
 float k,ox,oy;
 U* px;
 std::vector<float> depth;
 Glass(int W,int H,U *out):w(W),h(H),k(W/80.f),ox(W*.5f),oy(H*.5f+13.5f*k),px(out),depth(W*H,-1e6f){}
 // View horizontal u and vertical p. The nearest observer is at positive d.
 // Cup x = c*u+s*v, y = s*u-c*v, z = (p+si*v)/co.
 // Orthographic ray equation in mm. Clip v to the paper frustum and to
 // the observer's free-surface plane. The input remains the unmodified trace.
 void layers(float gx,float gy,float level,bool fluid,bool front){
  constexpr float beta=(rt-r0)/(rimZ-floorZ),m=beta*si/co,d=1.f-m*m;
  const float waveR=r0+beta*level;
  for(int y=0;y<h;y++){
   float p=(oy-(y+.5f))/k;
   float b0=r0+beta*(p/co-floorZ);
   float bottom=(co*floorZ-p)/si,top=(co*rimZ-p)/si;
   for(int x=0;x<w;x++){
    int j=x+y*w;U*b=px+3*j;
    float u=(x+.5f-ox)/k,g=std::abs(u);
    float det=b0*b0-d*u*u;
    float delta=std::sqrt(std::max(det,0.f));
    float low=(b0*m-delta)/d,high=(b0*m+delta)/d;
    float lo=std::max(low,bottom),hi=std::min(high,top);
    bool inside=det>=0.f&&hi>=lo;
    RGB col=front?read(b):RGB{16,29,35};
    if(inside&&!front){
      col=mix({23,42,51},{40,64,75},clamp((p+34.f)/64.f));
      if(low<bottom)col=mix(col,{115,150,160},.33f);
      float z=(p+si*lo)/co;
      if(low>=bottom&&std::abs(std::remainder(z-floorZ,10.f))<.105f)col=mix(col,pale,.29f);
    }
    if(inside&&fluid&&!front&&level>0.f){
      float a=gx*c+gy*s,e=gx*s-gy*c;
      float A=p-co*(floorZ+level+a*u/waveR),B=si-co*e/waveR;
      float l=lo,r=hi;
      if(B>1.e-6f)r=std::min(r,-A/B);
      else if(B<-1.e-6f)l=std::max(l,-A/B);
      else if(A>0.f)r=l-1.f;
      if(r>l){
        float z=(p+si*r)/co;
        bool surface=r<high-.01f;
        float glow=std::exp(-.028f*(r-l));
        float gr=clamp((z-floorZ)/std::max(2.f,level));
        col=mix({66,29,19},{151,65,27},gr*.85f+glow*.14f);
        col=mix(col,{201,122,51},glow*.52f);
        if(surface)col=mix({157,79,38},{255,185,115},clamp(.80f+.12f*u/rt-.34f*r/rt));
        float margin=level+floorZ+(u*a+r*e)/waveR-z;
        if(!surface&&margin<.52f)col=mix(col,{255,218,156},.92f);
        depth[j]=r;
      }
    }
    if(front&&inside&&high<=top){
      float z=(p+si*hi)/co,R=b0+m*hi;
      float a=(u/R+.80f)/.057f,aa=(u/R-.86f)/.031f;
      float gloss=.3f*std::exp(-a*a)+.16f*std::exp(-aa*aa);
      col=mix(col,white,gloss+.09f*std::pow(clamp(g/R),9.f));
      if(u/R<-.70f&&std::abs(std::remainder(z-floorZ,10.f))<.14f)col=mix(col,white,.87f);
    }
    if(front&&p<=co*rimZ&&p>=co*floorZ){
      float dr=g-b0/std::sqrt(d);
      if(dr>-.18f&&dr<1.13f)col=mix(col,pale,.44f);
      if(std::abs(dr-1.07f)<.14f)col=mix(col,white,.78f);
    }
    if(front&&p<co*floorZ&&p>=co*(floorZ-1.3f)-si*r0&&g<r0){
       float base=co*floorZ-si*std::sqrt(r0*r0-u*u);
       if(p>=base-1.4f&&p<base)col=mix(col,pale,.5f);
    }
    for(int t=0;t<=1;t++){
      float z=t?rimZ:floorZ,R=t?rt:r0,dist=(p-co*z)/si;
      float oval=std::sqrt(u*u+dist*dist);
      if((co*z>p)!=front)continue;
      if(oval>=R-.38f&&oval<R+1.45f)col=mix(col,white,t?.91f:.76f);
      if(g<=R+1.25f&&std::abs(p-co*z+(front?1.f:-1.f)*si*std::sqrt(std::max(0.f,R*R-u*u)))<.17f)col=mix(col,white,.84f);
    }
    emit(b,col);
   }
  }
 }
 void marble(float px_,float py_,float z,float rr){
   if(!std::isfinite(px_))return;
   float u=c*px_+s*py_,v=s*px_-c*py_,p=co*z-si*v,d=si*z+co*v;
   float cx=ox+u*k-.5f,cy=oy-p*k-.5f,r=rr*k,inv=1/r;
   if(cx<-r||cy<-r||cx>w+r||cy>h+r)return;
   bool above=z>rimZ;
   float surface=clamp((z+34.f)/42.f);
   RGB gold=above?RGB{249,105,66}:mix({154,68,28},{255,163,77},surface);
   float fog=clamp((d+22.f)*.022f);
   for(int y=std::max(0,int(cy-r));y<=std::min(h-1,int(cy+r+1));y++){
    float b=(y-cy)*inv;
    for(int x=std::max(0,int(cx-r));x<=std::min(w-1,int(cx+r+1));x++){
     float a=(x-cx)*inv,q=1.f-a*a-b*b;
     if(q<0.f)continue;
     int i=x+y*w;
     float normal=std::sqrt(q),dep=d+normal*rr;
     if(depth[i]>=dep)continue;
     depth[i]=dep;
     float light=clamp(-a*.36f-b*.66f+normal*.659f);
     float shine=clamp(-a*.198f-b*.363f+normal*.91f);
     for(int j=0;j<5;j++)shine*=shine;
     RGB col=mix({65,27,18},gold,clamp(.19f+light*.72f+fog*.17f));
     col=mix(col,{255,230,185},shine*.67f);
     emit(px+3*i,col);
    }
   }
 }
};
}
extern "C" void labvessel(int w,int h,int N,float diameter,float x,float y,float level,const float *v,U* output){
 Glass t(w,h,output);
 t.layers(x,y,level,N<0,false);
 for(int i=0;i<N;i++)t.marble(v[3*i],v[3*i+1],v[3*i+2],diameter*.466f);
 t.layers(x,y,level,false,true);
}
