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
constexpr float radius=23.5f, floorZ=-34.f, rimZ=39.f;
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
 void layers(float gx,float gy,float level,bool fluid,bool front){
  for(int x=0;x<w;x++){
   float u=(x+.5f-ox)/k;
   float g=std::abs(u),q=std::max(0.f,radius*radius-u*u);
   float v=std::sqrt(q),vmax=std::sqrt(std::max(0.f,(radius+1.2f)*(radius+1.2f)-u*u));
   float gloss=.39f*std::exp(-2.4f*std::pow((u+18.8f)/1.52f,2.f))+.17f*std::exp(-std::pow((u-20.8f)/.7f,2.f))+.08f*std::exp(-std::pow((u+14.7f)/.44f,2.f));
   for(int y=0;y<h;y++){
    int j=x+y*w;
    U* b=px+3*j;
    float p=(oy-(y+.5f))/k;
    RGB col;
    if(!front){
      col={16,29,35};
      if(g<=radius && p<rimZ*co+si*v && p>floorZ*co-si*v){
        col=mix({23,42,51},{40,64,75},clamp((p+34.f)/64.f));
        if(p<=floorZ*co+si*v)col=mix(col,{115,150,160},.33f);
        float z=(p-si*v)/co;
        if(z>=floorZ && z<rimZ && g<radius&&std::abs(std::remainder(z-floorZ,10.f))<.105f)col=mix(col,pale,.29f);
      }
    }else{
     if(g>radius+1.75f)continue;
     col=read(b);
    }
    // Draw a clipped linear plane only for the reduced-order model. Numerical
    // volume and overflow are always read from the observer, never this diagram.
    if(fluid&&!front&&level>0.f&&g<radius){
      float a=gx*c+gy*s,e=gx*s-gy*c;
      float A=p-co*(floorZ+level+a*u/radius),B=si-co*e/radius;
      float l=std::max(-v,(co*floorZ-p)/si),r=std::min(v,(co*rimZ-p)/si);
      float test=(std::abs(B)>1.e-6f)?-A/B:0.f;
      if(B>1.e-6f)r=std::min(r,test);
      else if(B<-1.e-6f)l=std::max(l,test);
      else if(A>0.f)r=l-1.f;
      if(r>l){
        float z=(p+si*r)/co;
        bool top=r<v-.01f;
        float glow=std::exp(-.028f*(r-l));
        float high=clamp((z-floorZ)/std::max(2.f,level));
        col=mix({66,29,19},{151,65,27},high*.85f+glow*.14f);
        col=mix(col,{201,122,51},glow*.52f);
        if(top)col=mix({157,79,38},{255,185,115},clamp(.80f+.12f*u/radius-.34f*r/radius));
        float margin=(level+floorZ+u*a/radius+v*e/radius)-z;
        if(!top&&margin<.52f)col=mix(col,{255,218,156},.92f);
        depth[j]=r;
      }
    }
    float V=front?v:-v;
    if(g<=radius+1.34f){
      float z=(p+si*V)/co;
      if(front&&z<=rimZ&&z>=floorZ){
       if(g<=radius)col=mix(col,white,gloss*.68f+.095f*std::pow(g/radius,9.f));
       if(g>radius-.22f)col=mix(col,pale,.34f);
       if(std::abs(g-(radius+1.125f))<.18f)col=mix(col,white,.66f);
      }
      if(front&&p<=co*floorZ+si*vmax&&p>=co*(floorZ-1.55f)-si*vmax)col=mix(col,pale,.22f);
      for(int t=0;t<=1;t++){
        float plane=t?rimZ:floorZ;
        float oval=std::sqrt(u*u+std::pow((p-co*plane)/si,2.f));
        bool first=(co*plane>p);
        if(first!=front)continue;
        if(oval>=radius-.17f&&oval<=radius+1.24f){
          col=mix(col,{129,170,188},t?.63f:.49f);
          if(oval>radius+1.02f||oval<radius+.14f)col=mix(col,white,front?.8f:.53f);
        }
        if(g<=radius&&std::abs(z-plane)<.17f)col=mix(col,white,t?.99f:.62f);
      }
      if(front&&g<=radius&&z>=floorZ&&z<rimZ&&u<-18.f&&std::abs(std::remainder(z-floorZ,10.f))<.145f)col=mix(col,white,.88f);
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
