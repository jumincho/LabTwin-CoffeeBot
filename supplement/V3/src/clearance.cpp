// Offline clearance of the prescribed scene objects against each other and
// the copied 3D room. No simulated robot state is used. Distances in metres.
#include <algorithm>
#include <cmath>
#include <vector>
namespace lab_audit {
using std::max;using std::min;using std::abs;
constexpr double inf=1e4;
struct Box{
  double x,y,z,a,b,c,st,ct;
  Box(double u,double v,double h,double ax,double ay,double az,double ang):
        x(u),y(v),z(h),a(ax),b(ay),c(az),st(std::sin(ang)),ct(std::cos(ang)){}
  explicit Box(const double* t):Box(t[0],t[1],t[2],t[3],t[4],t[5],t[6]){}
  Box translated(double px,double py,double theta)const{
    double co=std::cos(theta),si=std::sin(theta);
    Box w=*this;
    w.x=px+x*co-y*si;w.y=py+x*si+y*co;w.st=st*co+ct*si;w.ct=ct*co-st*si;return w;
  }
};
struct Capsule{double x,y,r,z,h;bool live;};
inline double sq(double x){return x*x;}
inline double gap(const Capsule& p,const Box& o){
 if(!p.live)return inf;
 double dx=p.x-o.x,dy=p.y-o.y;
 double zx=max(0.,abs(p.z-o.z)-p.h-o.c);
 double ax=max(0.,abs(dx*o.ct+dy*o.st)-o.a);
 double ay=max(0.,abs(-dx*o.st+dy*o.ct)-o.b);
 return std::sqrt(sq(zx)+sq(ax)+sq(ay))-p.r;
}
inline double sep(const Box& a,const Box& b){
 // Largest separating-axis gap. For a positive gap this is a lower bound
 // on the Euclidean gap. A negative gap denotes overlap on every axis.
 double dx=a.x-b.x,dy=a.y-b.y;
 double co=abs(a.ct*b.ct+a.st*b.st),si=abs(a.st*b.ct-a.ct*b.st);
 double ax=abs(dx*a.ct+dy*a.st)-a.a-co*b.a-si*b.b;
 double ay=abs(-dx*a.st+dy*a.ct)-a.b-si*b.a-co*b.b;
 double bx=abs(dx*b.ct+dy*b.st)-b.a-co*a.a-si*a.b;
 double by=abs(-dx*b.st+dy*b.ct)-b.b-si*a.a-co*a.b;
 double z=abs(a.z-b.z)-a.c-b.c;
 return max(z,max(max(ax,ay),max(bx,by)));
}
inline void note(double* w,int t,int obj,int part,double d){
 if(d<w[0]){w[0]=d;w[1]=t;w[2]=obj;w[3]=part;}
}
struct Nearby{
 int i;
 Box a;
 double u,v;
 Nearby(int j,const Box& o):i(j),a(o),u(abs(o.a*o.ct)+abs(o.b*o.st)),v(abs(o.a*o.st)+abs(o.b*o.ct)){}
};
}
using namespace lab_audit;
extern "C" void labclear(int n,int T,int m,const double* world,const double* seat,const float* trajectory,
                        const int* active,double* results){
 std::vector<Nearby> human,door,chair;std::vector<Box> parts;
 for(int i=0;i<m;i++){
   Box w(world+7*i);Nearby b(i,w);
   if(w.z+w.c<1e-5)continue; // support floors
   if(w.x-b.u<4.3 && w.y+b.v>1.2 && w.y-b.v<8.35 && w.z-w.c<2.1)human.push_back(b);
   if(w.x-b.u<1.53 && w.y+b.v>5.75 && w.y-b.v<7.7 && w.z-w.c<2.4)door.push_back(b);
   if(w.x-b.u<4.45 && w.x+b.u>1.51 && w.y-b.v<3.2 && w.z-w.c<1.42)chair.push_back(b);
 }
 for(int i=0;i<4;i++)parts.push_back(Box(seat+7*i));
 for(int k=0;k<n;k++){
   double *a=results+k*4*9;
   auto liveA=active[2*k],liveB=active[2*k+1];

   for(int j=0;j<T;j++){
     const float* p=trajectory+10*(k*T+j);
     bool ch=j==0||p[4]!=p[-6]||p[5]!=p[-5]||p[6]!=p[-4];
     bool dr=j==0||p[9]!=p[-1];
     bool ca=j==0||(liveA&&(p[0]!=p[-10]||p[1]!=p[-9]));
     bool cb=j==0||(liveB&&(p[2]!=p[-8]||p[3]!=p[-7]));
     if(!(ca||cb||ch||dr))continue;
     Capsule u[2]={{p[0],p[1],.254,.86,1.205/2,bool(liveA)},{p[2],p[3],.24,.84,1.18/2,bool(liveB)}};
     Box d(p[7],p[8],1.018,.0215,.428,2.025/2,-p[9]);
     if(ca||cb)for(int u0=0;u0<2;u0++)if(u[u0].live&&(u0?cb:ca)){
       for(auto& w:human){
          if(abs(w.a.x-u[u0].x)>w.u+.75||abs(w.a.y-u[u0].y)>w.v+.75)continue;
          note(a+4*u0,j,w.i,-1,gap(u[u0],w.a));
       }
     }
     if(liveA&&liveB&&(ca||cb))note(a+8,j,-1,-1,std::hypot(u[0].x-u[1].x,u[0].y-u[1].y)-.494);
     for(int b=0;b<2;b++)if(u[b].live&&(dr||(b?cb:ca)))note(a+12+4*b,j,-1,-1,gap(u[b],d));
     if(dr)for(auto& w:door)note(a+28,j,w.i,-1,sep(d,w.a));
     if(ch||ca||cb)for(int e=0;e<4;e++){
        auto r=parts[e].translated(p[4],p[5],p[6]);
        if(ch)for(auto& w:chair)note(a+32,j,w.i,e,sep(r,w.a));
        for(int b=0;b<2;b++)if(u[b].live&&(ch||(b?cb:ca)))note(a+20+4*b,j,-1,e,gap(u[b],r));
     }

   }
 }
}
