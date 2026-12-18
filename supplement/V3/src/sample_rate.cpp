// Independent double-precision, causal replay of the live two-axis liquid observer.
// No smoothing or interpolation. The initial level and angular modes are observed at lift.
// Each final short interval is integrated to the actual last sample, including phase offsets.
#include <cmath>
#include <algorithm>
#include <array>
#include <cstddef>
using Vec=std::array<double,3>;
struct Basis {
  double q[3][3];
  explicit Basis(const float* p){
    double x=p[3],y=p[4],z=p[5],w=p[6];
    q[0][0]=1-2*(y*y+z*z);q[0][1]=2*(x*y-w*z);q[0][2]=2*(x*z+w*y);
    q[1][0]=2*(x*y+w*z);q[1][1]=1-2*(x*x+z*z);q[1][2]=2*(y*z-w*x);
    q[2][0]=2*(x*z-w*y);q[2][1]=2*(y*z+w*x);q[2][2]=1-2*(x*x+y*y);
  }
};
static inline void rotate(double &x,double &y,double c,double s){
  double a=x*c-y*s;y=x*s+y*c;x=a;
}
extern "C" void modal(const float* paths,const float* prev,const float* obs,int n,int steps,
                      int every,int shift,double damping,int rest,double* summary,float* traces) {
 constexpr double r=.0235,G=9.81,height=.073,pi=3.14159265358979323846,k=1.84118378/r,area=pi*r*r;
 double dirs[24];
 for(int i=0;i<24;i++)dirs[i]=std::cos(2*pi*i/24);
 #pragma omp parallel for schedule(static) num_threads(3)
 for(int b=0;b<n;b++){
   const float *start=paths+size_t(b)*steps*7,*p=start;
   const float *base=obs+b*8;
   Vec v;
   for(int i=0;i<3;i++)v[i]=rest?0.:(p[i]-prev[b*3+i])/.02;
   double ex=rest?0.:base[0],ey=rest?0.:base[1],rx=rest?0.:base[2],ry=rest?0.:base[3];
   double h=base[4],loss=base[6],peak=0.,first=-1.,margin=1.,maxacc=0.,t_peak=0.,maxs=0.;
   Basis before(p);
   int j=0,s=shift>0?shift:every;
   while(j<steps-1){
     int i=std::min(s,steps-1);
     double dt=(i-j)*.005;
     const float *next=start+7*i;
     Basis now(next);
     Vec local={0,0,0};
     double cc=0.,ss=0.,ac=0.,sp=0.;
     for(int z=0;z<3;z++){
       double u=double(next[z]-p[z])/dt;
       double a=(u-v[z])/dt;
       v[z]=u;ac+=a*a;sp+=u*u;
       for(int l=0;l<3;l++)local[l]+=((z==2?-G:0.)-a)*now.q[z][l];
       cc+=now.q[z][0]*before.q[z][0]+now.q[z][1]*before.q[z][1];
       ss+=now.q[z][1]*before.q[z][0]-now.q[z][0]*before.q[z][1];
     }
     maxacc=std::max(maxacc,ac);maxs=std::max(maxs,sp);
     double norm=std::sqrt(std::max(cc*cc+ss*ss,1e-9));
     rotate(ex,ey,cc/norm,ss/norm);rotate(rx,ry,cc/norm,ss/norm);
     double wn2=G*k*std::tanh(k*std::max(h,.0002)),d=damping*std::sqrt(wn2);
     double wd=std::sqrt(std::max(.0001,wn2-d*d)),decay=std::exp(-d*dt);
     double scale=r/std::max(-local[2],.36*G);
     double g0=scale*local[0],g1=scale*local[1];
     double sat=2*r/std::max(2*r,std::sqrt(g0*g0+g1*g1));g0*=sat;g1*=sat;
     double c=decay*std::cos(wd*dt),f=decay*std::sin(wd*dt)/wd;
     auto update=[&](double &eta,double &rate,double equilibrium){
         double x=eta-equilibrium;
         eta=equilibrium+c*x+f*(rate+d*x);
         rate=c*rate-f*(wn2*x+d*rate);
     };
     update(ex,rx,g0); update(ey,ry,g1);
     double magnitude=std::sqrt(ex*ex+ey*ey);
     double gap=height-h-magnitude;
     double flux=0.;
     if(gap<0.)for(double v_:dirs){
       double a=std::max(0.,h+magnitude*v_-height);
       flux+=a*std::sqrt(a);
     }
     flux*=2./3*.61*std::sqrt(2*G)*(2*pi*r)/24;
     double tilt=std::acos(std::clamp(now.q[2][2],-1.,1.));
     double drainage=h*area*std::clamp((tilt-1.05)*6.,0.,8.);
     double dv=std::min(area*h,dt*std::max(drainage,flux));
     h=std::max(0.,h-dv/area);loss+=dv*1e6;
     if(h<=.0002)ex=ey=rx=ry=0.;
     if(h>.0002&&magnitude>peak){peak=magnitude;t_peak=i*.005;}
     margin=std::min(margin,gap);
     if(first<0.&&loss>.001)first=i*.005;
     if(traces){
       float *u=traces+size_t(b)*steps*6+6*i;
       u[0]=ex;u[1]=ey;u[2]=h;u[3]=gap;u[4]=loss;u[5]=std::sqrt(ac);
     }
     p=next;before=now;j=i;s+=every;
   }
   double *dst=summary+b*7;
   dst[0]=loss;dst[1]=peak*1000;dst[2]=margin*1000;dst[3]=first;
   dst[4]=t_peak;dst[5]=std::sqrt(maxacc);dst[6]=std::sqrt(maxs);
 }
}
