// Native export of measured Gaussian fields, SPZ 3, geometric round-trip audit.
// Build with C++17, Niantic spz, zlib + libzstd. All input fields are little endian.
#include "load-spz.h"
#include <array>
#include <algorithm>
#include <fstream>
#include <cmath>
#include <iostream>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <numeric>
#include <iomanip>
using std::vector; using std::string;
constexpr float SH0 = 0.28209479177387814f;
using Cloud=spz::GaussianCloud;
double magnitude(const float* x,int n){return std::sqrt(std::inner_product(x,x+n,x,0.));}
static uint64_t spread(uint32_t v){
 uint64_t x=v&0x1fffff;
 x=(x|(x<<32))&0x1f00000000ffff;
 x=(x|(x<<16))&0x1f0000ff0000ff;
 x=(x|(x<<8))&0x100f00f00f00f00f;
 x=(x|(x<<4))&0x10c30c30c30c30c3;
 return (x|(x<<2))&0x1249249249249249;
}
uint64_t morton(const float *p){
 auto enc=[](float x){return spread(uint32_t(std::clamp((x+20.f)*32768.f,0.f,2097151.f)));};
 return enc(p[0])|(enc(p[1])<<1)|(enc(p[2])<<2);
}
struct Row {uint32_t index;uint64_t code;float significance;};
void audit(const Cloud& before,const string& filename,std::ostream& report){
 spz::UnpackOptions u;u.to=spz::CoordinateSystem::RUB;
 Cloud after=spz::loadSpz(filename,u);
 size_t n=before.numPoints;
 if(after.numPoints!=int(n) || before.shDegree!=after.shDegree)throw std::runtime_error("archive load mismatch");
 double maxDistance=0.,sse=0.,rc=0.,ra=0.,angular=0.;
 for(size_t i=0;i<n;i++){
  double d=0.;
  for(size_t k=i*3;k<(i+1)*3;k++){
   d+=std::pow(before.positions[k]-after.positions[k],2);
   rc+=std::abs(after.colors[k]-before.colors[k])*SH0;
  }
  maxDistance=std::max(maxDistance,std::sqrt(d));sse+=d;
  double dp=std::inner_product(before.rotations.begin()+4*i,before.rotations.begin()+4*i+4,after.rotations.begin()+4*i,0.);
  angular+=2.*std::acos(std::min(1.,std::abs(dp)));
  auto sigmoid=[](float x){return 1./(1.+std::exp(-x));};
  ra+=std::abs(sigmoid(after.alphas[i])-sigmoid(before.alphas[i]));
 }
 if(maxDistance>.00035)throw std::runtime_error("inconsistent coordinate conversion");
 std::ifstream f(filename,std::ios::binary|std::ios::ate);
 report<<"{\"n\":"<<n<<",\"sh_degree\":"<<before.shDegree<<",\"bytes\":"<<f.tellg()<<",\"position_rmse_mm\":"<<1000.*std::sqrt(sse/n)
       <<",\"position_max_mm\":"<<maxDistance*1000.<<",\"opacity_mae\":"<<ra/n<<",\"dc_mae\":"<<rc/(3*n)<<",\"rotation_mean_deg\":"<<angular/n*57.295779513<<"}";
}
int main(int argc,char** argv) try {
 if(argc!=3)throw std::runtime_error("Usage: export_field INPUT.buf OUTPUT_STEM");
 std::ifstream f(argv[1],std::ios::binary);
 uint32_t n=0,k=0;f.read(reinterpret_cast<char*>(&n),4);f.read(reinterpret_cast<char*>(&k),4);
 if(!n||n>10000000||k<14||k>86)throw std::runtime_error("invalid field shape");
 int sh=int(std::lround(std::sqrt(1.+(k-14)/3.)))-1;
 if(14+3*((sh+1)*(sh+1)-1)!=int(k))throw std::runtime_error("invalid SH layout");
 vector<float> data(n*k);f.read(reinterpret_cast<char*>(data.data()),4*n*k);
 if(!f||f.peek()!=std::char_traits<char>::eof())throw std::runtime_error("invalid byte count");
 vector<Row> rows;
 for(uint32_t i=0;i<n;i++){
  const float* p=&data[k*i];
  for(uint32_t j=0;j<k;j++)if(!std::isfinite(p[j]))throw std::runtime_error("non-finite source");
  if(magnitude(p+6,4)<1.e-9)throw std::runtime_error("invalid quaternion");
  float l=std::max({p[3],p[4],p[5]});
  // Compression order matches spatial neighbourhoods, not the opacity order on screen.
  float score=std::clamp(l,-6.6f,-3.f)-std::log1p(std::exp(-p[10]));
  rows.push_back({i,morton(p),score});
 }
 std::ofstream report(string(argv[2])+".json");report<<std::setprecision(9)<<"{\"input\":"<<n;
 for(int level=0;level<2;level++){
  if(level){
    // Optional low-spec mode. Mix coverage and footprint ranking in each spatial block.
    vector<Row> compact;
    for(size_t i=0;i<rows.size();i+=16){
     auto first=rows.begin()+i,last=rows.begin()+std::min(i+16,rows.size());
     size_t keep=std::min<size_t>(last-first,7);
     std::stable_sort(first,last,[](const Row&a,const Row&b){return a.significance>b.significance;});
     compact.insert(compact.end(),first,first+keep);
    }
    rows.swap(compact);
  }
  std::sort(rows.begin(),rows.end(),[](const Row&a,const Row&b){return a.code==b.code?a.index<b.index:a.code<b.code;});
  Cloud c;c.numPoints=rows.size();c.shDegree=level?0:sh;
  auto add=[](vector<float>&v, const float*p,size_t m){v.insert(v.end(),p,p+m);};
  for(auto&row:rows){
   auto p=&data[k*row.index];
   add(c.positions,p,3);
   for(int j=0;j<3;j++){
    c.scales.push_back(std::clamp(p[3+j],-10.0f,-1.38629436f));
    c.colors.push_back((std::clamp(p[11+j],0.f,1.f)-.5f)/SH0);
   }
   float inv=1./magnitude(p+6,4);
   for(int j:{7,8,9,6})c.rotations.push_back(p[j]*inv);
   c.alphas.push_back(p[10]);
   if(c.shDegree)add(c.sh,p+14,k-14);
  }
  spz::PackOptions op;op.version=3;op.from=spz::CoordinateSystem::RUB;
  // Data is kept in the same physical XYZ frame. Rotate the camera, not the field.
  string path=string(argv[2])+(level?"_lite":"")+".spz";
  if(!spz::saveSpz(c,op,path))throw std::runtime_error("cannot save SPZ");
  report<<(level?",\"lite\":":",\"full\":");audit(c,path,report);
  std::cout<<path<<" "<<c.numPoints<<"\n";
 }
 report<<"}\n";return 0;
} catch (const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
