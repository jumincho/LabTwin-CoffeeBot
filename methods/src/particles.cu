// GPU liquid audit. Following Macklin & Mueller (2013), using a unilateral
// density projection and XSPH viscosity. A rigid vessel is prescribed by recorded
// positions and unit quaternions. No input from the analytical spill measurement.
// Simulation units: particle spacing and one solver substep. Launch one or more cups.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
static constexpr int BLOCK=128, SX=16,SY=16,SZ=32,NC=SX*SY*SZ, MAXN=384;
static constexpr float h=2.0f, invh=1.f/h;
static constexpr float poly=315.f/(64.f*3.14159265f*h*h*h);
static constexpr float spiky=-45.f/(3.14159265f*h*h*h*h);
using V=float3;
__device__ __forceinline__ V v(float x,float y,float z){return make_float3(x,y,z);}
__device__ __forceinline__ V get(float4 x){return v(x.x,x.y,x.z);}
__device__ __forceinline__ V operator+(V a,V b){return v(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ __forceinline__ V operator-(V a,V b){return v(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ __forceinline__ V operator*(V a,float f){return v(a.x*f,a.y*f,a.z*f);}
__device__ __forceinline__ float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ __forceinline__ float sq(V a){return dot(a,a);}
__device__ __forceinline__ float4 pack(V p,float w){return make_float4(p.x,p.y,p.z,w);}
__device__ __forceinline__ V row(const float *a){return v(a[0],a[1],a[2]);}
__device__ __forceinline__ V mul(const float* A,V x){return v(dot(row(A),x),dot(row(A+3),x),dot(row(A+6),x));}
__device__ __forceinline__ float W(float r2){
    float t=fmaxf(1.f-r2*invh*invh,0.f);return poly*t*t*t;
}
__device__ __forceinline__ V grad(V r,float s){
    const float d=sqrtf(s+1.e-11f);const float u=fmaxf(1.f-d*invh,0.f);
    return r*(spiky*u*u/d);
}
__device__ __forceinline__ int grid(V p){
    int x=max(1,min(SX-2, int(floorf(p.x/2.42f))+8));
    int y=max(1,min(SY-2, int(floorf(p.y/2.42f))+8));
    int z=max(1,min(SZ-2, int(floorf(p.z/2.42f))+12));
    return x+SX*(y+SY*z);
}
struct Model{
    int N,F;float radius,bottom,top,relax,eps,visc,density,capillary,wettability;
};
__device__ __forceinline__ V project(V p,Model m){
    p.z=fmaxf(p.z,m.bottom+.42f);
    if(p.z<m.top){
        float scale=fminf(1.f,(m.radius-.42f)*rsqrtf(fmaxf(1.e-7f,p.x*p.x+p.y*p.y)));
        p.x*=scale;p.y*=scale;
    }
    return p;
}
__device__ __forceinline__ bool outside(V p,Model m){
    return (p.z>m.top-.02f && p.x*p.x+p.y*p.y>m.radius*m.radius) || (p.z>m.top+m.radius);
}
__global__ void predict(float4* P,V *prev,V *vel,int *list,int *heads,const float *A,Model m,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    float4 q=P[i];if(q.w<.5f)return;
    int b=i/m.N;A+=15*b;
    // Express the previous inertial position relative to the new moving cup frame.
    V old=mul(A,get(q))-row(A+9);prev[i]=old;
    V xy=get(q);
    if(q.w<1.5f){
        xy=old+mul(A,vel[i])+row(A+12);
        if(outside(xy,m)){P[i].w=0.f;return;}
        xy=project(xy,m);
        P[i]=pack(xy,1.f);
    }else vel[i]=xy-old;
    list[i]=atomicExch(heads+b*NC+grid(xy),i);
}
__global__ void neighborhood(const float4* P,int* sizes,int* neighbors,const int* next,const int* heads,int* lost,Model m,int NF){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=NF)return;
    int b=k/m.F;int i=k+b*(m.N-m.F);
    if(P[i].w==0.f){sizes[k]=0;return;}
    V p=get(P[i]);int base=b*NC+grid(p);int num=0;
    for(int jz=-1;jz<=1;jz++)for(int jy=-1;jy<=1;jy++)for(int jx=-1;jx<=1;jx++){
        int c=base+jx+SX*(jy+SY*jz);
        for(int j=heads[c];j!=-1;j=next[j]){
            if(i==j)continue;
            if(sq(p-get(P[j]))<2.39f*2.39f){
                if(num<MAXN)neighbors[num*NF+k]=j;
                ++num;
            }
        }
    }
    if(num>MAXN)atomicAdd(lost+b,1);
    sizes[k]=min(MAXN,num);
}
__global__ void lambda_p(const float4* P,const int* sizes,const int* neighbors,float *l,float* density,Model m,int NF){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=NF)return;
    int i=k+(k/m.F)*(m.N-m.F);
    if(P[i].w==0.f){l[i]=0.f;return;}
    V p=get(P[i]),all=v(0,0,0);float denom=0.f;float rho=poly;
    int n=sizes[k];
    for(int u=0;u<n;++u){
        int j=neighbors[u*NF+k];float4 q=P[j];
        V d=p-get(q);float r2=sq(d);
        rho+=W(r2);
        V g=grad(d,r2);all=all+g;
        denom+=(q.w<1.5f)?sq(g):0.f;
    }
    density[k]=rho;
    l[i]=-fmaxf(rho-m.density,0.f)/(denom+sq(all)+m.eps);
}
__global__ void shift(const float4* P,float4 *Q,const int* sizes,const int* neighbors,const float* l,Model m,int NF){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=NF)return;
    int i=k+(k/m.F)*(m.N-m.F);
    if(P[i].w==0.f){Q[i]=P[i];return;}
    V p=get(P[i]);float li=l[i];V pstep=v(0,0,0);
    int n=sizes[k];
    for(int u=0;u<n;++u){
        int j=neighbors[u*NF+k];
        V d=p-get(P[j]);float r2=sq(d);
        pstep=pstep+grad(d,r2)*(li+l[j]);
    }
    float scale=fminf(m.relax,.19f*rsqrtf(fmaxf(sq(pstep),1.e-10f)));
    Q[i]=pack(project(p+pstep*scale,m),1.f);
}
__global__ void velocity(float4 *p,const V *prev,V *vel,int *bad,Model m,int NF){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=NF)return;
    int b=k/m.F,i=k+b*(m.N-m.F);
    if(p[i].w<.5f)return;
    V t=get(p[i]);V z=t-prev[i];
    if(!isfinite(sq(z))){atomicAdd(bad+b,1);p[i].w=0.f;return;}
    vel[i]=z;
}
__global__ void xsph(const float4 *P,const V *vel,V *final,const int* sizes,const int* neighbors,Model m,int NF){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=NF)return;
    int i=k+(k/m.F)*(m.N-m.F);if(P[i].w==0.f)return;
    V p=get(P[i]),a=vel[i],du=v(0,0,0),pull=v(0,0,0);
    int n=sizes[k];
    for(int u=0;u<n;++u){
        int j=neighbors[u*NF+k];
        V dir=get(P[j])-p;
        float r2=sq(dir),w=W(r2);
        du=du+(vel[j]-a)*w;
        // Conservative pair potential -beta*(1-(r/2)^2)^4 within 2 spacings.
        // A planar cleavage in a continuum costs 2*sigma. Discrete errors are
        // assessed on a zero-g drop, independently of the transport benchmark.
        if(m.capillary>0 && P[j].w>0)
            pull=pull+dir*(w*(P[j].w<1.5f?1.f:m.wettability));
    }
    final[i]=a+du*m.visc;
    if(m.capillary>0)final[i]=final[i]+pull*(m.capillary/poly);
}
__global__ void audit(const float4 *P,const V* vel,const float* rho,float *out,Model m,int NF){
    // One block per beaker. The count and the centroid use every active marker.
    int b=blockIdx.x,u=threadIdx.x;
    float a[10]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,-1000.f,-1000.f};
    for(int k=u;k<m.F;k+=BLOCK){
        int i=b*m.N+k;float4 p=P[i];if(p.w==0.f)continue;
        float r=p.x*p.x+p.y*p.y;
        a[0]+=1.f;a[1]+=p.x;a[2]+=p.y;a[3]+=p.z;
        a[4]+=rho[b*m.F+k];a[5]+=sq(vel[i]);a[6]+=(p.z>=m.top);
        a[7]+=(p.z>m.top-.45f && r>(m.radius-1.5f)*(m.radius-1.5f));
        a[8]=fmaxf(a[8],p.z);
        if(r>(m.radius-1.5f)*(m.radius-1.5f))a[9]=fmaxf(a[9],p.z);
    }
    __shared__ float s[10][BLOCK];
    for(int i=0;i<10;++i)s[i][u]=a[i];__syncthreads();
    for(int w=BLOCK/2;w>0;w/=2){
        if(u<w){
            for(int i=0;i<8;i++)s[i][u]+=s[i][u+w];
            for(int i=8;i<10;i++)s[i][u]=fmaxf(s[i][u],s[i][u+w]);
        }
        __syncthreads();
    }
    if(!u)for(int i=0;i<10;i++)out[10*b+i]=s[i][0];
}

#ifdef RAYLEIGH_KICK
// Excite only the l=2 mode of a stationary droplet for a diagnostic run.
// This code is not built into the beaker solver.
__global__ void excite(const float4* P,V* vel,int count,int F,float kick){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
    V pos=get(P[i]);
    float s=(i/F%2 ? -1.f:1.f)*kick;
    vel[i]=vel[i]+v(-.5f*s*pos.x,-.5f*s*pos.y,s*pos.z);
}
#endif
#define CHECK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"%s line %d\n",cudaGetErrorString(e),__LINE__);return (int)e;}}while(0)
#define ALLOC(p,n) CHECK(cudaMalloc((void**)(&p),size_t(n)*sizeof(*p)))
#define CLEAR(p,n) CHECK(cudaMemset(p,0,size_t(n)*sizeof(*p)))
#define BLOCKS(n) (((n)+BLOCK-1)/BLOCK)
extern "C" int liquid(int B,int N,int F,int steps,int iterations,int stride,int frame_every,int selected,
        float d,float relax,float eps,float viscosity,float rho0,float capillary,float wettability,float *initial,float *frames,float *measured,
        int *faults,float *trajectory,int *capture_ids){
    Model m={N,F,23.5f/d,-34.f/d,39.f/d,relax,eps,viscosity,rho0,capillary,wettability};
    int count=B*N,NF=B*F;
    float4 *P,*Q;V *V0,*V1,*start;int *next,*heads,*neighbors,*sizes,*lost,*bad;
    float *L,*density,*A,*out;
    ALLOC(P,count);ALLOC(Q,count);ALLOC(V0,count);ALLOC(V1,count);ALLOC(start,count);
    ALLOC(next,count);ALLOC(heads,B*NC);ALLOC(neighbors,MAXN*NF);ALLOC(sizes,NF);ALLOC(lost,B);ALLOC(bad,B);
    ALLOC(L,count);ALLOC(density,NF);ALLOC(A,size_t(15)*B*steps);ALLOC(out,size_t(10)*B*(steps/stride));
    CLEAR(V0,count);CLEAR(V1,count);CLEAR(L,count);CLEAR(lost,B);CLEAR(bad,B);
    CHECK(cudaMemcpy(P,initial,count*sizeof(float4),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(Q,initial,count*sizeof(float4),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(A,frames,size_t(15)*B*steps*sizeof(float),cudaMemcpyHostToDevice));
    for(int t=0;t<steps;t++){
#ifdef RAYLEIGH_KICK
        if(N==F && t==200*stride)excite<<<BLOCKS(count),BLOCK>>>(P,V0,count,F,.005f*2.f/stride);
#endif
        CHECK(cudaMemset(heads,0xff,B*NC*sizeof(int)));
        predict<<<BLOCKS(count),BLOCK>>>(P,start,V0,next,heads,A+size_t(t)*B*15,m,count);
        neighborhood<<<BLOCKS(NF),BLOCK>>>(P,sizes,neighbors,next,heads,lost,m,NF);
        for(int r=0;r<iterations;r++){
            lambda_p<<<BLOCKS(NF),BLOCK>>>(P,sizes,neighbors,L,density,m,NF);
            shift<<<BLOCKS(NF),BLOCK>>>(P,Q,sizes,neighbors,L,m,NF);
            float4 *tmp=P;P=Q;Q=tmp;
        }
        velocity<<<BLOCKS(NF),BLOCK>>>(P,start,V0,bad,m,NF);
        xsph<<<BLOCKS(NF),BLOCK>>>(P,V0,V1,sizes,neighbors,m,NF);
        V *v=V0;V0=V1;V1=v;
        if((t+1)%stride==0)audit<<<B,BLOCK>>>(P,V0,density,out+size_t(t/stride)*B*10,m,NF);
        if(frame_every>0 && (t+1)%frame_every==0){
            for(int k=0;k<selected;k++){
                size_t idx=(size_t(t/frame_every)*selected+k)*F;
                CHECK(cudaMemcpy(trajectory+idx*4,P+capture_ids[k]*N,size_t(F)*sizeof(float4),cudaMemcpyDeviceToHost));
            }
        }
        if(t%512==0){
            CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
            if(t%4096==0) { printf("FLUID t=%d/%d cups=%d simulated=%d markers_per_cup=%d\n",t,steps,B,F,N);fflush(stdout); }
        }
    }
    CHECK(cudaGetLastError());CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(measured,out,size_t(steps/stride)*B*10*sizeof(float),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(faults,lost,B*sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(faults+B,bad,B*sizeof(int),cudaMemcpyDeviceToHost));
    cudaFree(P);cudaFree(Q);cudaFree(V0);cudaFree(V1);cudaFree(start);cudaFree(next);cudaFree(heads);
    cudaFree(neighbors);cudaFree(sizes);cudaFree(lost);cudaFree(bad);cudaFree(L);cudaFree(density);cudaFree(A);cudaFree(out);
    return 0;
}
