#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination_clamp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <thread>
// A/B-schakelaars ronde 1, zie FABLE-REPORT.md. Referentiegedrag: 0/0/1/5/72.
#ifndef CMFD_COPY_STREAM
#define CMFD_COPY_STREAM 1
#endif
// Only change how the host waits for a consumed upload slot. See CODEX-REPORT.md.
#ifndef CMFD_BLOCK_USED
#define CMFD_BLOCK_USED 1
#endif
#if CMFD_BLOCK_USED != 0 && CMFD_BLOCK_USED != 1
#error "CMFD_BLOCK_USED must be 0 or 1"
#endif
#ifndef CMFD_FRONT_RESIDENT
#define CMFD_FRONT_RESIDENT 1
#endif
#ifndef CMFD_STORE_ALL_RESULTS
#define CMFD_STORE_ALL_RESULTS 0
#endif
#ifndef CMFD_GEMM_STAGES
#define CMFD_GEMM_STAGES 5
#endif
// Pack only the weight operand into contiguous 128x64 panels at bank creation.
#ifndef CMFD_WEIGHT_PANELS
#define CMFD_WEIGHT_PANELS 0
#endif
#if CMFD_WEIGHT_PANELS != 0 && CMFD_WEIGHT_PANELS != 1
#error "CMFD_WEIGHT_PANELS must be 0 or 1"
#endif
#if CMFD_WEIGHT_PANELS
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/kernel/gemm.h>
#include <cutlass/gemm/threadblock/mma_multistage.h>
#endif
#ifndef CMFD_MAX_CACHE_CHUNKS
#define CMFD_MAX_CACHE_CHUNKS 70  // Production cap, 4480 MiB before adaptive guards.
#endif
// A/B switches round 2, see ROUND2-REPORT.md. Production (round 1) behaviour: CMFD_EPILOGUE=0.
// CMFD_EPILOGUE   1: epilogue32 (128x32 tile, 16-byte loads, full-line 4-byte stores)
//                 0: production cutlass_tiled<8> + per-layer build_masks
// CMFD_MONT_CUBE  1: exact 32-bit signed Montgomery cube   0: reference 64-bit cube16 (inside epilogue32)
// CMFD_MASKS_ONCE 1: compact mask tables for all layers built once per batch
//                 0: compact table rebuilt by one small launch per layer
// CMFD_XCHECK     1: startup check, epilogue32 vs reference kernel, every byte, B1/B4/B8
// CMFD_PROFILE    1: print GEMM/epilogue split after the bank is ready (diagnostic builds only)
#ifndef CMFD_EPILOGUE
#define CMFD_EPILOGUE 1
#endif
#ifndef CMFD_MONT_CUBE
#define CMFD_MONT_CUBE 1
#endif
#ifndef CMFD_MASKS_ONCE
#define CMFD_MASKS_ONCE 1
#endif
#ifndef CMFD_XCHECK
#define CMFD_XCHECK 1
#endif
#ifndef CMFD_PROFILE
#define CMFD_PROFILE 0
#endif
#if CMFD_PROFILE
#include <time.h>
#endif
#ifndef CMFD_STATIC_SELFTEST
#define CMFD_STATIC_SELFTEST 1
#endif
// Store a single unmasked Montgomery residue per logical output.
#ifndef CMFD_FOLD_SUMS
#define CMFD_FOLD_SUMS 0
#endif
#if CMFD_FOLD_SUMS != 0 && CMFD_FOLD_SUMS != 1
#error "CMFD_FOLD_SUMS must be 0 or 1"
#endif
#if CMFD_FOLD_SUMS && (!CMFD_WEIGHT_PANELS || !CMFD_EPILOGUE || !CMFD_MONT_CUBE || !CMFD_MASKS_ONCE || !CMFD_XCHECK || !CMFD_STATIC_SELFTEST)
#error "Folded sums require packed production settings and all startup checks"
#endif
// Experimental. Change the private producer/consumer scale only.
#ifndef CMFD_FOLD24
#define CMFD_FOLD24 0
#endif
#if CMFD_FOLD24 != 0 && CMFD_FOLD24 != 1
#error "CMFD_FOLD24 must be 0 or 1"
#endif
#if CMFD_FOLD24 && !CMFD_FOLD_SUMS
#error "CMFD_FOLD24 requires CMFD_FOLD_SUMS and its production checks"
#endif
// Experimental inter-layer layout. Only the Fold24 path uses these x bytes.
#ifndef CMFD_X_PANELS
#define CMFD_X_PANELS 0
#endif
#if CMFD_X_PANELS != 0 && CMFD_X_PANELS != 1
#error "CMFD_X_PANELS must be 0 or 1"
#endif
#if CMFD_X_PANELS && !CMFD_FOLD24
#error "CMFD_X_PANELS requires Fold24 and all of its production checks"
#endif
#ifndef CMFD_CTA_CYCLIC
#define CMFD_CTA_CYCLIC 0
#endif
#if CMFD_CTA_CYCLIC != 0 && CMFD_CTA_CYCLIC != 1
#error "CMFD_CTA_CYCLIC must be 0 or 1"
#endif
#if CMFD_CTA_CYCLIC && !CMFD_X_PANELS
#error "CMFD_CTA_CYCLIC requires XPanels and its Fold24 checks"
#endif
using Clock=std::chrono::steady_clock;
// Diagnose-watchdog: meldt alleen in welke fase de worker hangt. Geen retry,
// geen verlenging: de timeout van de Python-kant blijft ongewijzigd afgaan.
enum{PH_QUIET,PH_SUBMIT,PH_NVME,PH_GPU,PH_HOST,PH_FILE};
static const char* const ph_name[]={"","HOST_CUDA_SUBMIT","NVME_PREAD","GPU_WACHT","HOST_MEMCPY","RESULTAAT_IO"};
static std::atomic<long long> wd_state{0};
static long long now_ms(){return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();}
static void phase(int p,int l=-1){wd_state.store((now_ms()<<16)|((long long)p<<10)|(long long)(l+1));}
static void watchdog(){
 static const long long limit[3]={5000,12000,19000};
 long long seen=0;int level=0;
 for(;;){
  usleep(250000);
  long long v=wd_state.load();int p=int((v>>10)&63);
  if(v!=seen){seen=v;level=0;}
  if(p==PH_QUIET||level>=3)continue;
  long long age=now_ms()-(v>>16);
  if(age>=limit[level]){printf("STALL fase=%s laag=%d duur=%.1f s\n",ph_name[p],int(v&1023)-1,age/1000.0);level++;}
 }
}
using B=int8_t;
constexpr int N=4096,M=128,L=384,S=N*N,A=M*N,BATCH=8;
#define OK(call) do{int nn_status=int(call);if(nn_status){fprintf(stderr,"FOUT %s code %d\n",#call,nn_status);exit(1);}}while(0)
__host__ __device__ unsigned mix32(unsigned x){
 x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
__global__ void fillbytes(B* p,int n,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)p[i]=int(mix32(i^seed)%251)-125;
}
constexpr long long P=2130706433LL;
__host__ __device__ unsigned cube16(long long z){
 z%=P;if(z<0)z+=P;
 return unsigned(((z*z)%P*z)%P);
}
// ---------------------------------------------------------------------------
// Round 2: exact cube in 32-bit signed Montgomery arithmetic (R = 2^32).
// P = 2^31 - 2^24 + 1, so P^-1 mod 2^32 = 1 + 2^24 + 2^31 = 0x81000001.
// redc(p) returns t with t*2^32 == p (mod P) and |t| < P, provided |p| < 2^31*P:
//   m = lo32(p)*PINV, so m*P == lo32(p) (mod 2^32); p - m*P is divisible by 2^32 and
//   (p - m*P)/2^32 = hi32(p) - hi32(m*P) exactly; |t| <= (|p| + 2^31*P)/2^32 < P.
// cube32(z): a = z R^-1, b = a*a R^-1 = z^2 R^-3, c = b*a R^-1 = z^3 R^-5,
//   v = c * R^6 * R^-1 = z^3 (mod P), then one conditional +P gives the canonical
//   residue in [0,P), which is by definition what cube16 returns.
// Input bound: z = sum of four int32 * 256^k plus a mask < 2^18, so |z| < 2^56 << 2^31*P.
// ---------------------------------------------------------------------------
constexpr unsigned PINV=0x81000001u;
static_assert(P==0x7F000001LL,"P");
static_assert(unsigned(0x7F000001u*PINV)==1u,"PINV is not the inverse of P mod 2^32");
constexpr int pow2mod(int e){long long r=1;for(int i=0;i<e;i++)r=(r*2)%P;return int(r);}
constexpr int R6=pow2mod(192);
__host__ __device__ constexpr int redc(long long p){
 int m=int(unsigned(p)*PINV);
 return int(p>>32)-int(((long long)m*int(P))>>32);
}
__host__ __device__ constexpr unsigned cube32(long long z){
 int a=redc(z);
 int b=redc((long long)a*a);
 int c=redc((long long)b*a);
 int v=redc((long long)c*R6);
 return unsigned(v+((v>>31)&int(P)));
}
#if CMFD_FOLD_SUMS
// Split the first REDC at the mask boundary. The two representatives may
// differ from redc(z+mask) by P. The first square still fits REDC's domain.
constexpr long long dot_bound=1LL*N*125*128;
constexpr long long z_bound=dot_bound*0x01010101LL;
constexpr long long fold_bound=(P+1)/2+(z_bound>>32);
constexpr long long a_bound=fold_bound+(P+1)/2;
static_assert(z_bound<(1LL<<51) && a_bound<(1LL<<31) &&
              a_bound*a_bound<(1LL<<31)*P,"split REDC bounds");
__host__ __device__ constexpr int fold_sums(int y0,int y1,int y2,int y3){
 return redc(y0+256LL*y1+65536LL*y2+16777216LL*y3);
}
__host__ __device__ constexpr unsigned finish_fold(int folded,int mask){
 int a=folded+redc(mask);
 int b=redc((long long)a*a);
 int c=redc((long long)b*a);
 int v=redc((long long)c*R6);
 return unsigned(v+((v>>31)&int(P)));
}
static_assert(finish_fold(redc(z_bound),5100)==cube32(z_bound+5100) &&
              finish_fold(redc(-z_bound),128)==cube32(128-z_bound),"folded extremes");
#if CMFD_FOLD24
namespace fold24 {
// Q = 2^24, R = 2^32.  The three lower planes, raised by one byte,
// form t = 256*(z - Q*y3). Its low word already cancels t modulo R
// when multiplied by P, since 256 divides t and P = 1 mod Q.
constexpr long long Q=1LL<<24;
constexpr int factor=127;
constexpr int restore=pow2mod(3*24+3*32);
constexpr long long t_bound=dot_bound*0x01010100LL;
constexpr long long bound=dot_bound+(P+1)/2+(t_bound>>32);
// The host stress test uses masks up to 196605, real masks at most 5100.
constexpr long long masked_bound=bound+factor*196605LL;
static_assert(P==factor*Q+1 && (PINV&0xffffffu)==1 && restore==821747401,
              "fold24 constants");
static_assert(t_bound<(1LL<<51) && masked_bound<P && masked_bound*masked_bound<(1LL<<31)*P,
              "fold24 signed arithmetic");

__host__ __device__ inline int high_product(int m){
#ifdef __CUDA_ARCH__
 return __mulhi(m,int(P));
#else
 return int((m*P)>>32);
#endif
}
__host__ __device__ inline int fold_sums(int y0,int y1,int y2,int y3){
 long long t=256LL*y0+65536LL*y1+16777216LL*y2;
 return y3+int(t>>32)-high_product(int(unsigned(t)));
}
// The cube still uses R. Subtract the high words directly since the
// low words agree. A signed multiply-high avoids sign-extension sequences.
__host__ __device__ inline int reduce(long long t){
 return int(t>>32)-high_product(int(unsigned(t)*PINV));
}
__host__ __device__ inline unsigned finish_fold(int folded,int mask){
 int a=folded-factor*mask;                // (z+mask)/Q mod P
 int b=reduce(1LL*a*a);
 int c=reduce(1LL*b*a);                  // (z+mask)^3/(Q^3 R^2)
 int v=reduce(1LL*c*restore);            // restore = Q^3 R^3 mod P
 return unsigned(v+((v>>31)&int(P)));
}

// Startup only. Derive the exact representative from stock z with
// signed remainder, independently of the lifted product and REDC.
__host__ __device__ inline bool valid(long long z,int a){
 long long r=z%Q;
 if(r>=Q/2)r-=Q;
 if(r< -Q/2)r+=Q;
 return a>=-bound && a<=bound && (a*Q-z)%P==0 && a*Q==z-r*P;
}
} // namespace fold24
#endif
#endif
#if CMFD_STATIC_SELFTEST
constexpr unsigned cube_slow(long long z){z%=P;if(z<0)z+=P;return unsigned(((z*z)%P*z)%P);}
static_assert(cube32(0)==0u&&cube32(1)==1u&&cube32(2)==8u&&cube32(-1)==unsigned(P-1),"cube32 small");
static_assert(cube32(P)==0u&&cube32(-P)==0u&&cube32(P-1)==unsigned(P-1)&&cube32(P+1)==1u,"cube32 wrap");
static_assert(cube32(123456789012345LL)==cube_slow(123456789012345LL),"cube32 a");
static_assert(cube32(-98765432109876543LL)==cube_slow(-98765432109876543LL),"cube32 b");
static_assert(cube32((1LL<<56)-1)==cube_slow((1LL<<56)-1),"cube32 c");
static_assert(cube32(-((1LL<<56)-1))==cube_slow(-((1LL<<56)-1)),"cube32 d");
#endif
// One field element from four digit-plane sums. Same z as the reference loop
// z=z*256+sums[k] for k=3..0, then +mask.
__host__ __device__ inline unsigned field_el(int y0,int y1,int y2,int y3,int mask){
 long long z=((((long long)y3*256+y2)*256+y1)*256+y0)+mask;
#if CMFD_MONT_CUBE
 return cube32(z);
#else
 return cube16(z);
#endif
}
// Host self-test: cube32 against cube16 on edge values, full-range int32 sums and
// realistic-range sums (|y| <= 4096*125*128). Silent on success.
static void cube_selftest(){
 static const long long edge[]={0,1,-1,2,-2,P-1,P,P+1,-P,1-P,2*P,(1LL<<31),(1LL<<32)-1,1LL<<32,-(1LL<<32),
  1LL<<55,-(1LL<<55),(1LL<<56)-1,1-(1LL<<56)};
 for(long long z:edge)if(cube32(z)!=cube16(z)){puts("STOP cube32 zelftest (rand)");exit(30);}
 for(unsigned i=0;i<(1u<<18);i++){
  int y[4];
  for(int k=0;k<4;k++){
   unsigned h=mix32(4*i+k+0x9e3779b9u);
   y[k]=(i&1)?int(h):int(h%131072001u)-65536000;
  }
  int mask=int(mix32(i^0x51ed270bu)%196606u);
  long long z=0;for(int k=3;k>=0;k--)z=z*256+y[k];
  if(field_el(y[0],y[1],y[2],y[3],mask)!=cube16(z+mask)){puts("STOP cube32 zelftest");exit(30);}
#if CMFD_FOLD_SUMS
  if(!(i&1) && finish_fold(fold_sums(y[0],y[1],y[2],y[3]),mask)!=cube16(z+mask)){
   puts("STOP folded sums self-test");exit(30);
  }
#if CMFD_FOLD24
  if(!(i&1)){
   int f=fold24::fold_sums(y[0],y[1],y[2],y[3]);
   if(!fold24::valid(z,f) || fold24::finish_fold(f,mask)!=cube16(z+mask)){
    puts("STOP fold24 self-test");exit(30);
   }
  }
#endif
#endif
 }
}
__global__ void build_masks(unsigned short* tables,const unsigned char* coeff,int count){
 int q=blockIdx.x*blockDim.x+threadIdx.x;
 if(q>=count*(M+N))return;
 int nonce=q/(M+N), slot=q%(M+N);
 const unsigned char* c=coeff+20*nonce;
 int sum=0;
 if(slot<M){
   sum=c[0];
   for(int j=0;j<7;j++)sum+=((slot>>j)&1)*c[j+1];
 }else{
   int col=slot-M;
   for(int j=0;j<12;j++)sum+=((col>>j)&1)*c[j+8];
 }
 tables[q]=static_cast<unsigned short>(sum);
}
// Compact mask tables: 256 ushorts per (layer, nonce):
//  [0..127]   c[0] + bits(m)*c[1..7]          (same as build_masks slot<M)
//  [128..191] bits(n&63)*c[8..13]             (low six bits of the 12-bit column sum)
//  [192..255] bits(n>>6)*c[14..19]            (high six bits)
// mask = t[m] + t[128+(n&63)] + t[192+(n>>6)] equals the reference mask as an integer
// (no entry exceeds 3060, so nothing is truncated). coeff points at the nonce `first`
// of layer index 0; layer index li uses coeff+20*(li*BATCH+nonce) like the reference.
__global__ void build_masks_split(unsigned short* tab,const unsigned char* coeff,int count,int layer0,int nlayers){
 int q=blockIdx.x*blockDim.x+threadIdx.x;
 if(q>=nlayers*count*256)return;
 int li=q/(count*256),rem=q%(count*256),nonce=rem>>8,slot=rem&255;
 const unsigned char* c=coeff+20*((layer0+li)*BATCH+nonce);
 int sum=0;
 if(slot<128){
   sum=c[0];
   for(int j=0;j<7;j++)sum+=((slot>>j)&1)*c[j+1];
 }else if(slot<192){
   int v=slot-128;
   for(int j=0;j<6;j++)sum+=((v>>j)&1)*c[j+8];
 }else{
   int v=slot-192;
   for(int j=0;j<6;j++)sum+=((v>>j)&1)*c[j+14];
 }
 tab[(li*BATCH+nonce)*256+slot]=static_cast<unsigned short>(sum);
}
#if CMFD_X_PANELS
namespace xpanel {
// [group of 64 logical columns][K tile][256 virtual columns][64 consecutive k].
// The inverse of FoldInput's planar gather. Adjacent even/odd columns stay
// together, the pair bit selects one of the two m16n8 instructions per digit.
constexpr int stride=256*64, slab=4*64*N, digit_bytes=16*64;
static_assert(N==4096 && M==128 && slab==(1<<20),"full x slabs");
__host__ __device__ constexpr int at(int k,int col,int digit){
 int p=(col&48)*4+digit*16+(col&2)*4+((col&12)>>1)+(col&1);
 return (col>>6)*slab+(k>>6)*stride+p*64+(k&63);
}
// One vector for four rows of a column. Each scalar store uses bank
// 4*(group XOR (quad mod 8))+(row mod 4). Each 8-lane part of the
// uint4 load traverses all 32 banks.
__host__ __device__ constexpr int tile_slot(int r,int c){
 int q=r>>2;
 return 128*q+32*(c&3)+4*((c>>2)^(q&7))+(r&3);
}
// A warp writes two adjacent virtual columns, 16 words in each.
__host__ __device__ constexpr int column(int task){return (task>>6)*2+((task>>4)&1);}
__host__ __device__ constexpr int quad(int task){return (task&15)+((task&32)>>1);}

// Startup only. Independently decode 64-byte strips to the planar snapshot
// in the original FoldInput order. Never use the writer's address function.
static bool matches(const unsigned char* packed,const unsigned char* planar,
                    size_t start,size_t bytes,int cols){
 if((start|bytes)&63)return false;
 for(size_t j=0;j<bytes;j+=64){
   int i=int(start+j),p=(i/64)%256,d=(p/16)%4;
   int col=(i/(256*N))*64+(p/64)*16+4*((p/2)%4)+2*((p/8)%2)+p%2;
   int k=((i/(256*64))%(N/64))*64;
   if(memcmp(packed+j,planar+(d*cols+col)*N+k,64))return false;
 }
 return true;
}
} // namespace xpanel
template<bool Panel>
#endif
__global__ void transform(B* x,const int* sums,const unsigned short* tables,const B* base,int cells,unsigned* result){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 const unsigned short* t=tables+(i/A)*(M+N);
 int mask=int(t[(i%A)/N])+int(t[M+(i%N)]);
 long long z=0;
 if(sums){for(int j=3;j>=0;j--)z=z*256+sums[i+j*cells];}
 else z=base[i%A];
 unsigned v=cube16(z+mask);result[i]=v;
 // Balanced radix 256, each digit -128..127. v+0x80808080 fits uint32.
 unsigned u=v+0x80808080u;
#if CMFD_X_PANELS
 if constexpr(Panel){
   for(int j=0;j<4;j++)x[xpanel::at(i%N,i/N,j)]=int((u>>(8*j))&255)-128;
 }else
#endif
   for(int j=0;j<4;j++)x[i+j*cells]=int((u>>(8*j))&255)-128;
}
using GemmCut = cutlass::gemm::device::Gemm<
 int8_t,cutlass::layout::RowMajor,
 int8_t,cutlass::layout::ColumnMajor,
 int32_t,cutlass::layout::RowMajor,
 int32_t,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
 cutlass::gemm::GemmShape<128,256,64>,
 cutlass::gemm::GemmShape<64,64,64>,
 cutlass::gemm::GemmShape<16,8,32>,
 cutlass::epilogue::thread::LinearCombinationClamp<int32_t,4,int32_t,int32_t>,
 cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,CMFD_GEMM_STAGES>;
#if CMFD_WEIGHT_PANELS
namespace panels {
constexpr int H=128, K=64, Bytes=H*K;
static_assert(N==4096 && N%H==0 && N%K==0 && (4*M)%256==0 && CMFD_GEMM_STAGES==5,
              "full production tiles, no split K");

// src[k,n] -> [n/H][k/K][n%H][k%K]. Fuse packing into the bank transpose.
__global__ void pack(const B* src,B* dst){
 __shared__ int tile[32][33];
 int x=threadIdx.x,y=threadIdx.y,n0=32*blockIdx.x,k0=32*blockIdx.y;
 for(int j=0;j<32;j+=8)tile[y+j][x]=src[(k0+y+j)*N+n0+x];
 __syncthreads();
 int panel=(n0/H)*(N/K)+k0/K;
 for(int j=0;j<32;j+=8)
   dst[panel*Bytes+((n0%H)+y+j)*K+k0%K+x]=B(tile[x][y+j]);
}

// CUTLASS 2.x MmaMultistage global A access interface. Keep the original
// thread map and shared iterator. Only the global addresses change.
template<class Original>
struct WeightIterator {
 using Element=B;
 using Layout=cutlass::layout::RowMajor;
 using TensorRef=cutlass::TensorRef<Element,Layout>;
 using TensorCoord=cutlass::MatrixCoord;
 using Params=typename Original::Params;
 using ThreadMap=typename Original::ThreadMap;
 using AccessType=typename Original::AccessType;
 static constexpr int kAccessesPerVector=Original::kAccessesPerVector;
 static_assert(kAccessesPerVector==1 && sizeof(AccessType)==16 &&
               ThreadMap::kElementsPerAccess==16 &&
               ThreadMap::Iterations::kCount==2,"unexpected weight copy map");
 // Two accesses per lane. Follow the map even when successive vectors of
 // the same thread are separated by a warp tile instead of a CTA stripe.
 static constexpr int step=ThreadMap::Iterations::kContiguous==1 ?
                           ThreadMap::Delta::kStrided*K : ThreadMap::Delta::kContiguous;
 Element* base;
 int offset,iteration;
 bool enabled;

 CUTLASS_DEVICE
 WeightIterator(Params const&,Element* ptr,TensorCoord,int tid,TensorCoord origin,
                int const* = nullptr):base(ptr+origin.row()*N),iteration(0),enabled(true){
   auto local=ThreadMap::initial_offset(tid);
   offset=origin.column()*H+local.strided()*K+local.contiguous();
 }
 CUTLASS_DEVICE void set_iteration_index(int i){iteration=i;}
 CUTLASS_DEVICE WeightIterator& operator++(){iteration^=1;return *this;}
 CUTLASS_DEVICE AccessType* get() const {
   return reinterpret_cast<AccessType*>(base+offset+iteration*step);
 }
 CUTLASS_DEVICE bool valid() const {return enabled;}
 CUTLASS_DEVICE void clear_mask(bool clear=true){if(clear)enabled=false;}
 CUTLASS_DEVICE void add_tile_offset(TensorCoord const& delta){
   // Wrap inside this 512 KiB slab for masked prefetches during pipeline drain.
   constexpr int mask=H*N-1;
   offset=(offset+delta.column()*Bytes)&mask;
 }
};
#if CMFD_FOLD_SUMS

// Each warp needs 16 logical columns from all four planes.
// Within a plane group the two m16n8 instructions so each lane owns
// (4*q,4*q+1) and (4*q+2,4*q+3). Remap only the global source of cp.async.
template<class Original>
struct FoldInput {
 using Element=B;
 using Layout=cutlass::layout::ColumnMajor;
 using TensorRef=cutlass::TensorRef<Element,Layout>;
 using TensorCoord=cutlass::MatrixCoord;
 using Params=typename Original::Params;
 using ThreadMap=typename Original::ThreadMap;
 using AccessType=typename Original::AccessType;
 static constexpr int kAccessesPerVector=Original::kAccessesPerVector;
 static_assert(kAccessesPerVector==1 && sizeof(AccessType)==16 &&
               ThreadMap::kElementsPerAccess==16 && ThreadMap::Iterations::kCount==4,
               "unexpected activation copy map");
 static constexpr int dc=ThreadMap::Iterations::kContiguous==1 ?
                         ThreadMap::Delta::kStrided : 0;
 static constexpr int dk=dc ? 0 : ThreadMap::Delta::kContiguous;
 static_assert(ThreadMap::Iterations::kContiguous==1 || ThreadMap::Iterations::kStrided==1,
               "expected a one-dimensional sequence of copies");
 Element* base;
#if CMFD_X_PANELS
 static_assert(dc==8 && dk==0 && K==64,"expected four successive 8-column groups");
 int offset,iteration,valid_count;
 CUTLASS_DEVICE
 FoldInput(Element* x,int tid,int first,int):
     base(x+first*4*N),iteration(0),valid_count(4){
   auto local=ThreadMap::initial_offset(tid);
   offset=local.strided()*K+local.contiguous();
 }
#else
 int column,k,cols,iteration;
 bool enabled;
 CUTLASS_DEVICE
 FoldInput(Element* x,int tid,int first,int pitch):
     base(x+first*N),cols(pitch),iteration(0),enabled(true){
   auto local=ThreadMap::initial_offset(tid);
   column=local.strided();
   k=local.contiguous();
 }
#endif
 CUTLASS_DEVICE void set_iteration_index(int i){iteration=i;}
 CUTLASS_DEVICE FoldInput& operator++(){iteration=(iteration+1)&3;return *this;}
 CUTLASS_DEVICE AccessType* get() const {
#if CMFD_X_PANELS
   return reinterpret_cast<AccessType*>(base+offset+iteration*(dc*K));
#else
   int p=column+iteration*dc;
   int digit=(p>>4)&3;
   int u=((p&6)<<1)+((p&8)>>2)+(p&1);
   int physical=(p>>6)*16+u+digit*cols;
   return reinterpret_cast<AccessType*>(base+physical*N+k+iteration*dk);
#endif
 }
#if CMFD_X_PANELS
 // Four copies or none. Expose separate predicates to keep the last pair
 // inline in the SM87 mainloop instead of branching to a second copy site.
 CUTLASS_DEVICE bool valid() const {return iteration<valid_count;}
 CUTLASS_DEVICE void clear_mask(bool clear=true){if(clear)valid_count=0;}
#else
 CUTLASS_DEVICE bool valid() const {return enabled;}
 CUTLASS_DEVICE void clear_mask(bool clear=true){if(clear)enabled=false;}
#endif
 CUTLASS_DEVICE void add_tile_offset(TensorCoord const& delta){
#if CMFD_X_PANELS
   // Keep even the four masked drain groups inside this slab.
   offset=(offset+delta.row()*xpanel::stride)&(xpanel::slab-1);
#else
   k=(k+delta.row()*K)&(N-1);  // keep masked drain addresses in range
#endif
 }
};
#endif

// Preserve both cache operators, the shared layouts, MMA policy and drain
// behavior of the installed production mainloop.
template<class Mainloop> struct ReplaceA;
template<class Shape,class IA,class SA,cutlass::arch::CacheOperation::Kind CA,
         class IB,class SB,cutlass::arch::CacheOperation::Kind CB,
         class EC,class LC,class Policy,int Stages,auto Clear,class... Tail>
struct ReplaceA<cutlass::gemm::threadblock::MmaMultistage<
    Shape,IA,SA,CA,IB,SB,CB,EC,LC,Policy,Stages,Clear,Tail...>> {
 static_assert(Shape::kM==H && Shape::kN==256 && Shape::kK==K && Stages==5,"panel shape");
 using Type=cutlass::gemm::threadblock::MmaMultistage<
    Shape,WeightIterator<IA>,SA,CA,IB,SB,CB,EC,LC,Policy,Stages,Clear,Tail...>;
#if CMFD_FOLD_SUMS
 using Folded=cutlass::gemm::threadblock::MmaMultistage<
    Shape,WeightIterator<IA>,SA,CA,FoldInput<IB>,SB,CB,EC,LC,Policy,Stages,Clear,Tail...>;
#endif
};
using Stock=GemmCut::GemmKernel;
using Swizzle=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using Kernel=cutlass::gemm::kernel::Gemm<ReplaceA<Stock::Mma>::Type,Stock::Epilogue,Swizzle,false>;
constexpr int shared_bytes=sizeof(Kernel::SharedStorage);
static_assert(Kernel::kThreadCount==256 && shared_bytes==sizeof(Stock::SharedStorage),
              "unexpected CUTLASS resources");

static void launch(B* weights,B* x,int* y,int cols){
 cutlass::gemm::GemmCoord problem(N,cols,N);
 auto tiles=Swizzle().get_tiled_shape(problem,cutlass::gemm::GemmCoord(H,256,K),1);
 Kernel::Params params(problem,tiles,{weights,N},{x,N},{y,cols},{y,cols},{1,0},nullptr);
 cutlass::Kernel<Kernel><<<Swizzle().get_grid_shape(tiles),Kernel::kThreadCount,shared_bytes>>>(params);
 OK(cudaGetLastError());
}
#if CMFD_FOLD_SUMS
using FoldMma=ReplaceA<Stock::Mma>::Folded;
using Accum=FoldMma::FragmentC;
constexpr int fold_bytes=sizeof(FoldMma::SharedStorage);
static_assert(fold_bytes<=shared_bytes && Accum::kElements==128 && M==128 && N==4096,
              "unexpected folded GEMM resources");
#if CMFD_X_PANELS
static_assert(fold_bytes==122880 && FoldMma::IteratorB::dc==8,"unexpected panel pipeline");
#endif

// CUTLASS 3.8 legacy MmaTensorOp, default column-major enumeration of
// instruction tiles. Each m16n8 result gives a lane two pairs, 8 rows apart.
// Instruction n=2*d+b covers the b-th pair for plane d. All four operands
// of a fold are local registers. Startup checks this mapping against stock.
CUTLASS_DEVICE int fold_lane(Accum const& acc,int m,int b,int elem){
 int i=4*(4*b+m)+elem;
#if CMFD_FOLD24
 using fold24::fold_sums;
#endif
 return fold_sums(acc[i],acc[i+32],acc[i+64],acc[i+96]);
}

// Residue buffer in 8x16 blocks. One warp writes a block in one int4 store
// per lane. The independent consumer reads two 4x16 halves per warp.
__host__ __device__ constexpr int residue_at(int row,int col,int cols){
 return (row&~7)*cols+(col&~15)*8+(row&7)*16+(col&15);
}

__global__ void folded_gemm(B* weights,B* x,int* y,int cols,FoldMma::IteratorA::Params params_a){
 extern __shared__ __align__(16) unsigned char storage[];
 auto& smem=*reinterpret_cast<FoldMma::SharedStorage*>(storage);
 int tid=threadIdx.x,lane=tid&31;
 int warp=__shfl_sync(0xffffffffu,tid>>5,0);
#if CMFD_CTA_CYCLIC
 static_assert(N/H==32 && N/K==64 && M==128 && Bytes==8192 && xpanel::stride==16384,
               "cyclic order requires full 128-row and 64-column slabs with 64 K tiles");
 // H is the row tile height here. launch_fold gives two column slabs per batch item.
 const unsigned half_y=gridDim.y/2;
 const unsigned t=blockIdx.x+32*blockIdx.y;
 const unsigned g=t/8,i=t%8;
 const int r0=H*(4*(g/half_y)+i%4);
 const int c0=64*(2*(g%half_y)+i/4);
 const int k0=(64-((24*g)&63))&63;
#else
 int r0=blockIdx.x*H,c0=blockIdx.y*64;
#endif
 FoldMma::IteratorA ia(params_a,weights,cutlass::MatrixCoord(N,N),tid,cutlass::MatrixCoord(r0,0));
 FoldMma::IteratorB ib(x,tid,c0,cols);
#if CMFD_CTA_CYCLIC
 // Shift only the global iterators in K64 tiles, before the first priming copy.
 ia.add_tile_offset({0,k0});
 ib.add_tile_offset({k0,0});
#endif
 FoldMma mma(smem,tid,warp,lane);
 Accum acc;
 acc.clear();
 mma(N/K,acc,ia,ib,acc);
 int row=r0+64*(warp&1)+(lane>>2);
 int col=c0+16*(warp>>1)+4*(lane&3);
 #pragma unroll
 for(int m=0;m<4;m++){
   #pragma unroll
   for(int h=0;h<2;h++){
     int e=2*h;
     int4 v=make_int4(fold_lane(acc,m,0,e),fold_lane(acc,m,0,e+1),
                      fold_lane(acc,m,1,e),fold_lane(acc,m,1,e+1));
     *reinterpret_cast<int4*>(y+residue_at(row+16*m+8*h,col,cols))=v;
   }
 }
}

static void launch_fold(B* weights,B* x,int* y,int cols){
 FoldMma::IteratorA::Params params_a{cutlass::layout::RowMajor(N)};
 folded_gemm<<<dim3(N/H,cols/64),256,fold_bytes>>>(weights,x,y,cols,params_a);
 OK(cudaGetLastError());
}

// Startup only. Check every unmasked residue against the independent stock
// GEMM using signed remainder, without using fold_sums or redc.
__global__ void check_residues(const int* raw,const int* folded,int cols,unsigned* bad){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 int row=i/cols,col=i%cols;
 const int* src=raw+row*4*cols+col;
 long long z=0;
 for(int d=3;d>=0;--d)z=z*256+src[d*cols];
 int a=folded[residue_at(row,col,cols)];
#if CMFD_FOLD24
 if(!fold24::valid(z,a))atomicExch(bad,1u);
#else
 if(a>fold_bound || a< -fold_bound ||
    (a*((1LL<<32)%P)-z)%P!=0)atomicExch(bad,1u);
#endif
}
#endif
} // namespace panels
#endif
template<int H>
__global__ void cutlass_tiled(B* x,const int* sums,const unsigned short* tables,int cells,unsigned* result){
 __shared__ unsigned tile[32][33];
 int cols=cells/N;
 int tx=threadIdx.x,ty=threadIdx.y;
 int col=blockIdx.x*32+tx;
 for(int j=0;j<32;j+=H){
   int row=blockIdx.y*32+ty+j;
   int i=row+col*N;
   const unsigned short* tbl=tables+(i/A)*(M+N);
   int mask=int(tbl[(i%A)/N])+int(tbl[M+row]);
   long long z=0;
   for(int k=3;k>=0;k--){
     int cc=col+k*cols;
     z=z*256+sums[row*(4*cols)+cc];
   }
   tile[ty+j][tx]=cube16(z+mask);
 }
 __syncthreads();
 int row=blockIdx.y*32+tx;
 for(int j=0;j<32;j+=H){
   int col2=blockIdx.x*32+ty+j;
   unsigned v=tile[tx][ty+j];
   if(result)result[row+col2*N]=v;
   unsigned u=v+0x80808080u;
   for(int k=0;k<4;k++)
     x[row+(col2+k*cols)*N]=int((u>>(8*k))&255)-128;
 }
}
// ---------------------------------------------------------------------------
// epilogue32. Same inputs, outputs and layouts as cutlass_tiled; `cols` = count*M.
// Tile = 128 rows (n) x 32 columns (nonce,m), 256 threads, 16 elements per thread.
//  Phase 1: a thread takes one row and four adjacent columns: four 16-byte loads
//           (one per digit plane), one 8-byte and two 2-byte mask loads, four cubes.
//           A warp load covers four complete 128-byte lines of y.
//  Phase 2: a thread takes one column and four adjacent rows: one 4-byte store per
//           digit plane. A warp store is one aligned 128-byte line of x. In the
//           X panel path it spans 64 rows from each of two adjacent columns.
// tile_slot maps (row, column) of the tile to shared memory so that both the phase 1
// stores and the phase 2 loads hit 32 different banks per warp instruction.
// ---------------------------------------------------------------------------
__host__ __device__ constexpr int tile_slot(int r,int c){
 return 32*(16*(c>>2)+4*(r&3)+(c&3))+(((r>>2)+4*(c>>2)+(r&3))&31);
}
constexpr bool tile_slot_ok(){
 bool seen[4096]={};
 for(int r=0;r<128;r++)for(int c=0;c<32;c++){
  int s=tile_slot(r,c);
  if(s<0||s>=4096||seen[s])return false;
  seen[s]=true;
 }
 return true;
}
#if CMFD_STATIC_SELFTEST
static_assert(tile_slot_ok(),"tile_slot is not a bijection onto 0..4095");
#endif
static_assert(M%32==0&&N%128==0&&M==128,"epilogue32 tile assumptions");
#if CMFD_FOLD_SUMS
template<bool Fold=false>
#endif
__global__ void epilogue32(B* x,const int* sums,const unsigned short* tab,int cols,unsigned* result){
#if CMFD_X_PANELS
 __shared__ __align__(16) unsigned tile[4096];
#else
 __shared__ unsigned tile[4096];
#endif
 const int t=threadIdx.x;
 const int row0=blockIdx.y*128,col0=blockIdx.x*32;
 const size_t ld=size_t(4)*cols;
 for(int j=0;j<4;j++){
   const int task=t+256*j,r=task>>3,g=task&7;
   const int row=row0+r,col=col0+4*g;
#if CMFD_FOLD_SUMS
   if constexpr(Fold){
#if CMFD_X_PANELS
     using xpanel::tile_slot;
#endif
#if CMFD_FOLD24
     using fold24::finish_fold;
#endif
     const int4 a=*reinterpret_cast<const int4*>(sums+panels::residue_at(row,col,cols));
     const unsigned short* tb=tab+(col/M)*256;
     const unsigned long long mm=*reinterpret_cast<const unsigned long long*>(tb+(col%M));
     const int rm=int(tb[128+(row&63)])+int(tb[192+(row>>6)]);
     tile[tile_slot(r,4*g  )]=finish_fold(a.x,rm+int(mm&0xffffu));
     tile[tile_slot(r,4*g+1)]=finish_fold(a.y,rm+int((mm>>16)&0xffffu));
     tile[tile_slot(r,4*g+2)]=finish_fold(a.z,rm+int((mm>>32)&0xffffu));
     tile[tile_slot(r,4*g+3)]=finish_fold(a.w,rm+int(mm>>48));
     continue;
   }
#endif
   const int* s=sums+size_t(row)*ld+col;
   const int4 y0=*reinterpret_cast<const int4*>(s);
   const int4 y1=*reinterpret_cast<const int4*>(s+cols);
   const int4 y2=*reinterpret_cast<const int4*>(s+2*cols);
   const int4 y3=*reinterpret_cast<const int4*>(s+3*cols);
   const unsigned short* tb=tab+(col/M)*256;
   // Four consecutive m entries; col%M is a multiple of 4, so this is 8-byte aligned.
   const unsigned long long mm=*reinterpret_cast<const unsigned long long*>(tb+(col%M));
   const int rm=int(tb[128+(row&63)])+int(tb[192+(row>>6)]);
   tile[tile_slot(r,4*g  )]=field_el(y0.x,y1.x,y2.x,y3.x,rm+int(mm&0xffffu));
   tile[tile_slot(r,4*g+1)]=field_el(y0.y,y1.y,y2.y,y3.y,rm+int((mm>>16)&0xffffu));
   tile[tile_slot(r,4*g+2)]=field_el(y0.z,y1.z,y2.z,y3.z,rm+int((mm>>32)&0xffffu));
   tile[tile_slot(r,4*g+3)]=field_el(y0.w,y1.w,y2.w,y3.w,rm+int(mm>>48));
 }
 __syncthreads();
#if CMFD_X_PANELS
 const size_t plane=Fold?xpanel::digit_bytes/4:size_t(cols)*N/4;
#else
 const size_t plane=size_t(cols)*N/4;   // one digit plane of x, in 4-byte words
#endif
 const unsigned H=0x80808080u;
 for(int j=0;j<4;j++){
#if CMFD_X_PANELS
   const int task=t+256*j;
   const int cl=Fold?xpanel::column(task):task>>5;
   const int q=Fold?xpanel::quad(task):task&31;
   uint4 v;
   if constexpr(Fold){
     v=*reinterpret_cast<const uint4*>(tile+xpanel::tile_slot(4*q,cl));
   }else{
     v=make_uint4(tile[tile_slot(4*q,cl)],tile[tile_slot(4*q+1,cl)],
                  tile[tile_slot(4*q+2,cl)],tile[tile_slot(4*q+3,cl)]);
   }
   const unsigned v0=v.x,v1=v.y,v2=v.z,v3=v.w;
#else
   const int task=t+256*j,cl=task>>5,q=task&31;
   const unsigned v0=tile[tile_slot(4*q  ,cl)];
   const unsigned v1=tile[tile_slot(4*q+1,cl)];
   const unsigned v2=tile[tile_slot(4*q+2,cl)];
   const unsigned v3=tile[tile_slot(4*q+3,cl)];
#endif
   const size_t at=size_t(row0+4*q)+size_t(col0+cl)*N;
   if(result)*reinterpret_cast<uint4*>(result+at)=make_uint4(v0,v1,v2,v3);
   // Digit byte k of v is ((v+H)>>8k & 255) - 128 as int8, i.e. byte k of (v+H)^H.
   const unsigned d0=(v0+H)^H,d1=(v1+H)^H,d2=(v2+H)^H,d3=(v3+H)^H;
   // 4x4 byte transpose: word k = digit k of rows 4q..4q+3 (little endian = ascending row).
   const unsigned t0=(d0&0x00FF00FFu)|((d1&0x00FF00FFu)<<8);
   const unsigned t1=((d0>>8)&0x00FF00FFu)|(d1&0xFF00FF00u);
   const unsigned t2=(d2&0x00FF00FFu)|((d3&0x00FF00FFu)<<8);
   const unsigned t3=((d2>>8)&0x00FF00FFu)|(d3&0xFF00FF00u);
#if CMFD_X_PANELS
   unsigned* xp=reinterpret_cast<unsigned*>(x+(Fold?xpanel::at(row0+4*q,col0+cl,0):at));
#else
   unsigned* xp=reinterpret_cast<unsigned*>(x+at);
#endif
   xp[0]      =(t0&0xFFFFu)|(t2<<16);
   xp[plane]  =(t1&0xFFFFu)|(t3<<16);
   xp[2*plane]=(t0>>16)|(t2&0xFFFF0000u);
   xp[3*plane]=(t1>>16)|(t3&0xFFFF0000u);
 }
}

__global__ void transpose16(const B* src,B* dst){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 dst[(i%N)*N+i/N]=src[i];
}
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void io(int fd,void* p,int layer,bool write_mode){
 off_t off=off_t(layer)*S;
 ssize_t n=write_mode?pwrite(fd,p,S,off):pread(fd,p,S,off);
 if(n!=S){perror("NVMe directe I/O (onvolledig of niet ondersteund)");exit(2);}
}
int main(int argc,char** argv){
 setbuf(stdout,nullptr);
 std::thread(watchdog).detach();
 cube_selftest();
 size_t f,t;OK(cudaMemGetInfo(&f,&t));
 printf("CUDA vrij %zu MiB. Volledige bank 6144 MiB. Adaptieve hybride test.\n",f>>20);
 if(f<2048ull*1024*1024)return 3;
 if(argc!=3)return 2;
 bool real=strcmp(argv[2],"-")!=0;
 FILE* input=real?fopen(argv[2],"rb"):nullptr;
 if(real && (!input || fseek(input,184,SEEK_SET)))return 18;
 int fd=open(argv[1],O_RDWR|O_DIRECT|O_CLOEXEC|O_NOFOLLOW);
 if(fd<0||unlink(argv[1])){perror("bank");return 6;}
 B *x,*w,*base; int* y;unsigned char* c;unsigned* result;
 GemmCut gemm[9];
 bool gemm_ready[9]={};
 OK(cudaMalloc(&x,4*BATCH*A));OK(cudaMalloc(&y,BATCH*16*A));OK(cudaMalloc(&w,S));
 OK(cudaMalloc(&base,A));OK(cudaMalloc(&result,BATCH*4*A));
 unsigned short* tables;
 OK(cudaMalloc(&tables,BATCH*(M+N)*sizeof(unsigned short)));
 // Compact tables: layers 1..L when built once per batch (1.5 MiB), else one layer (4 KiB).
 const size_t tab2_layer=size_t(BATCH)*256;
 unsigned short* tab2;
 OK(cudaMalloc(&tab2,(CMFD_MASKS_ONCE?size_t(L):size_t(1))*tab2_layer*sizeof(unsigned short)));
 unsigned char coeff[BATCH*20*(L+1)];
 FILE* cf=fopen("coeff","rb");
 if(!cf||fread(coeff,1,sizeof(coeff),cf)!=sizeof(coeff))return 19;
 fclose(cf);OK(cudaMalloc(&c,sizeof(coeff)));OK(cudaMemcpy(c,coeff,sizeof(coeff),cudaMemcpyHostToDevice));
 auto read16=[&](B* p,int n,unsigned seed){
  if(real){
   std::vector<unsigned char> data(n);
   if(fread(data.data(),1,n,input)!=size_t(n))exit(20);
   for(auto& d:data){if(d>250)exit(21);d=static_cast<unsigned char>(int(d)-125);}
   OK(cudaMemcpy(p,data.data(),n,cudaMemcpyHostToDevice));
  }else{fillbytes<<<n/256,256>>>(p,n,seed);OK(cudaGetLastError());}
 };
 read16(base,A,1234);
 // Stock/packed controls always consume planar x. Production follows Fold24.
 auto init=[&](int count,int first,bool fold=true){
  build_masks<<<(count*(M+N)+255)/256,256>>>(tables,c+20*first,count);
  OK(cudaGetLastError());
#if CMFD_X_PANELS
  if(fold)transform<true><<<count*A/512,512>>>(x,nullptr,tables,base,count*A,result);
  else transform<false><<<count*A/512,512>>>(x,nullptr,tables,base,count*A,result);
#else
  transform<<<count*A/512,512>>>(x,nullptr,tables,base,count*A,result);
#endif
  OK(cudaGetLastError());
  if(CMFD_EPILOGUE&&CMFD_MASKS_ONCE){
   // Layer l (0-based) uses layer index l+1 of coeff and slot l of tab2.
   build_masks_split<<<L*count,256>>>(tab2,c+20*first,count,1,L);
   OK(cudaGetLastError());
  }
 };
 bool force_store=false;
#if CMFD_FOLD_SUMS
 auto gemm_only=[&](B* b,int count,bool fold=false){
#else
 auto gemm_only=[&](B* b,int count){
#endif
  int alpha=1,beta=0;
  int rows=M*count*4;
  GemmCut::Arguments args({N,rows,N},{b,N},{x,N},{y,rows},{y,rows},{alpha,beta});
  if(!gemm_ready[count]){
    OK(gemm[count].can_implement(args));
    if(GemmCut::get_workspace_size(args)!=0){puts("STOP CUTLASS workspace");exit(29);}
    OK(gemm[count].initialize(args,nullptr));
#if CMFD_WEIGHT_PANELS
    OK(cudaFuncSetAttribute(cutlass::Kernel<panels::Kernel>,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,panels::shared_bytes));
#if CMFD_FOLD_SUMS
    OK(cudaFuncSetAttribute(panels::folded_gemm,
                            cudaFuncAttributeMaxDynamicSharedMemorySize,panels::fold_bytes));
#endif
#endif
    gemm_ready[count]=true;
    printf("CUTLASS TILED B%d workspace=0\n",count);
#if CMFD_WEIGHT_PANELS
  }
#if CMFD_FOLD_SUMS
  if(fold){panels::launch_fold(b,x,y,M*count);return;}
#endif
  panels::launch(b,x,y,rows);
#else
  }else OK(gemm[count].update(args,nullptr));
  OK(gemm[count]());
#endif
 };
 // Production epilogue (round 1), unchanged.
 auto epilogue_ref=[&](int l,int count,int first,unsigned* res){
  build_masks<<<(count*(M+N)+255)/256,256>>>(tables,c+20*((l+1)*BATCH+first),count);
  OK(cudaGetLastError());
  cutlass_tiled<8><<<dim3(count*A/N/32,N/32),dim3(32,8)>>>(x,y,tables,count*A,res);
  OK(cudaGetLastError());
 };
 auto epilogue_new=[&](int l,int count,int first,unsigned* res){
  const unsigned short* tb=tab2;
  if(CMFD_MASKS_ONCE)tb=tab2+size_t(l)*tab2_layer;
  else{
   build_masks_split<<<count,256>>>(tab2,c+20*first,count,l+1,1);
   OK(cudaGetLastError());
  }
  epilogue32<<<dim3(count*M/32,N/128),256>>>(x,y,tb,count*M,res);
  OK(cudaGetLastError());
 };
#if CMFD_FOLD_SUMS
 auto epilogue_fold=[&](int l,int count,unsigned* res){
  epilogue32<true><<<dim3(count*M/32,N/128),256>>>(x,y,tab2+size_t(l)*tab2_layer,count*M,res);
  OK(cudaGetLastError());
 };
#endif
 auto layer=[&](B* b,int l,int count,int first){
#if CMFD_FOLD_SUMS
  gemm_only(b,count,true);
  epilogue_fold(l,count,(CMFD_STORE_ALL_RESULTS||force_store||l==L-1)?result:nullptr);
#else
  gemm_only(b,count);
  unsigned* res=(CMFD_STORE_ALL_RESULTS||force_store||l==L-1)?result:nullptr;
  if(CMFD_EPILOGUE)epilogue_new(l,count,first,res);
  else epilogue_ref(l,count,first,res);
#endif
 };
 auto weight=[&](B* dest,int l){
#if CMFD_WEIGHT_PANELS
  read16(w,S,mix32(l+47));
  panels::pack<<<dim3(N/32,N/32),dim3(32,8)>>>(w,dest);OK(cudaGetLastError());
#else
  read16(w,S,mix32(l+47));transpose16<<<S/256,256>>>(w,dest);OK(cudaGetLastError());
#endif
 };
 auto verify=[&](B* p){
  std::vector<B> in(A),matrix(S);std::vector<unsigned> out(A);
  OK(cudaMemcpy(in.data(),base,A,cudaMemcpyDeviceToHost));
  OK(cudaMemcpy(matrix.data(),w,S,cudaMemcpyDeviceToHost));
  init(1,0);force_store=true;layer(p,0,1,0);force_store=false;
  OK(cudaMemcpy(out.data(),result,4*A,cudaMemcpyDeviceToHost));
  auto ref=[](long long z,int i,const unsigned char* q){
   long long v=z+q[0];
   for(int j=0;j<7;j++)if((i/N)&(1<<j))v+=q[1+j];
   for(int j=0;j<12;j++)if((i%N)&(1<<j))v+=q[8+j];
   __int128 a=(v%P+P)%P;return unsigned(a*a*a%P);
  };
  for(int j=0;j<64;j++){
   int i=mix32(j)%A;long long acc=0;
   for(int k=0;k<N;k++){
    int u=(i/N)*N+k;
    acc+=(long long)ref(in[u],u,coeff)*matrix[k*N+i%N];
   }
   if(out[i]!=ref(acc,i,coeff+20*BATCH)){puts("STOP CPU/GPU mismatch");exit(4);}
  }
  puts("V4 CPU/GPU 64 posities laag 1 OK");
 };
 // Additional safety check (round 2): on a real layer-1 GEMM output, epilogue32 must
 // reproduce every byte of x and every result word of the production kernel, for
 // B1, B4 and B8. x and result are poisoned in between so stale data cannot pass.
#if CMFD_WEIGHT_PANELS
 auto xcheck=[&](B* p,B* plain){
  // dev[1] is idle during bank construction. w still holds the raw layer.
  transpose16<<<S/256,256>>>(w,plain);OK(cudaGetLastError());
#else
 auto xcheck=[&](B* p){
#endif
  static const int counts[3]={1,4,8};
  std::vector<unsigned char> chunk(size_t(1)<<21);
  for(int count:counts){
   const size_t nb=size_t(4)*count*A;
   std::vector<unsigned char> xr(nb),rr(nb);
   init(count,0,false);gemm_only(p,count);
   epilogue_ref(0,count,0,result);
   OK(cudaMemcpy(xr.data(),x,nb,cudaMemcpyDeviceToHost));
   OK(cudaMemcpy(rr.data(),result,nb,cudaMemcpyDeviceToHost));
   OK(cudaMemset(x,0x55,nb));OK(cudaMemset(result,0x55,nb));
   epilogue_new(0,count,0,result);
#if CMFD_WEIGHT_PANELS
   auto compare=[&](bool fold=false){
#endif
   for(size_t o=0;o<nb;o+=chunk.size()){
    OK(cudaMemcpy(chunk.data(),reinterpret_cast<const unsigned char*>(x)+o,chunk.size(),cudaMemcpyDeviceToHost));
    bool same_x=
#if CMFD_X_PANELS
      fold?xpanel::matches(chunk.data(),xr.data(),o,chunk.size(),M*count):
#endif
      !memcmp(chunk.data(),xr.data()+o,chunk.size());
    if(!same_x){printf("STOP epiloog32 x wijkt af B%d\n",count);exit(31);}
    OK(cudaMemcpy(chunk.data(),reinterpret_cast<const unsigned char*>(result)+o,chunk.size(),cudaMemcpyDeviceToHost));
    if(memcmp(chunk.data(),rr.data()+o,chunk.size())){printf("STOP epiloog32 result wijkt af B%d\n",count);exit(31);}
   }
#if CMFD_WEIGHT_PANELS
   };
   compare();
   // Independently check packed GEMM + reference epilogue against stock
   // GEMM on the original transpose. Reuse the snapshots above.
   init(count,0,false);
   const int rows=M*count*4;
   GemmCut::Arguments args({N,rows,N},{plain,N},{x,N},{y,rows},{y,rows},{1,0});
   OK(gemm[count].update(args,nullptr));
   OK(cudaMemset(y,0x55,4*nb));
   OK(gemm[count]());
   OK(cudaMemset(x,0x55,nb));OK(cudaMemset(result,0x55,nb));
   epilogue_ref(0,count,0,result);
   compare();
#if CMFD_FOLD_SUMS
   // Stock y is still intact. Borrow result for the folded output and
   // the first word of x for the error flag after the last input read.
   init(count,0);
   OK(cudaMemset(result,0x55,nb));
   panels::launch_fold(p,x,reinterpret_cast<int*>(result),M*count);
   OK(cudaMemset(x,0,sizeof(unsigned)));
   panels::check_residues<<<count*A/256,256>>>(y,reinterpret_cast<int*>(result),
                                             M*count,reinterpret_cast<unsigned*>(x));
   OK(cudaGetLastError());
   unsigned bad=0;
   OK(cudaMemcpy(&bad,x,sizeof(bad),cudaMemcpyDeviceToHost));
   if(bad){printf("STOP folded residue B%d\n",count);exit(31);}
   // Exercise the real y destination and consumer with poisoned buffers.
   init(count,0);
   OK(cudaMemset(y,0x55,4*nb));
   gemm_only(p,count,true);
   OK(cudaMemset(x,0x55,nb));OK(cudaMemset(result,0x55,nb));
   epilogue_fold(0,count,result);
   compare(true);
#if CMFD_X_PANELS
   // The compiler can specialize the null-result traversal separately.
   // Keep the known-good result intact while poisoning all of x again.
   OK(cudaMemset(x,0x55,nb));
   epilogue_fold(0,count,nullptr);
   compare(true);
   // Check initialization separately from the multiply that consumes it.
   init(count,0,false);
   OK(cudaMemcpy(xr.data(),x,nb,cudaMemcpyDeviceToHost));
   OK(cudaMemcpy(rr.data(),result,nb,cudaMemcpyDeviceToHost));
   OK(cudaMemset(x,0x55,nb));OK(cudaMemset(result,0x55,nb));
   init(count,0);
   compare(true);
#endif
#endif
#endif
  }
  puts("EPILOOG32 B1/B4/B8 bit-gelijk aan referentiekernel");
 };

 auto available=[](){
  FILE* fp=fopen("/proc/meminfo","r");long m=0;char line[256];
  if(!fp)exit(10);
  while(fgets(line,sizeof(line),fp))if(sscanf(line,"MemAvailable: %ld",&m)==1)break;
  fclose(fp);return m/1024;
 };
 auto guard=[&](){if(available()<900){puts("STOP minder dan 900 MiB beschikbaar");exit(11);}};
 void* buf=nullptr;
 if(posix_memalign(&buf,65536,S))return 7;
 B *stage[2],*dev[2];
 cudaEvent_t copied[2],used[2];
 cudaStream_t up=0;
 // Niet-blokkerend: geen impliciete synchronisatie met stream 0 (compute).
 if(CMFD_COPY_STREAM)OK(cudaStreamCreateWithFlags(&up,cudaStreamNonBlocking));
 // copied[] gates stream 0 on the GPU. Only used[] has a host waiter.
 const unsigned used_flags=cudaEventDisableTiming | (CMFD_BLOCK_USED ? cudaEventBlockingSync : 0u);
 for(int j=0;j<2;j++){
   OK(cudaMallocHost(&stage[j],S));OK(cudaMalloc(&dev[j],S));
   OK(cudaEventCreateWithFlags(&copied[j],cudaEventDisableTiming));
   OK(cudaEventCreateWithFlags(&used[j],used_flags));
 }
 OK(cudaMemGetInfo(&f,&t));
 std::vector<B*> cache;
 for(int j=0;j<CMFD_MAX_CACHE_CHUNKS;j++){
  if(available()<1664)break;
  B* ptr=nullptr;
  cudaError_t rc=cudaMalloc(&ptr,4*S);
  if(rc==cudaErrorMemoryAllocation){cudaGetLastError();break;}
  OK(rc);
  if(available()<1600){OK(cudaFree(ptr));break;}
  cache.push_back(ptr);
 }
 int keep=int(cache.size())*4;
 printf("HYBRIDE %d MiB resident | %d MiB NVMe per batch\n",16*keep,16*(L-keep));
 std::vector<B*> resident(L,nullptr);
 int n=0;
 for(int l=0;l<L;l++){
  // Gespiegeld patroon: laag 0 resident, zodat de GPU bij batchstart niet op de eerste pread wacht.
  int q=CMFD_FRONT_RESIDENT?L-1-l:l;
  if((q+1)*keep/L!=q*keep/L){
   resident[l]=cache[n/4]+(n%4)*S;n++;
  }
  B* p=resident[l]?resident[l]:dev[0];
  weight(p,l);
  if(l==0){
   verify(p);
#if CMFD_WEIGHT_PANELS
   if(CMFD_EPILOGUE&&CMFD_XCHECK){guard();xcheck(p,dev[1]);}
#else
   if(CMFD_EPILOGUE&&CMFD_XCHECK){guard();xcheck(p);}
#endif
  }
  OK(cudaMemcpy(buf,p,S,cudaMemcpyDeviceToHost));io(fd,buf,l,true);
 }
 if(input)fclose(input);OK(cudaFree(w));
 if(fsync(fd)){perror("fsync");return 8;}
 printf("Bank gereed, RAM beschikbaar %ld MiB\n",available());
 if(CMFD_PROFILE){
  // Diagnostic only: GEMM/epilogue split at B8 on one resident layer. Timing is
  // data-independent; run() re-initialises x afterwards.
  B* p=nullptr;for(int l=0;l<L&&!p;l++)p=resident[l];
  if(p){
   const int reps=32;
   init(8,0,false);gemm_only(p,8);epilogue_ref(0,8,0,nullptr);epilogue_new(0,8,0,nullptr);
   OK(cudaDeviceSynchronize());
   auto t0=Clock::now();
   for(int i=0;i<reps;i++)gemm_only(p,8);
   OK(cudaDeviceSynchronize());double tg=seconds(t0)*1e3/reps;
   t0=Clock::now();
   for(int i=0;i<reps;i++)epilogue_ref(0,8,0,nullptr);
   OK(cudaDeviceSynchronize());double tr=seconds(t0)*1e3/reps;
   t0=Clock::now();
   for(int i=0;i<reps;i++)epilogue_new(0,8,0,nullptr);
   OK(cudaDeviceSynchronize());double tn=seconds(t0)*1e3/reps;
   t0=Clock::now();
   for(int i=0;i<reps;i++){gemm_only(p,8);epilogue_ref(0,8,0,nullptr);}
   OK(cudaDeviceSynchronize());double lr=seconds(t0)*1e3/reps;
   t0=Clock::now();
   for(int i=0;i<reps;i++){gemm_only(p,8);epilogue_new(0,8,0,nullptr);}
   OK(cudaDeviceSynchronize());double ln=seconds(t0)*1e3/reps;
   printf("PROFIEL B8 ms/laag: gemm %.3f | epiloog ref %.3f | epiloog32 %.3f | laag ref %.3f | laag nieuw %.3f\n",tg,tr,tn,lr,ln);
#if CMFD_FOLD_SUMS
   // Existing profile above still measures packed production. Time both
   // complete paths here in ABBA order, with identical inputs per block.
   auto pair_ms=[&](bool fold){
    init(8,0,fold);
    auto step=[&](){
     gemm_only(p,8,fold);
     if(fold)epilogue_fold(0,8,nullptr);
     else epilogue_new(0,8,0,nullptr);
    };
    step();OK(cudaDeviceSynchronize());
    auto start=Clock::now();
    for(int i=0;i<reps;i++)step();
    OK(cudaDeviceSynchronize());return seconds(start)*1e3/reps;
   };
   double a1=pair_ms(false),b1=pair_ms(true);
   double b2=pair_ms(true),a2=pair_ms(false);
   init(8,0);gemm_only(p,8,true);epilogue_fold(0,8,nullptr);
   OK(cudaDeviceSynchronize());
   t0=Clock::now();
   for(int i=0;i<reps;i++)gemm_only(p,8,true);
   OK(cudaDeviceSynchronize());double fg=seconds(t0)*1e3/reps;
   t0=Clock::now();
   for(int i=0;i<reps;i++)epilogue_fold(0,8,nullptr);
   OK(cudaDeviceSynchronize());double fe=seconds(t0)*1e3/reps;
   printf("PROFIEL B8 fold ms: ABBA %.3f %.3f %.3f %.3f | producer %.3f | consumer %.3f\n",
          a1,b1,b2,a2,fg,fe);
#endif
  }
 }
 std::vector<unsigned> reference(A*BATCH),got(A*BATCH);
 auto run=[&](int mode,int count,int first,bool save,bool cancelable){
#if CMFD_PROFILE
  // CPU time excludes sleep and time spent on other threads (including the watchdog).
  int waits=0;
  double wait_ms=0,wait_cpu_ms=0;
  bool cpu_clock_ok=true;
#endif
  guard();OK(cudaDeviceSynchronize());auto start=Clock::now();
  init(count,first);int reads=0;double slow_ms=0;int slow_layer=-1;phase(PH_SUBMIT,0);
  for(int l=0;l<L;l++){
   if(l%32==0)guard();
   if(cancelable && l%4==0 && access("cancel.job",F_OK)==0){
     OK(cudaDeviceSynchronize());
     phase(PH_QUIET);return -1.0;
   }
   B* p=mode?resident[l]:nullptr;
   if(!p){
    int slot=reads%2;
    if(mode<2)OK(cudaDeviceSynchronize());
    // Direct read for the next layer while the GPU processes earlier work.
    phase(PH_NVME,l);auto t0=Clock::now();
    io(fd,buf,l,false);
    double ms=seconds(t0)*1e3;if(ms>slow_ms){slow_ms=ms;slow_layer=l;}
    // Wacht tot de laag die dev[slot] het laatst las klaar is; daarna zijn
    // stage[slot] en dev[slot] beide vrij. Houdt de host max. 2 reads vooruit.
    phase(PH_GPU,l);
    if(reads>=2){
#if CMFD_PROFILE
     timespec before{},after{};
     auto wait_start=Clock::now();
     if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&before))cpu_clock_ok=false;
#endif
     OK(cudaEventSynchronize(used[slot]));
#if CMFD_PROFILE
     if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&after))cpu_clock_ok=false;
     wait_ms+=seconds(wait_start)*1e3;
     wait_cpu_ms+=(after.tv_sec-before.tv_sec)*1e3+(after.tv_nsec-before.tv_nsec)*1e-6;
     waits++;
#endif
    }
    phase(PH_HOST,l);
    memcpy(stage[slot],buf,S);
    p=dev[slot];
    // Upload op eigen stream: overlapt met de GEMM's van eerdere lagen.
    OK(cudaMemcpyAsync(p,stage[slot],S,cudaMemcpyHostToDevice,up));
    OK(cudaEventRecord(copied[slot],up));
    OK(cudaStreamWaitEvent(0,copied[slot],0));
    reads++;phase(PH_SUBMIT,l);
    layer(p,l,count,first);
    OK(cudaEventRecord(used[slot],0));
    continue;
   }
   layer(p,l,count,first);
  }
  phase(PH_GPU,L);
  OK(cudaDeviceSynchronize());double d=seconds(start);
#if CMFD_PROFILE
  printf("PROFIEL B%d used blocking=%d waits=%d wall_ms=%.3f thread_cpu_ms=%.3f\n",
         count,int(CMFD_BLOCK_USED),waits,wait_ms,cpu_clock_ok?wait_cpu_ms:-1.0);
#endif
  if(slow_ms>=50)printf("NVME TRAAG max pread %.1f ms laag %d\n",slow_ms,slow_layer);
  phase(PH_FILE);
  OK(cudaMemcpy(got.data(),result,4*count*A,cudaMemcpyDeviceToHost));
  if(save)memcpy(reference.data()+first*A,got.data(),4*count*A);
  else if(memcmp(reference.data()+first*A,got.data(),4*count*A)){puts("STOP V4 batch mismatch");exit(14);}
  printf("V4 B%d index %d | %.4f s | %.4f passes/s | %s\n",count,first,d,count/d,save?"referentie":"OK");
  return count/d;
 };
 auto writefinal=[&](int count){
  FILE* fp=fopen("final.tmp","wb");
  if(!fp||fwrite(reference.data(),4,size_t(count)*A,fp)!=size_t(count)*A||fclose(fp)||rename("final.tmp","final.bin"))exit(23);
 };
 run(2,8,0,true,false);writefinal(8);puts("PARITY_READY");phase(PH_QUIET);
 char command[32];
 while(fgets(command,sizeof(command),stdin)){
  if(!strcmp(command,"QUIT\n"))break;
  int batch=!strcmp(command,"GO4\n")?4:!strcmp(command,"GO8\n")?8:0; if(!batch)return 25;
  FILE* cf=fopen("coeff","rb");
  if(!cf||fread(coeff,1,sizeof(coeff),cf)!=sizeof(coeff)||fgetc(cf)!=EOF||fclose(cf))return 19;
  OK(cudaMemcpy(c,coeff,sizeof(coeff),cudaMemcpyHostToDevice));
  if(run(2,batch,0,true,true)<0){
    puts("BATCH_CANCELLED");
   } else {
    writefinal(batch);puts("BATCH_READY");
   }
  phase(PH_QUIET);
 }
 close(fd);free(buf);
 puts("CMFD trial worker afgesloten.");
}
