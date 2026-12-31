// Compiled to embedded PTX at build time. No runtime compiler or CPU fallback.
constexpr int threads = 256;
template<class T> __device__ T combine(T x, T y, int op) {
    if (op == AXON_OP_MAX) return isnan(x) || x > y ? x : y;
    if (op == AXON_OP_MIN) return isnan(x) || x < y ? x : y;
    return x + y;
}
template<class T> __device__ T reduce(T v, T *shared, int op = AXON_OP_SUM) {
    int i = threadIdx.x;
    for (int step=16; step; step/=2)
        v = combine(v, __shfl_down_sync(0xffffffffu, v, step), op);
    if ((i & 31) == 0) shared[i/32] = v;
    __syncthreads();
    if (i < 32) {
        v = shared[i % (threads/32)];
        for (int step=threads/64; step; step/=2)
            v = combine(v, __shfl_down_sync(0xffffffffu, v, step), op);
        if (!i) shared[0] = v;
    }
    __syncthreads();
    v = shared[0];
    __syncthreads();
    return v;
}

// Both variants reduce in the original order and round the probability
// before consuming the value. Unmasked NaNs and infinities retain the
// original softmax semantics. Masked rows never divide by their zero sum.
template<class T>
__device__ void softmax_stats(const T *a, const T *mask, int n, T scale, T *tmp,
                              T &high, T &denom) {
    T v = -(T)__int_as_float(0x7f800000);
    for (int j=threadIdx.x; j<n; j+=threads)
        if (!mask || mask[j]!=0) v = combine(v,a[j]*scale,AXON_OP_MAX);
    high = reduce(v,tmp,AXON_OP_MAX);
    v = 0;
    for (int j=threadIdx.x; j<n; j+=threads)
        if (!mask || mask[j]!=0) v += exp(a[j]*scale-high);
    denom = reduce(v,tmp);
}

// A folded ADD must preserve its original intermediate rounding. The
// explicit ADD_LAYER_NORM operator has always accumulated the sum in FP64.
template<class T>
__device__ double norm_value(const T *a, const T *res, int j, bool round_add) {
    if (round_add && res) return double(a[j]+res[j]) + 0.;
    return double(a[j]) + (res ? double(res[j]) : 0.);
}

template<class T>
__device__ void rows(int op, const T *a, const T *b, const T *c, T *out,
                     int m, int n, int width, T eps, T scale, int round_add) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const long long at = (long long)row*n;
    a += at;
    if (op==AXON_OP_TRANSPOSE) {
        for (int j=tid; j<n; j+=threads) out[(long long)j*m+row] = a[j];
        return;
    }
    T *y = out + (long long)row*width;
    __shared__ T tmp[threads];
    T v = 0;
    const T inf = (T)__int_as_float(0x7f800000);
    if (op <= AXON_OP_MIN) {
        if (op == AXON_OP_MAX) v = -inf;
        if (op == AXON_OP_MIN) v = inf;
        for (int j=tid; j<n; j+=threads) v = combine(v,a[j],op);
        v = reduce(v,tmp,op);
        if (!tid) y[0] = op == AXON_OP_MEAN ? v/T(n) : v;
        return;
    }
    if (op <= AXON_OP_MASKED_POOL) {
        const T *mask = b ? b+at : nullptr;
        T high, denom;
        softmax_stats(a,mask,n,scale,tmp,high,denom);
        if (op != AXON_OP_MASKED_POOL) {
            for (int j=tid; j<n; j+=threads)
                y[j] = mask && mask[j]==0 ? T(0) : exp(a[j]*scale-high)/denom;
            return;
        }
        // Each warp handles every eighth token. Adjacent lanes read
        // adjacent features. Normalize before multiplying to avoid overflowing
        // e.g. an average of two finite values near the largest float.
        c += at*width;
        int warp = tid/32, lane = tid%32;
        for (int d0=0; d0<width; d0+=32) {
            const int d = d0+lane;
            T sum = 0;
            for (int j=warp; j<n; j+=threads/32) {
                T weight = !lane && mask[j]!=0 ? exp(a[j]*scale-high)/denom : T(0);
                weight = __shfl_sync(0xffffffffu, weight, 0);
                if (d<width && weight!=0) sum += weight*c[(long long)j*width+d];
            }
            tmp[tid] = sum;
            __syncthreads();
            if (!warp && d<width) {
                for (int i=32; i<threads; i+=32) sum += tmp[i+lane];
                y[d] = sum;
            }
            __syncthreads();
        }
        return;
    }
    if (op <= AXON_OP_ADD_LAYER_NORM) {
        // Center first to keep constant rows exactly zero even when the sum
        // is not representable in the input precision. Accumulate in FP64.
        __shared__ double moments[threads/32];
        const T *res = op == AXON_OP_ADD_LAYER_NORM ? b+at : nullptr;
        const double anchor = op == AXON_OP_RMS_NORM ? 0. : norm_value(a,res,0,round_add);
        double mean_delta = 0;
        if (op != AXON_OP_RMS_NORM) {
            double sum = 0;
            for (int j=tid; j<n; j+=threads)
                sum += norm_value(a,res,j,round_add) - anchor;
            mean_delta = reduce(sum,moments)/n;
        }
        double square = 0;
        for (int j=tid; j<n; j+=threads) {
            double x = norm_value(a,res,j,round_add) - anchor - mean_delta;
            square += x*x;
        }
        double inv = 1./sqrt(reduce(square,moments)/n + eps);
        for (int j=tid; j<n; j+=threads) {
            double x = (norm_value(a,res,j,round_add) - anchor - mean_delta)*inv;
            if (!res && b) x *= b[j];
            if (c) x += c[j];
            y[j] = T(x);
        }
        return;
    }
    for (int j=tid; j<n; j+=threads) {
        T x = a[j];
        if (op==AXON_OP_ADD) y[j] = x+b[at+j];
        else if (op==AXON_OP_MUL) y[j] = x*b[at+j];
        else if (op==AXON_OP_ADD_BIAS) y[j] = x+b[j];
        else if (op==AXON_OP_RELU) y[j] = x < 0 ? T(0) : x;
        else if (op==AXON_OP_TANH) y[j] = tanh(x);
        else if (op==AXON_OP_SIGMOID) y[j] = T(1)/(T(1)+exp(-x));
        else if (op==AXON_OP_SOFTPLUS) y[j] = x>T(20) ? x : log1p(exp(x));
        else if (op==AXON_OP_SILU) y[j] = x/(1+exp(-x));
        else y[j] = T(0.5)*x*(1+erf(x*T(0.7071067811865475244)));
    }
}
#define ROWS(T, F) extern "C" __global__ void F(int op, const T *a, const T *b, const T *c, T *y, \
    int m, int n, int width, T eps, T scale, int round_add) {rows(op,a,b,c,y,m,n,width,eps,scale,round_add);}
ROWS(float,rows32)
ROWS(double,rows64)

// At most 32 inputs per row. The original block reduction's other seven
// warps contain only identities. Keep its first warp's exact combine order.
template<int op, unsigned lanes=32, class T>
__device__ __forceinline__ T warp_reduce(T v) {
    for (int step=lanes/2; step; step/=2)
        v=combine(v,__shfl_down_sync(0xffffffffu,v,step,lanes),op);
    return __shfl_sync(0xffffffffu,v,0,lanes);
}

template<int op, unsigned lanes=32>
__device__ __forceinline__ void warp_row(const float* a, const float* b, const float* c,
                                        float* y, unsigned m, unsigned n, float eps, float scale) {
    const unsigned row=blockIdx.x*(128/lanes)+threadIdx.x/lanes;
    // A partial final warp must participate in every shuffle, even when
    // only one of the four independent rows has any live elements.
    if constexpr (lanes==32) { if (row>=m) return; }
    const unsigned lane=threadIdx.x%lanes, at=row*n;
    const bool live=row<m && lane<n;
    const float x=live ? a[at+lane] : 0.f;
    if constexpr (op==AXON_OP_SUM) {
        const float sum=warp_reduce<AXON_OP_SUM,lanes>(0.f+x);
        if (live && !lane) y[row]=sum;
    } else if constexpr (op==AXON_OP_SOFTMAX) {
        const float high=warp_reduce<AXON_OP_MAX,lanes>(live ? x*scale : -__int_as_float(0x7f800000));
        const float e=live ? exp(x*scale-high) : 0.f;
        const float denom=warp_reduce<AXON_OP_SUM,lanes>(e);
        if (live) y[at+lane]=e/denom;
    } else if constexpr (op==AXON_OP_LAYER_NORM) {
        const double anchor=double(lanes==32 ? a[at] : __shfl_sync(0xffffffffu,x,0,lanes))+0.;
        const double delta=live ? (double(x)+0.)-anchor : 0.;
        const double mean_delta=warp_reduce<AXON_OP_SUM,lanes>(0.+delta)/n;
        const double centered=delta-mean_delta;
        const double square=warp_reduce<AXON_OP_SUM,lanes>(live ? centered*centered : 0.);
        const double inv=1./sqrt(square/n+eps);
        if (live) {
            double value=centered*inv;
            if (b) value*=b[lane];
            if (c) value+=c[lane];
            y[at+lane]=float(value);
        }
    }
}
#define WARP_ROW(F, OP, LANES) extern "C" __global__ void F(const float* a, const float* b, const float* c, \
    float* y, unsigned m, unsigned n, float eps, float scale) { warp_row<OP,LANES>(a,b,c,y,m,n,eps,scale); }
WARP_ROW(warp_sum,AXON_OP_SUM,32)
WARP_ROW(warp_softmax,AXON_OP_SOFTMAX,32)
WARP_ROW(warp_layer_norm,AXON_OP_LAYER_NORM,32)
WARP_ROW(subwarp_sum,AXON_OP_SUM,8)
WARP_ROW(subwarp_softmax,AXON_OP_SOFTMAX,8)
WARP_ROW(subwarp_layer_norm,AXON_OP_LAYER_NORM,8)
#undef WARP_ROW

// Shift by the first element before computing moments, so identical rows
// have exactly zero variance even at large offsets. Scale the spread and
// epsilon together to keep the FP32 sum of squares in a safe range.
extern "C" __global__ void warp_layer_norm_fp32(const float* a, const float* b, const float* c,
                                               float* y, unsigned m, unsigned n, float eps, float scale) {
    const unsigned row=blockIdx.x*4+threadIdx.x/32;
    if (row>=m) return;
    const unsigned lane=threadIdx.x%32, at=row*n;
    const bool live=lane<n;
    const float delta=live ? a[at+lane]-a[at] : 0.f;
    const float radius=warp_reduce<AXON_OP_MAX>(fabsf(delta));
    if (isfinite(radius)) {
        // max(radius, sqrt(eps)) is positive and normal. Subtract its
        // biased exponent from twice the FP32 bias for a reciprocal power
        // of two. Clamp to the smallest normal factor for the top binade.
        const float bound=fmaxf(radius,sqrtf(eps));
        const unsigned exponent=__float_as_uint(bound)>>23;
        const float factor=__uint_as_float((254u-min(exponent,253u))<<23);
        const float scaled=delta*factor;
        const float mean=warp_reduce<AXON_OP_SUM>(scaled)/n;
        const float centered=live ? scaled-mean : 0.f;
        const float variance=warp_reduce<AXON_OP_SUM>(centered*centered)/n;
        const float denom=variance+(eps*factor)*factor;
        const float normalized=centered/sqrtf(denom);
        const float product=live && b ? normalized*b[lane] : normalized;
        const float result=live && c ? product+c[lane] : product;
        const bool valid=denom>0.f && isfinite(denom) && isfinite(normalized) &&
                         isfinite(product) && isfinite(result);
        if (__all_sync(0xffffffffu,valid)) {
            if (live) y[at+lane]=result;
            return;
        }
    }
    // An overflowing difference or affine term invalidates the whole
    // row. No lane has written to y before this uniform recomputation.
    warp_row<AXON_OP_LAYER_NORM>(a,b,c,y,m,n,eps,scale);
}

// Flatten adjacent rows into one coalesced range. Compile a distinct entry
// per op so no normalization, reduction or dynamic dispatch executes here.
template<int op>
__device__ __forceinline__ void pointwise(const float* a, const float* b, float* y,
                                         unsigned count, unsigned cols) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const float x=a[i];
    if constexpr (op==AXON_OP_ADD_BIAS) y[i]=x+b[i%cols];
    else if constexpr (op==AXON_OP_ADD) y[i]=x+b[i];
    else if constexpr (op==AXON_OP_MUL) y[i]=x*b[i];
    else if constexpr (op==AXON_OP_SILU) y[i]=x/(1+exp(-x));
    else if constexpr (op==AXON_OP_SIGMOID) y[i]=1.f/(1.f+exp(-x));
    else if constexpr (op==AXON_OP_SOFTPLUS) y[i]=x>20.f ? x : log1p(exp(x));
    else if constexpr (op==AXON_OP_RELU) y[i]=x<0.f ? 0.f : x; // preserve -0 and NaN
    else if constexpr (op==AXON_OP_TANH) y[i]=tanh(x);
}
#define COMPACT(F, OP) extern "C" __global__ void F(const float* a, const float* b, float* y, \
    unsigned count, unsigned cols) { pointwise<OP>(a,b,y,count,cols); }
COMPACT(compact_add_bias,AXON_OP_ADD_BIAS)
COMPACT(compact_add,AXON_OP_ADD)
COMPACT(compact_mul,AXON_OP_MUL)
COMPACT(compact_silu,AXON_OP_SILU)
COMPACT(compact_sigmoid,AXON_OP_SIGMOID)
COMPACT(compact_softplus,AXON_OP_SOFTPLUS)
COMPACT(compact_relu,AXON_OP_RELU)
COMPACT(compact_tanh,AXON_OP_TANH)
#undef COMPACT

// The bias add is a separate rounded FP32 operation in the source graph.
extern "C" __global__ void bias_silu(const float* a, const float* bias, float* y,
                                     unsigned count, unsigned cols) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const float z=__fadd_rn(a[i],bias[i%cols]);
    y[i]=z/(1.f+exp(-z));
}

extern "C" __global__ void bias_relu(const float* a, const float* bias, float* y,
                                     unsigned count, unsigned cols) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const float z=__fadd_rn(a[i],bias[i%cols]);
    y[i]=z<0.f ? 0.f : z;
}

// One warp owns two contiguous 32-column halves. Preserve each half's
// reduction order before adding the partials, just as in rows32. Round
// ADD to FP32 before computing the anchored FP64 moments and affine map.
extern "C" __global__ void residual_norm64(const float* a, const float* residual,
        const float* gamma, const float* beta, float* y, unsigned rows, float eps) {
    const unsigned r=blockIdx.x*4+threadIdx.x/32;
    if (r>=rows) return;
    const unsigned lane=threadIdx.x%32, i=64*r+lane;
    const double lo=double(__fadd_rn(a[i],residual[i]))+0.;
    const double hi=double(__fadd_rn(a[i+32],residual[i+32]))+0.;
    const double anchor=__shfl_sync(0xffffffffu,lo,0);
    const double dl=lo-anchor, dh=hi-anchor;
    const double mean=(warp_reduce<AXON_OP_SUM>(dl)+warp_reduce<AXON_OP_SUM>(dh))/64.;
    const double cl=dl-mean, ch=dh-mean;
    const double square=warp_reduce<AXON_OP_SUM>(cl*cl)+warp_reduce<AXON_OP_SUM>(ch*ch);
    const double inv=1./sqrt(square/64.+eps);
    double x=cl*inv, z=ch*inv;
    if (gamma) { x*=gamma[lane]; z*=gamma[lane+32]; }
    if (beta) { x+=beta[lane]; z+=beta[lane+32]; }
    y[i]=float(x);
    y[i+32]=float(z);
}

// Independent grid planes eliminate per-element division by the full
// input size. The planner validates every product and the grid.y bound.
extern "C" __global__ void repeat_rows_grid(const float* a, float* y, unsigned count) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) y[blockIdx.y*count+i]=a[i];
}

template<bool multiply>
__device__ __forceinline__ void broadcast_rows(const float* a, const float* b, float* y,
                                              unsigned cols, unsigned groups,
                                              unsigned b_rows, unsigned b_cols) {
    const unsigned row=blockIdx.y*gridDim.x+blockIdx.x;
    const unsigned start=(row/groups%b_rows)*b_cols;
    for (unsigned j=threadIdx.x; j<cols; j+=blockDim.x) {
        const float x=a[blockIdx.x*cols+j];
        const float v=b[start+(b_cols==1 ? 0 : j)];
        y[row*cols+j]=multiply ? x*v : x+v;
    }
}
#define BROADCAST_ROWS(F, MUL) extern "C" __global__ void F(const float* a,const float* b,float* y, \
    unsigned cols,unsigned groups,unsigned b_rows,unsigned b_cols) { \
    broadcast_rows<MUL>(a,b,y,cols,groups,b_rows,b_cols); }
BROADCAST_ROWS(broadcast_add_rows,false)
BROADCAST_ROWS(broadcast_mul_rows,true)
#undef BROADCAST_ROWS

// One thread per packed result element. The host validates dimensions,
// products and offsets before launch. Sources can share storage, y cannot.
extern "C" __global__ void packed32(unsigned op, const float *a, const float *b, const float *c,
                                    float *y, int count, int rows, int cols, int width, int groups,
                                    int offset, int b_rows, int b_cols) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    const int row=i/width, col=i%width;
    switch (op) {
    case AXON_OP_RESHAPE:
        y[i]=a[i];
        break;
    case AXON_OP_SLICE_COLS:
        y[i]=a[row*cols+offset+col];
        break;
    case AXON_OP_REPEAT_ROWS:
        y[i]=a[i%(rows*cols)];
        break;
    case AXON_OP_BATCH_TRANSPOSE:
        // Output (group, feature, sample) from (group, sample, feature).
        y[i]=a[((row/cols)*width+col)*cols+row%cols];
        break;
    case AXON_OP_SWAP_GROUPS:
        y[i]=a[((row%groups)*(rows/groups)+row/groups)*cols+col];
        break;
    case AXON_OP_BROADCAST_MUL:
    case AXON_OP_BROADCAST_ADD: {
        const float v=b[(row/groups%b_rows)*b_cols+(b_cols==1 ? 0 : col)];
        y[i]=op==AXON_OP_BROADCAST_MUL ? a[i]*v : a[i]+v;
        break;
    }
    case AXON_OP_WHERE_COLS:
        y[i]=c[col]!=0 ? a[i] : b[i];
        break;
    case AXON_OP_SLICE_ROWS:
        y[i]=a[offset*cols+i];
        break;
    case AXON_OP_GROUP_SUM: {
        double sum=0;
        for (int j=0; j<groups; ++j)
            sum+=a[(row*groups+j)*cols+col];
        y[i]=float(sum);
        break;
    }
    }
}

// Coalesce both reads and writes. Padding the column stride by one
// avoids a full-warp bank conflict when the tile is read transposed.
// Flatten the grid so tall and wide inputs are not limited to 65535 tiles.
template<class T>
__device__ void transpose_tile(const T *x, T *y, int m, int n) {
    __shared__ T tile[32][33];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const long long across = (n + 31LL) / 32;
    const long long count = ((m + 31LL) / 32) * across;
    for (long long k = blockIdx.x; k < count; k += gridDim.x) {
        const int a = int(k / across) * 32, b = int(k % across) * 32;
        #pragma unroll
        for (int j = 0; j < 32; j += 8)
            if (a + ty + j < m && b + tx < n)
                tile[ty+j][tx] = x[(long long)(a+ty+j)*n + b+tx];
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 32; j += 8)
            if (b + ty + j < n && a + tx < m)
                y[(long long)(b+ty+j)*m + a+tx] = tile[tx][ty+j];
        __syncthreads();
    }
}

// One warp loads consecutive features of one token at a time. The first
// pass partitions each row across blocks. The second sums the resulting
// partial vectors in a fixed order, without atomics. Normalization has
// already been performed by the same masked softmax as the original path.
template<class T, bool weighted, bool fused=false>
__device__ void pool_tile(const T *weights, const T *values, T *out,
                          int n, int width, int tiles, int tokens,
                          const T *a=nullptr, const T *mask=nullptr, T scale=T(1)) {
    __shared__ T sums[threads];
    const int tid = threadIdx.x;
    const int d = blockIdx.y * 32 + tid % 32;
    const int row = weighted ? int(blockIdx.x) / tiles : int(blockIdx.x);
    const int first = weighted ? int(blockIdx.x % tiles) * tokens : 0;
    const int last = weighted ? min(n, first + tokens) : tiles;
    const long long base = (long long)row * (weighted ? n : tiles);
    __shared__ T tile[threads];
    if constexpr (fused) {
        // Each tile owns at most one score per thread. The normalized
        // weight is shared by all feature lanes instead of going to DRAM.
        const long long index = base + first + tid;
        if (first + tid < last)
            tile[tid] = mask[index] == 0 ? T(0) :
                exp(a[index]*scale-weights[2*row])/weights[2*row+1];
        __syncthreads();
    }
    T sum = 0;
    if (d < width) {
        for (int j = first + tid / 32; j < last; j += threads / 32) {
            const long long token = base + j;
            if constexpr (weighted) {
                const T w = fused ? tile[j-first] : weights[token];
                // Masked and zero-probability tokens cannot propagate NaN.
                if (w != 0) sum += w * values[token*width + d];
            } else {
                sum += values[token*width + d];
            }
        }
    }
    sums[tid] = sum;
    __syncthreads();
    if (tid < 32 && d < width) {
        #pragma unroll
        for (int i = 32; i < threads; i += 32) sum += sums[i+tid];
        out[(long long)blockIdx.x*width + d] = sum;
    }
}

#define TILES(T, TRANSPOSE, PARTIAL, FINISH) \
extern "C" __global__ void TRANSPOSE(const T *x, T *y, int m, int n) { \
    transpose_tile(x, y, m, n); \
} \
extern "C" __global__ void PARTIAL(const T *weights, const T *values, T *out, \
                                   int n, int width, int tiles, int tokens) { \
    pool_tile<T,true>(weights, values, out, n, width, tiles, tokens); \
} \
extern "C" __global__ void FINISH(const T *values, T *out, int width, int tiles) { \
    pool_tile<T,false>(nullptr, values, out, 0, width, tiles, 0); \
}
TILES(float,transpose32,partial32,finish32)
TILES(double,transpose64,partial64,finish64)

#define FUSED(T, STATS, WEIGHTED) \
extern "C" __global__ void STATS(const T *scores, const T *mask, T *stats, int n, T scale) { \
    __shared__ T tmp[threads/32]; \
    const long long offset = (long long)blockIdx.x*n; \
    T high, denom; \
    softmax_stats(scores+offset, mask+offset, n, scale, tmp, high, denom); \
    if (!threadIdx.x) { stats[2*blockIdx.x] = high; stats[2*blockIdx.x+1] = denom; } \
} \
extern "C" __global__ void WEIGHTED(const T *stats, const T *values, T *out, \
    int n, int width, int tiles, int tokens, const T *scores, const T *mask, T scale) { \
    pool_tile<T,true,true>(stats, values, out, n, width, tiles, tokens, scores, mask, scale); \
}
FUSED(float,stats32,weighted32)
FUSED(double,stats64,weighted64)

// Attention requires finite visible dot products and shifted scores. The
// general softmax operator accepts -infinity, which would hide an overflow
// here. A poisoned denominator reaches the checked host merge/output even
// when all the other scores are finite. Fully masked rows still have l=0.
extern "C" __global__ void attention_softmax32(float* scores, const float* mask,
                                              float* stats, int n, float scale) {
    __shared__ float tmp[threads/32];
    const int tid=threadIdx.x;
    scores+=(long long)blockIdx.x*n;
    float local=-__int_as_float(0x7f800000);
    for (int j=tid; j<n; j+=threads)
        if (!mask || mask[j]!=0) local=combine(local,scores[j]*scale,AXON_OP_MAX);
    const float high=reduce(local,tmp,AXON_OP_MAX);
    local=0;
    for (int j=tid; j<n; j+=threads) {
        if (mask && mask[j]==0) continue;
        const float shifted=scores[j]*scale-high;
        const float weight=isfinite(shifted) ? expf(shifted) : __int_as_float(0x7fc00000);
        local+=weight;
        if (!stats && n>threads) scores[j]=weight;
    }
    const float total=reduce(local,tmp);
    if (stats) {
        // SplitAttention passes one row at a time and keeps its logits.
        if (!tid) { stats[0]=high; stats[1]=total; }
    } else if (n<=threads) {
        if (tid<n) scores[tid]=local/total;
    } else {
        for (int j=tid; j<n; j+=threads) scores[j]/=total;
    }
}

// Dense resident attention. One block owns a query and each warp computes
// one score at a time. The score vector never leaves the block. Host-side
// placement checks guarantee 1..128 keys, width 64 and no mask or split.
extern "C" __global__ void attention_dense64(const float *queries, const float *keys,
                                           const float *values, float *out,
                                           int tokens, int group_rows) {
    __shared__ float weights[128], sums[threads];
    const int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    const long long row=blockIdx.x, base=(row/group_rows)*tokens*64;
    const auto q=queries+row*64;
    const float x=q[lane], y=q[lane+32];
    for (int token=warp; token<tokens; token+=threads/32) {
        const auto k=keys+base+token*64;
        float dot=x*k[lane]+y*k[lane+32];
        for (int offset=16; offset; offset/=2)
            dot+=__shfl_down_sync(0xffffffffu,dot,offset);
        if (!lane) weights[token]=isfinite(dot) ? dot*.125f : __int_as_float(0x7fc00000);
    }
    __syncthreads();
    const float score=tid<tokens ? weights[tid] : -__int_as_float(0x7f800000);
    const float high=reduce(score,sums,AXON_OP_MAX);
    const float weight=tid<tokens ? expf(score-high) : 0.f;
    const float total=reduce(weight,sums);
    if (tid<tokens) weights[tid]=weight/total;
    __syncthreads();
    // Four disjoint token subsequences per channel. Adjacent lanes load
    // adjacent V elements. Finish their reduction in the first two warps.
    const int channel=tid%64;
    float result=0;
    for (int token=tid/64; token<tokens; token+=threads/64)
        result+=weights[token]*values[base+token*64+channel];
    sums[tid]=result;
    __syncthreads();
    if (tid<64)
        out[row*64+tid]=(sums[tid]+sums[tid+64])+(sums[tid+128]+sums[tid+192]);
}

// One warp owns a full query. A lane keeps one score per 32-token tile
// until the value pass, where it owns a pair of adjacent output channels.
// The packed K snapshot is [16,tokens,4]. Q, V and output are row-major.
// Each head and row boundary stays aligned to the vector type it uses.
template<int tiles>
__device__ __forceinline__ void attention_warp_row(const float4* q, const float4* k,
                                                    const float2* v, float2* y, int tokens) {
    const int lane=threadIdx.x;
    float scores[tiles];
    float high=-__int_as_float(0x7f800000);
    #pragma unroll
    for (int i=0; i<tiles; ++i) {
        const int t=32*i+lane;
        if (t<tokens) {
            // Keep the reference eight-lane summation order, including
            // rounding the products before adding cancelling terms.
            float partial[8]={};
            #pragma unroll
            for (int j=0; j<16; ++j) {
                const auto x=q[j], w=k[j*tokens+t];
                const int d=(j&1)*4;
                partial[d]=__fadd_rn(partial[d],__fmul_rn(x.x,w.x));
                partial[d+1]=__fadd_rn(partial[d+1],__fmul_rn(x.y,w.y));
                partial[d+2]=__fadd_rn(partial[d+2],__fmul_rn(x.z,w.z));
                partial[d+3]=__fadd_rn(partial[d+3],__fmul_rn(x.w,w.w));
            }
            float dot=0.f;
            #pragma unroll
            for (int j=0; j<8; ++j) dot=__fadd_rn(dot,partial[j]);
            scores[i]=isfinite(dot) ? dot*.125f : __int_as_float(0x7fc00000);
            high=combine(high,scores[i],AXON_OP_MAX);
        }
    }
    high=warp_reduce<AXON_OP_MAX>(high);
    float total=0.f;
    #pragma unroll
    for (int i=0; i<tiles; ++i) {
        if (32*i+lane<tokens) {
            const float shifted=scores[i]-high;
            scores[i]=isfinite(shifted) ? expf(shifted) : __int_as_float(0x7fc00000);
            total+=scores[i];
        } else scores[i]=0.f;
    }
    total=warp_reduce<AXON_OP_SUM>(total);
    float2 result{0.f,0.f};
    #pragma unroll
    for (int i=0; i<tiles; ++i) {
        const float weight=scores[i]/total;
        // All lanes participate even when the last tile has fewer than
        // 32 live tokens. A lane with no key still writes two outputs.
        const int count=min(32,tokens-32*i);
        #pragma unroll 8
        for (int j=0; j<count; ++j) {
            const auto value=v[(32*i+j)*32+lane];
            const float p=__shfl_sync(0xffffffffu,weight,j);
            result.x+=p*value.x;
            result.y+=p*value.y;
        }
    }
    y[lane]=result;
}

extern "C" __global__ void attention_warp64(const float4* queries, const float4* keys,
                                           const float2* values, float2* out,
                                           int tokens, int group_rows) {
    const long long row=blockIdx.x, first=(row/group_rows)*tokens;
    const auto *q=queries+row*16, *k=keys+first*16;
    const auto* v=values+first*32;
    auto* y=out+row*32;
    if (tokens<=64) attention_warp_row<2>(q,k,v,y,tokens);
    else attention_warp_row<4>(q,k,v,y,tokens);
}
