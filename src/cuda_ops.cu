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

template<class T>
__device__ void rows(int op, const T *a, const T *b, const T *c, T *out,
                     int m, int n, int width, T eps, T scale) {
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
        v = -inf;
        for (int j=tid; j<n; j+=threads)
            if (!mask || mask[j]!=0) v = combine(v,a[j]*scale,AXON_OP_MAX);
        const T high = reduce(v,tmp,AXON_OP_MAX);
        v = 0;
        for (int j=tid; j<n; j+=threads)
            if (!mask || mask[j]!=0) v += exp(a[j]*scale-high);
        const T denom = reduce(v,tmp);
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
        const double anchor = op == AXON_OP_RMS_NORM ? 0. : double(a[0]) + (res ? res[0] : 0.);
        double mean_delta = 0;
        if (op != AXON_OP_RMS_NORM) {
            double sum = 0;
            for (int j=tid; j<n; j+=threads)
                sum += (double(a[j]) + (res ? res[j] : 0.)) - anchor;
            mean_delta = reduce(sum,moments)/n;
        }
        double square = 0;
        for (int j=tid; j<n; j+=threads) {
            double x = double(a[j]) + (res ? res[j] : 0.) - anchor - mean_delta;
            square += x*x;
        }
        double inv = 1./sqrt(reduce(square,moments)/n + eps);
        for (int j=tid; j<n; j+=threads) {
            double x = (double(a[j]) + (res ? res[j] : 0.) - anchor - mean_delta)*inv;
            if (!res && b) x *= b[j];
            if (c) x += c[j];
            y[j] = T(x);
        }
        return;
    }
    for (int j=tid; j<n; j+=threads) {
        T x = a[j];
        if (op==AXON_OP_ADD) y[j] = x+b[at+j];
        else if (op==AXON_OP_RELU) y[j] = x < 0 ? T(0) : x;
        else if (op==AXON_OP_SILU) y[j] = x/(1+exp(-x));
        else y[j] = T(0.5)*x*(1+erf(x*T(0.7071067811865475244)));
    }
}
#define ROWS(T, F) extern "C" __global__ void F(int op, const T *a, const T *b, const T *c, T *y, \
    int m, int n, int width, T eps, T scale) {rows(op,a,b,c,y,m,n,width,eps,scale);}
ROWS(float,rows32)
ROWS(double,rows64)
