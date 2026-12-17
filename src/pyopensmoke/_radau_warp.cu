// Warp substitution for a single RHS. T, N and permutation format are compile-time constants.
struct Z { double re, im; };
__device__ Z operator-(Z a, Z b) { return {a.re - b.re, a.im - b.im}; }
__device__ Z operator*(Z a, Z b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
__device__ Z operator/(Z a, Z b) {
    // Smith division for ordinary inputs. Scale extreme exponents first so
    // that finite sums in the numerator or denominator cannot overflow.
    double am = fmax(fabs(a.re), fabs(a.im)), bm = fmax(fabs(b.re), fabs(b.im));
    if ((am >= 0x1p1022 || bm >= 0x1p1022 || bm < 0x1p-1022)
            && isfinite(am) && isfinite(bm) && bm > 0) {
        int ea = am == 0 ? 0 : ilogb(am), eb = ilogb(bm);
        double ar = scalbn(a.re, -ea), ai = scalbn(a.im, -ea);
        double br = scalbn(b.re, -eb), bi = scalbn(b.im, -eb);
        double d = br * br + bi * bi;
        return {scalbn((ar * br + ai * bi) / d, ea - eb),
                scalbn((ai * br - ar * bi) / d, ea - eb)};
    }
    if (fabs(b.re) >= fabs(b.im)) {
        double r = b.im / b.re, d = b.re + r * b.im;
        return {(a.re + r * a.im) / d, (a.im - r * a.re) / d};
    }
    double r = b.re / b.im, d = b.im + r * b.re;
    return {(r * a.re + a.im) / d, (r * a.im - a.re) / d};
}
__device__ double shuffle(double x, int src) { return __shfl_sync(0xffffffff, x, src); }
__device__ Z shuffle(Z x, int src) { return {shuffle(x.re, src), shuffle(x.im, src)}; }

extern "C" __global__ void dense_solve(const T* lu, const int* perm, const T* rhs, T* out,
                                       int batch, int sb, int sr) {
    long long b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (b >= batch) return;
    int src = lane;
    if (TORCH_PIVOTS) {
        // Reverse the application of LAPACK's one-based swaps to obtain the source RHS row.
        int pivot = lane < N ? perm[b * N + lane] - 1 : 0;
        #pragma unroll
        for (int k = N - 1; k >= 0; --k) {
            int p = __shfl_sync(0xffffffff, pivot, k);
            src = src == k ? p : (src == p ? k : src);
        }
    } else if (PIVOT && lane < N) {
        src = perm[b * N + lane];
    }
    T x = lane < N ? rhs[b * sb + src * sr] : T{};
    lu += b * N * N;
    #pragma unroll
    for (int k = 0; k < N - 1; ++k) {
        T y = shuffle(x, k);
        if (lane > k && lane < N) x = x - lu[k * N + lane] * y;
    }
    #pragma unroll
    for (int k = N - 1; k >= 0; --k) {
        if (lane == k) x = x / lu[k * N + k];
        T y = shuffle(x, k);
        if (lane < k) x = x - lu[k * N + lane] * y;
    }
    if (lane < N) out[b * N + lane] = x;
}
