// A bond contributes ZZ (no flip), or X_i X_j (1-Z_i Z_j) (flip both).
// Bucket products by flip mask, then evaluate every sign polynomial by FWHT.
#include <algorithm>
#include <vector>

namespace {
struct Entry { int sign_mask, signed_index; };

void expand(const int *edges, int index, int flip, int sign,
            std::vector<std::vector<Entry>> &buckets) {
    if (!*edges) {
        buckets[flip].push_back({sign, index});
        return;
    }
    int pair = *edges;
    expand(edges+1, index, flip, sign|pair, buckets);
    expand(edges+1, index, flip|pair, sign, buckets);
    expand(edges+1, -index, flip|pair, sign|pair, buckets);
}

void walsh(double *x, int size) {
    for (int d = 1; d < size; d *= 2)
        for (int i = 0; i < size; i += 2*d) {
            #pragma omp simd
            for (int j = i; j < i+d; ++j) {
                double a = x[j], b = x[j+d];
                x[j] = a+b;
                x[j+d] = a-b;
            }
        }
}
}

// With reverse=true, return the adjoint on vv^T without forming that matrix.
extern "C" void apply(int k, int n, int count, const int *edges, const int *bits,
                      const int *maps, const double *input, double *output, int reverse) {
    int size = 1<<k;
    std::vector<std::vector<Entry>> buckets(size);
    for (int i = 0; i < count; ++i)
        expand(edges+i*(k/2+1), i+1, 0, 0, buckets);
    std::vector<int> lookup(size, -1);
    for (int i = 0; i < n; ++i) lookup[bits[i]] = i;
    #pragma omp parallel
    {
        std::vector<double> buf(size), grad(count);
        #pragma omp for schedule(dynamic, 8)
        for (int flip = 0; flip < size; ++flip) {
            if (buckets[flip].empty()) continue;
            std::fill(buf.begin(), buf.end(), 0.);
            if (reverse) {
                for (int i = 0; i < n; ++i) {
                    int j = lookup[bits[i]^flip];
                    if (j < 0) continue;
                    for (int g = 0; g < 8; ++g)
                        buf[bits[i]] += input[maps[g*n+i]]*input[maps[g*n+j]]/8;
                }
            } else {
                for (auto e : buckets[flip]) {
                    int t = e.signed_index;
                    buf[e.sign_mask] += t > 0 ? input[t-1] : -input[-t-1];
                }
            }
            walsh(buf.data(), size);
            if (reverse) {
                for (auto e : buckets[flip]) {
                    int t = e.signed_index;
                    if (t > 0) grad[t-1] += buf[e.sign_mask];
                    else grad[-t-1] -= buf[e.sign_mask];
                }
            } else {
                for (int i = 0; i < n; ++i) {
                    int j = lookup[bits[i]^flip];
                    if (j >= 0) output[i*n+j] = buf[bits[i]];
                }
            }
        }
        if (reverse) {
            #pragma omp critical
            for (int i = 0; i < count; ++i) output[i] += grad[i];
        }
    }
}
