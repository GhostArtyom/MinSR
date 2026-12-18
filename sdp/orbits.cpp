// Translation, C4v and spin inversion, all characters +1. Build H directly
// on normalized orbit sums, never on the full zero-magnetization basis.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using Word = uint64_t;
constexpr int L = SIDE, N = L*L, R = 1 << L;
static_assert(L == 4 || L == 6);
constexpr Word mask = (Word(1) << N)-1;
struct Action { int col, flip; };
struct Row {
    int best = R;
    std::vector<Action> actions;
    int image[2*L][2];
};
static Row table[R];
static Word trans[L][R];

static void init() {
    for (int a=0; a<R; ++a) {
        Row &row = table[a];
        row.actions.clear();
        for (int i=0; i<L; ++i)
            for (int j=0; j<L; ++j)
                trans[i][a] |= Word((a >> j)&1) << (j*L+i);
        for (int col=0; col<2*L; ++col) {
            int b=0;
            for (int j=0; j<L; ++j)
                b |= ((a >> ((col+(col<L ? j : -j))%L))&1) << j;
            for (int f=0; f<2; ++f) {
                int v = row.image[col][f] = f ? R-1-b : b;
                if (v < row.best) { row.actions.clear(); row.best=v; }
                if (v == row.best) row.actions.push_back({col,f});
            }
        }
    }
}

// Compare rows from low to high, so the first row can prune entire actions.
static Word representative(Word x, int &stabilizer) {
    int rows[2][L];
    Word t=0;
    int first=R;
    for (int i=0; i<L; ++i) {
        int a=rows[0][i]=(x >> (i*L)) & (R-1);
        t |= trans[i][a];
        first=std::min(first, table[a].best);
    }
    for (int i=0; i<L; ++i) {
        int a=rows[1][i]=(t >> (i*L)) & (R-1);
        first=std::min(first, table[a].best);
    }
    Word best=mask;
    stabilizer=0;
    for (auto &line : rows) for (int i=0; i<L; ++i) {
        const Row &r=table[line[i]];
        if (r.best != first) continue;
        for (Action a : r.actions) for (int step : {1,-1}) {
            Word v=first;
            for (int j=1; j<L; ++j)
                v |= Word(table[line[(i+L+step*j)%L]].image[a.col][a.flip]) << (j*L);
            if (v < best) { best=v; stabilizer=0; }
            if (v == best) ++stabilizer;
        }
    }
    return best;
}

extern "C" int enumerate_basis(Word *basis, int *sizes, int capacity) {
    init();
    // Fix two rows, then enumerate only half-filled completions (Gosper).
    int count=0;
    #pragma omp parallel for schedule(dynamic)
    for (int prefix=0; prefix<R*R; ++prefix) {
        int a=prefix&(R-1);
        if (table[a].best != a || table[prefix>>L].best < a) continue;
        int bits=N/2-__builtin_popcount(prefix);
        Word tail=(Word(1)<<bits)-1;
        std::vector<Word> local;
        std::vector<int> mult;
        while (tail <= (mask >> (2*L))) {
            Word x=prefix | (tail << (2*L));
            bool possible=true;
            for (int j=2; j<L; ++j)
                if (table[(x>>(L*j))&(R-1)].best < a) { possible=false; break; }
            int stabilizer;
            if (possible && representative(x, stabilizer)==x) {
                local.push_back(x);
                mult.push_back(16*N/stabilizer);
            }
            if (!tail) break;
            Word low=tail & -tail, next=tail+low;
            tail=next | (((next^tail)>>2)/low);
        }
        #pragma omp critical
        {
            if (count+int(local.size())<=capacity) {
                std::copy(local.begin(), local.end(), basis+count);
                std::copy(mult.begin(), mult.end(), sizes+count);
            }
            count+=local.size();
        }
    }
    return count;
}

extern "C" int assemble(int n, const Word *basis, const int *sizes, const int *bonds,
                        int *indices, double *values, int *lengths) {
    const int slots=(1 << (L==6 ? 25 : 9));
    std::vector<int> map(slots,-1);
    auto locate=[&](Word x) {
        int h=(x*11400714819323198485ULL) >> (64-__builtin_ctz(slots));
        while (map[h]>=0 && basis[map[h]]!=x) h=(h+1)&(slots-1);
        return h;
    };
    for (int i=0;i<n;++i) map[locate(basis[i])]=i;
    int missing=0;
    #pragma omp parallel for schedule(dynamic, 1024) reduction(+:missing)
    for (int i=0;i<n;++i) {
        Word x=basis[i];
        int used=1;
        size_t offset=size_t(i)*(4*N+1);
        double diagonal=0;
        for (int b=0;b<4*N;++b) {
            int p=bonds[3*b], q=bonds[3*b+1];
            double w=bonds[3*b+2] ? 0.5 : 1.;
            if (((x>>p)^(x>>q))&1) {
                diagonal-=w/4;
                int s;
                int j=map[locate(representative(x^(Word(1)<<p)^(Word(1)<<q),s))];
                if (j<0) { ++missing; continue; }
                indices[offset+used]=j;
                values[offset+used++]=w/2*std::sqrt(double(sizes[i])/sizes[j]);
            } else diagonal+=w/4;
        }
        lengths[i]=used;
        indices[offset]=i;
        values[offset]=diagonal;
        if (i%1000000==0) { std::printf("row %d/%d\n",i,n); std::fflush(stdout); }
    }
    return missing;
}

extern "C" void multiply(int n, const int *idx, const double *val, const int *len,
                         const double *x, double *y) {
    #pragma omp parallel for schedule(static)
    for (int i=0;i<n;++i) {
        size_t start=size_t(i)*(4*N+1);
        double total=0;
        for (int j=0;j<len[i];++j) total+=val[start+j]*x[idx[start+j]];
        y[i]=total;
    }
}
