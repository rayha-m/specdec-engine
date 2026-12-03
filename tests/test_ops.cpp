// test_ops.cpp — checks each building block on small hand-checkable inputs.
#include <random>
#include <vector>

#include "check.h"
#include "ops.h"

using namespace gpt;

static void test_softmax() {
    float x[3] = {1.0f, 2.0f, 3.0f};
    softmax_inplace(x, 3);
    CHECK_NEAR(x[0] + x[1] + x[2], 1.0, 1e-6);
    CHECK_NEAR(x[2], 0.66524096, 1e-6);  // e^3 / (e^1 + e^2 + e^3)
    float big[2] = {1000.0f, 1000.0f};   // would overflow without the max trick
    softmax_inplace(big, 2);
    CHECK_NEAR(big[0], 0.5, 1e-6);
}

static void test_gelu() {
    float x[3] = {0.0f, 1.0f, -1.0f};
    gelu(x, 3);
    CHECK_NEAR(x[0], 0.0, 1e-7);
    CHECK_NEAR(x[1], 0.8411920, 1e-6);
    CHECK_NEAR(x[2], -0.1588080, 1e-6);
}

static void test_layernorm() {
    std::vector<float> x = {1, 2, 3, 4}, w(4, 1.0f), b(4, 0.0f), out(4);
    layernorm(out.data(), x.data(), w.data(), b.data(), 1, 4);
    double mean = 0, var = 0;
    for (float v : out) mean += v;
    mean /= 4;
    for (float v : out) var += (v - mean) * (v - mean);
    var /= 4;
    CHECK_NEAR(mean, 0.0, 1e-6);
    CHECK_NEAR(var, 1.0, 1e-4);  // eps makes it a hair under 1
}

static void test_matmul() {
    // [2,3] @ [3,2] + bias, compared with a hand-computed answer
    float A[6] = {1, 2, 3, 4, 5, 6};
    float W[6] = {1, 0, 0, 1, 1, 1};  // rows: (1,0) (0,1) (1,1)
    float bias[2] = {10, 20};
    float out[4];
    matmul(out, A, W, bias, 2, 3, 2);
    CHECK_NEAR(out[0], 1 + 3 + 10, 1e-6);
    CHECK_NEAR(out[1], 2 + 3 + 20, 1e-6);
    CHECK_NEAR(out[2], 4 + 6 + 10, 1e-6);
    CHECK_NEAR(out[3], 5 + 6 + 20, 1e-6);

    // matmul_transposed(E) must equal matmul with E transposed
    std::mt19937 rng(1);
    std::normal_distribution<float> n;
    const int T = 3, C = 5, V = 7;
    std::vector<float> x(T * C), E(V * C), Et(C * V), o1(T * V), o2(T * V);
    for (float& v : x) v = n(rng);
    for (float& v : E) v = n(rng);
    for (int v = 0; v < V; v++)
        for (int c = 0; c < C; c++) Et[c * V + v] = E[v * C + c];
    matmul_transposed(o1.data(), x.data(), E.data(), T, C, V);
    matmul(o2.data(), x.data(), Et.data(), nullptr, T, C, V);
    for (int i = 0; i < T * V; i++) CHECK_NEAR(o1[i], o2[i], 1e-5);
}

static void test_attention_causal() {
    // With one token, attention must return exactly that token's value vector.
    const int C = 4, NH = 2;
    float qkv[3 * C] = {0.3f, -1, 2, 0.5f,   /* q */
                        1, 2, -0.7f, 4,      /* k */
                        5, 6, 7, 8};         /* v */
    float out[C];
    attention(out, qkv, 1, C, NH);
    for (int i = 0; i < C; i++) CHECK_NEAR(out[i], qkv[2 * C + i], 1e-6);

    // Causality: changing token 1 must not change token 0's output.
    std::vector<float> a(2 * 3 * C), b, oa(2 * C), ob(2 * C);
    for (int i = 0; i < (int)a.size(); i++) a[i] = 0.1f * i - 0.7f;
    b = a;
    for (int i = 3 * C; i < 6 * C; i++) b[i] += 3.0f;  // perturb token 1
    attention(oa.data(), a.data(), 2, C, NH);
    attention(ob.data(), b.data(), 2, C, NH);
    for (int i = 0; i < C; i++) CHECK_NEAR(oa[i], ob[i], 0.0);
}

int main() {
    test_softmax();
    test_gelu();
    test_layernorm();
    test_matmul();
    test_attention_causal();
    if (g_failures) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all op tests passed\n");
    return 0;
}
