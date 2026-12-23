#include "basalt/ggml/ggml.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

static int test_registry(void) {
    static const enum ggml_type valid[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1,
        GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q8_1,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K, GGML_TYPE_Q8_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ1_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_XS, GGML_TYPE_I8, GGML_TYPE_I16,
        GGML_TYPE_I32, GGML_TYPE_I64, GGML_TYPE_F64, GGML_TYPE_IQ1_M,
        GGML_TYPE_BF16, GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0, GGML_TYPE_MXFP4,
        GGML_TYPE_NVFP4, GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_F8_E4M3,
        GGML_TYPE_PTQ1_0, GGML_TYPE_MXFP8
    };
    for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); ++i) {
        const struct ggml_type_traits* t = ggml_get_type_traits(valid[i]);
        CHECK(t != NULL);
        CHECK(t->type_name != NULL);
        CHECK(t->blck_size > 0);
        CHECK(t->type_size > 0);
        CHECK(ggml_blck_size(valid[i]) == t->blck_size);
        CHECK(ggml_type_size(valid[i]) == t->type_size);
    }
    static const int removed[] = {4, 5, 31, 32, 33, 36, 37, 38};
    for (size_t i = 0; i < sizeof(removed) / sizeof(removed[0]); ++i) {
        CHECK(ggml_get_type_traits((enum ggml_type) removed[i]) == NULL);
    }
    CHECK(ggml_get_type_traits((enum ggml_type) GGML_TYPE_COUNT) == NULL);
    CHECK(ggml_type_name(GGML_TYPE_PTQ1_0) != NULL);
    CHECK(ggml_row_size(GGML_TYPE_Q1_0, 128) == 18);
    CHECK(ggml_row_size(GGML_TYPE_Q4_0, 32) == 18);
    CHECK(ggml_row_size(GGML_TYPE_Q4_1, 32) == 20);
    CHECK(ggml_row_size(GGML_TYPE_TQ1_0, 256) == 54);
    CHECK(ggml_row_size(GGML_TYPE_TQ2_0, 256) == 66);
    CHECK(ggml_row_size(GGML_TYPE_PTQ1_0, 128) == 28);
    return 0;
}

static int test_quant_roundtrip(enum ggml_type type, int n) {
    float* src = (float*) malloc((size_t) n * sizeof(float));
    float* dst = (float*) malloc((size_t) n * sizeof(float));
    const size_t bytes = ggml_row_size(type, n);
    void* packed = malloc(bytes);
    CHECK(src != NULL && dst != NULL && packed != NULL);
    for (int i = 0; i < n; ++i) {
        src[i] = sinf((float) i * 0.173f) * 1.7f + cosf((float) i * 0.071f) * 0.3f;
    }
    CHECK(ggml_quantize_chunk(type, src, packed, 0, 1, n) == bytes);
    const struct ggml_type_traits* t = ggml_get_type_traits(type);
    CHECK(t != NULL && t->to_float != NULL);
    t->to_float(packed, dst, n);
    for (int i = 0; i < n; ++i) CHECK(isfinite(dst[i]));
    free(packed);
    free(dst);
    free(src);
    return 0;
}

static int test_float_formats(void) {
    const float values[] = {-3.25f, -1.0f, -0.0f, 0.0f, 0.5f, 1.0f, 3.25f, 7.0f};
    ggml_fp16_t fp16[8];
    float fp16_out[8];
    ggml_bf16_t bf16[8];
    float bf16_out[8];
    ggml_fp8_e4m3_t fp8[8];
    float fp8_out[8];
    ggml_fp32_to_fp16_row(values, fp16, 8);
    ggml_fp16_to_fp32_row(fp16, fp16_out, 8);
    ggml_fp32_to_bf16_row_ref(values, bf16, 8);
    ggml_bf16_to_fp32_row(bf16, bf16_out, 8);
    ggml_fp32_to_f8_e4m3_row_ref(values, fp8, 8);
    ggml_f8_e4m3_to_fp32_row(fp8, fp8_out, 8);
    for (int i = 0; i < 8; ++i) {
        CHECK(fabsf(fp16_out[i] - values[i]) < 0.01f);
        CHECK(fabsf(bf16_out[i] - values[i]) < 0.04f);
        CHECK(fabsf(fp8_out[i] - values[i]) < 0.3f);
    }
    return 0;
}

int main(void) {
    CHECK(test_registry() == 0);
    CHECK(test_quant_roundtrip(GGML_TYPE_Q1_0, 128) == 0);
    CHECK(test_quant_roundtrip(GGML_TYPE_Q4_0, 32) == 0);
    CHECK(test_quant_roundtrip(GGML_TYPE_Q4_1, 32) == 0);
    CHECK(test_quant_roundtrip(GGML_TYPE_TQ1_0, 256) == 0);
    CHECK(test_quant_roundtrip(GGML_TYPE_TQ2_0, 256) == 0);
    CHECK(test_quant_roundtrip(GGML_TYPE_PTQ1_0, 128) == 0);
    CHECK(test_float_formats() == 0);
    puts("ggml type registry: PASS");
    return 0;
}
