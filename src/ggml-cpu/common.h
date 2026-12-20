#pragma once

#include "ggml.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "simd-mappings.h"

#define GGML_FA_TILE_Q  64
#define GGML_FA_TILE_KV 64

#ifdef __cplusplus

#include <algorithm>
#include <utility>

// convenience functions/macros for use in template calls
// note: these won't be required after the 'traits' lookup table is used.
static inline ggml_fp16_t f32_to_f16(float x) {
    return GGML_CPU_FP32_TO_FP16(x);
}

static inline float f16_to_f32(ggml_fp16_t x) {
    return GGML_CPU_FP16_TO_FP32(x);
}

static inline ggml_bf16_t f32_to_bf16(float x) {
    return GGML_FP32_TO_BF16(x);
}

static inline float bf16_to_f32(ggml_bf16_t x) {
    return GGML_BF16_TO_FP32(x);
}

static inline float i32_to_f32(int32_t x) {
    return x;
}

static inline int32_t f32_to_i32(float x) {
    return x;
}

static inline float f32_to_f32(float x) {
    return x;
}

// TODO - merge this into the traits table, after using row-based conversions
template <class T>
struct type_conversion_table;

template <>
struct type_conversion_table<ggml_fp16_t> {
    static constexpr float (*to_f32)(ggml_fp16_t) = f16_to_f32;
    static constexpr ggml_fp16_t (*from_f32)(float) = f32_to_f16;
};

template <>
struct type_conversion_table<float> {
    static constexpr float (*to_f32)(float) = f32_to_f32;
    static constexpr float (*from_f32)(float) = f32_to_f32;
};

template <>
struct type_conversion_table<ggml_bf16_t> {
    static constexpr float (*to_f32)(ggml_bf16_t) = bf16_to_f32;
    static constexpr ggml_bf16_t (*from_f32)(float) = f32_to_bf16;
};

template <>
struct type_conversion_table<int32_t> {
    static constexpr float (*to_f32)(int32_t) = i32_to_f32;
    static constexpr int32_t (*from_f32)(float) = f32_to_i32;
};

static std::pair<int64_t, int64_t> get_thread_range(const struct ggml_compute_params * params, const struct ggml_tensor * src0) {
    const int64_t ith = params->ith;
    const int64_t nth = params->nth;

    const int64_t nr  = ggml_nrows(src0);

    // rows per thread
    const int64_t dr = (nr + nth - 1)/nth;

    // row range for this thread
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    return {ir0, ir1};
}

// Chunk size that yields about `chunks_per_thread` work items per thread,
// clamped to at least one row.
static inline int64_t ggml_dynamic_chunk_size(int64_t nr, int nth, int64_t chunks_per_thread) {
    const int64_t target = (int64_t) nth * chunks_per_thread;
    if (target <= 0) {
        return 1;
    }
    const int64_t chunk = (nr + target - 1) / target;
    return chunk < 1 ? 1 : chunk;
}

// Distribute [0, nr) rows dynamically across the participating threads.
//
// Each row is processed by exactly one thread, so swapping which thread owns
// a row does not change any per-row arithmetic.  The row_chunk counter lives
// on the threadpool and is reset by the last thread to finish (see
// ggml_threadpool_row_done), avoiding an extra barrier at the start of each
// operation.  The node barrier already present between graph nodes orders the
// reset before the next operation.
//
// active_threads limits which thread indices may claim work; it is used by
// ops with per-thread scratch indexed by ith (softmax) when nr < nth.  All
// threads must still call this function so the completion count is exact.
template <typename Fn>
static inline void ggml_compute_rows_dynamic(
        const struct ggml_compute_params * params,
        int64_t nr,
        int64_t chunk_rows,
        Fn && fn,
        int64_t active_threads = -1) {
    const int ith = params->ith;
    const int nth = params->nth;

    if (nr <= 0) {
        return;
    }

    if (nth <= 1 || params->threadpool == nullptr) {
        const int64_t dr = (nr + nth - 1) / nth;
        const int64_t ir0 = dr * ith;
        const int64_t ir1 = MIN(ir0 + dr, nr);
        for (int64_t ir = ir0; ir < ir1; ++ir) {
            fn(ir);
        }
        return;
    }

    if (chunk_rows < 1) {
        chunk_rows = 1;
    }
    const int64_t allowed = active_threads < 0 ? nth : std::min<int64_t>(active_threads, nth);

    if (ith < allowed) {
        for (;;) {
            const int64_t chunk_index = ggml_threadpool_row_chunk_add(params->threadpool);
            const int64_t first = chunk_index * chunk_rows;
            if (first >= nr) {
                break;
            }
            const int64_t last = MIN(first + chunk_rows, nr);
            for (int64_t ir = first; ir < last; ++ir) {
                fn(ir);
            }
        }
    }

    ggml_threadpool_row_done(params->threadpool, nth);
}

struct ggml_fa_tile_config {
    static constexpr size_t Q  = GGML_FA_TILE_Q;
    static constexpr size_t KV = GGML_FA_TILE_KV;
};

#endif
