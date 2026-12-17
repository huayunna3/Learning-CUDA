#pragma once

#include <cfloat>
#include <cmath>

// Number of lanes in a warp.
// NVIDIA / MetaX without cuda-bridge: 32.
// MetaX C500 (MACA, warpSize = 64) CUDA bridge build: 64.
#ifndef FLASH_WARP_SIZE
#if defined(PLATFORM_METAX)
#define FLASH_WARP_SIZE 64
#else
#define FLASH_WARP_SIZE 32
#endif
#endif

// On the MetaX CUDA bridge (cu-bridge):
//   - hardware warpSize is 64;
//   - __shfl_*_sync defaults to width=32 and uses a 32-bit mask, so a 64-lane
//     shuffle requires a 64-bit mask plus explicit width = FLASH_WARP_SIZE.
#if FLASH_WARP_SIZE == 64
using flash_warp_mask_t = unsigned long long;
#define FLASH_FULL_MASK 0xffffffffffffffffULL
#else
using flash_warp_mask_t = unsigned int;
#define FLASH_FULL_MASK 0xffffffffu
#endif

template <typename T>
__device__ __forceinline__ T flash_shfl_down_sync(T var, unsigned int delta) {
  return __shfl_down_sync(FLASH_FULL_MASK, var, delta, FLASH_WARP_SIZE);
}

template <typename T>
__device__ __forceinline__ T flash_shfl_sync(T var, int src_lane) {
  return __shfl_sync(FLASH_FULL_MASK, var, src_lane, FLASH_WARP_SIZE);
}

// Reference-compatible exp decomposition used by all three versions.
__device__ __forceinline__ float ex2_approx_ftz(float x) {
#if defined(PLATFORM_METAX)
  // MACA has no PTX; use the device math library exp2f instead of PTX asm.
  return exp2f(x);
#else
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#endif
}

__device__ __forceinline__ float expf_parts(float x, float &scale) {
  const float range = __saturatef(
      fmaf(x, __int_as_float(0x3BBB989D), 0.5f));
  const float biased = __fmaf_rd(
      range, 252.0f, __int_as_float(0x4B400001));
  const float exponent = biased + __int_as_float(0xCB40007F);
  const float high = fmaf(x, __int_as_float(0x3FB8AA3B), -exponent);
  const float low = fmaf(x, __int_as_float(0x32A57060), high);
  scale = __int_as_float(__float_as_int(biased) << 23);
  return ex2_approx_ftz(low);
}

template <typename T>
struct FlashDeviceCache {
  T *q = nullptr;
  T *k = nullptr;
  T *v = nullptr;
  T *o = nullptr;
  size_t q_cap = 0;
  size_t k_cap = 0;
  size_t v_cap = 0;
  size_t o_cap = 0;
};
