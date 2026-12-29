/*
 * Hardware-accelerated streaming fast path for sha1dc on aarch64 (used by sha1.c).
 *
 * Uses ARMv8 SHA-1 crypto extensions (FEAT_SHA1) for single-block streaming
 * compression while checking unavoidable bitconditions (UBC) on the previous
 * block's message schedule in the idle integer-pipe shadow of the sha1c/p/m
 * latency chain:
 *
 *   1. Extract low/high bytes of W[32..63] directly from the hardware
 *      sha1su0/sha1su1 registers via 12 vuzp instructions, and pack 4
 *      bit-planes (b29, b4, b6, b1 across W[33..64]) via cmtst + vpaddq.
 *   2. Run the shift-invariant 4-bit-plane scalar filter plus 3 inline SWAR
 *      checks (~95% PPV: 4.94% trigger rate vs 4.69% exact floor, 0% on zeros)
 *      in the integer-pipe shadow of the next block's sha1c/p/m rounds.
 *   3. Exact-pack 87% of surviving candidates inline; only ~0.67% of blocks
 *      re-expand W[32..64] in finish_from_block_cold().
 *   4. Batch single-DV flagged blocks into separate testt=58 and testt=65
 *      queues of 8 and verify 8 blocks at once using 4-way hardware SHA-1
 *      prep + 2-chain interleaved NEON backwards recompression with early exit
 *      at t=4, falling back to exact sha1_verify_flagged() on any match.
 *
 * The ARMv8 SHA-1 block schedule is based on code placed in the public domain
 * by Jeffrey Walton (sha1-arm.c, github.com/noloader/SHA-Intrinsics).
 */
#ifndef SHA1DC_NO_STANDARD_INCLUDES
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#endif

#ifdef SHA1DC_CUSTOM_INCLUDE_SHA1DC_FAST_ARM64_C
#include SHA1DC_CUSTOM_INCLUDE_SHA1DC_FAST_ARM64_C
#endif

#if defined(__aarch64__) && defined(__GNUC__) && !defined(SHA1DC_NO_FAST_SHANI) && \
    (!defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)

/*
 * The vsha1* intrinsics require the sha2 target feature. Apple compilers
 * predefine __ARM_FEATURE_SHA2; other compilers get a per-function target
 * attribute. The guard mirrors sha1.c's SHA1DC_FAST_STREAMING condition.
 */
#if defined(__ARM_FEATURE_SHA2)
#define SHA1DC_TGT_SHA1
#define SHA1DC_FAST_ARM64 1
#elif defined(__clang__)
#define SHA1DC_TGT_SHA1 __attribute__((target("sha2")))
#define SHA1DC_FAST_ARM64 1
#elif __GNUC__ >= 8
#define SHA1DC_TGT_SHA1 __attribute__((target("+sha2")))
#define SHA1DC_FAST_ARM64 1
#endif

#ifdef SHA1DC_FAST_ARM64

#include <arm_neon.h>

#include "sha1.h"
#include "ubc_check.h"
#include "ubc_check_bitplane.h"

/* Callback type for exact collision verification in sha1.c. */
typedef void (*sha1dc_verify_fn)(SHA1_CTX *ctx, const uint32_t ihvin[5],
				 const uint32_t ihvout[5],
				 const unsigned char *blockp, uint32_t dvmask);

/* Public entry points called by sha1.c. */
extern int sha1dc_fast_level;
void sha1dc_fast_compress(uint32_t ihv[5], const unsigned char *data, size_t len);
void sha1dc_fast_states(const unsigned char *block, uint32_t W[80],
			const uint32_t ihvin[5],
			uint32_t state58[5], uint32_t state65[5]);
void sha1dc_fast_stream(SHA1_CTX *ctx, const unsigned char *first_block,
			const unsigned char *data, size_t len,
			sha1dc_verify_fn fallback_verify);

/* Runtime fast-path level: 0 = disabled, 2 = ARMv8 FEAT_SHA1 streaming. */
int sha1dc_fast_level;

#define SHA1DC_INLINE static inline __attribute__((always_inline))

/*
 * ARM64 Vector PCS preserves full 128-bit v8..v23 across cold calls so the
 * hot streaming loop avoids vector spills and enqueue-only calls save zero
 * vector registers.
 */
#if defined(__has_attribute)
#if __has_attribute(aarch64_vector_pcs)
#define SHA1DC_VPCS_NOINLINE __attribute__((noinline, aarch64_vector_pcs))
#else
#define SHA1DC_VPCS_NOINLINE __attribute__((noinline))
#endif
#elif defined(__GNUC__) && __GNUC__ >= 9
#define SHA1DC_VPCS_NOINLINE __attribute__((noinline, aarch64_vector_pcs))
#else
#define SHA1DC_VPCS_NOINLINE __attribute__((noinline))
#endif

#define SHA1DC_ROL32(x, n) (((x) << (n)) | ((x) >> (32 - (n))))
#define SHA1DC_F3(b, c, d) (((b) & (c)) + ((d) & ((b) ^ (c))))
#define SHA1DC_F4(b, c, d) ((b) ^ (c) ^ (d))

#define SHA1DC_FW_STEP(f, k, a, b, c, d, e, w) do { \
	uint32_t _tmp = SHA1DC_ROL32((a), 5) + f((b), (c), (d)) + (e) + (k) + (w); \
	(e) = (d); (d) = (c); (c) = SHA1DC_ROL32((b), 30); (b) = (a); (a) = _tmp; \
} while (0)

#define SHA1DC_PIN_W(x) __asm__("" : "+w"(x))
#define SHA1DC_PIN_R(x) __asm__("" : "+r"(x))

/*
 * Scalar backwards SHA-1 steps with algebraic splitting and register pins.
 * Keeping _pre and _bc independent of d cuts the serial recurrence on e to
 * 2 cycles per step (1 logic op + 1 sub).
 */
#define SHA1DC_BW_R1(a, b, c, d, e, w) do { \
	uint32_t _tmp = (a); \
	uint32_t _pre; \
	(a) = (b); (b) = SHA1DC_ROL32((c), 2); (c) = (d); (d) = (e); \
	_pre = ((_tmp - SHA1DC_ROL32((a), 5)) - (0x5A827999u + (w))) - ((b) & (c)); \
	SHA1DC_PIN_R(_pre); \
	(e) = _pre - ((d) & ~(b)); \
} while (0)

#define SHA1DC_BW_R2(a, b, c, d, e, w) do { \
	uint32_t _tmp = (a); \
	uint32_t _pre, _bc; \
	(a) = (b); (b) = SHA1DC_ROL32((c), 2); (c) = (d); (d) = (e); \
	_pre = (_tmp - SHA1DC_ROL32((a), 5)) - (0x6ED9EBA1u + (w)); \
	_bc = (b) ^ (c); \
	SHA1DC_PIN_R(_pre); \
	SHA1DC_PIN_R(_bc); \
	(e) = _pre - (_bc ^ (d)); \
} while (0)

#define SHA1DC_BW_R3(a, b, c, d, e, w) do { \
	uint32_t _tmp = (a); \
	uint32_t _pre, _bc; \
	(a) = (b); (b) = SHA1DC_ROL32((c), 2); (c) = (d); (d) = (e); \
	_pre = ((_tmp - SHA1DC_ROL32((a), 5)) - (0x8F1BBCDCu + (w))) - ((b) & (c)); \
	_bc = (b) ^ (c); \
	SHA1DC_PIN_R(_pre); \
	SHA1DC_PIN_R(_bc); \
	(e) = _pre - ((d) & _bc); \
} while (0)

#define SHA1DC_BW_R4(a, b, c, d, e, w) do { \
	uint32_t _tmp = (a); \
	uint32_t _pre, _bc; \
	(a) = (b); (b) = SHA1DC_ROL32((c), 2); (c) = (d); (d) = (e); \
	_pre = (_tmp - SHA1DC_ROL32((a), 5)) - (0xCA62C1D6u + (w)); \
	_bc = (b) ^ (c); \
	SHA1DC_PIN_R(_pre); \
	SHA1DC_PIN_R(_bc); \
	(e) = _pre - (_bc ^ (d)); \
} while (0)

#define SHA1DC_BW_5(M, a, b, c, d, e, W, t0) do { \
	M(a, b, c, d, e, (W)[(t0) - 0]); \
	M(a, b, c, d, e, (W)[(t0) - 1]); \
	M(a, b, c, d, e, (W)[(t0) - 2]); \
	M(a, b, c, d, e, (W)[(t0) - 3]); \
	M(a, b, c, d, e, (W)[(t0) - 4]); \
} while (0)

/* Build a uint32x4_t from four scalar lanes without GNU vector literals. */
SHA1DC_INLINE uint32x4_t sha1dc_v4_u32(uint32_t a, uint32_t b,
				       uint32_t c, uint32_t d)
{
	uint32x4_t v = vdupq_n_u32(a);

	v = vsetq_lane_u32(b, v, 1);
	v = vsetq_lane_u32(c, v, 2);
	v = vsetq_lane_u32(d, v, 3);
	return v;
}

/* Single-instruction NEON byte-wise test-nonzero (cmtst). */
SHA1DC_INLINE uint8x16_t sha1dc_cmtst_u8(uint8x16_t a, uint8x16_t b)
{
	uint8x16_t r;

	__asm__("cmtst %0.16b, %1.16b, %2.16b" : "=w"(r) : "w"(a), "w"(b));
	return r;
}

/*
 * Zero-fmov ARMv8 SHA-1 round helpers keeping E in a SIMD s-register
 * (uint32x2_t) so block-boundary accumulation uses vector add instead of
 * round-tripping through GPRs.
 */
SHA1DC_TGT_SHA1 SHA1DC_INLINE uint32x2_t sha1dc_sha1h_v(uint32x4_t abcd)
{
	uint32x2_t r;

	__asm__("sha1h %s0, %s1" : "=w"(r) : "w"(abcd));
	return r;
}

SHA1DC_TGT_SHA1 SHA1DC_INLINE uint32x4_t sha1dc_sha1c_v(uint32x4_t abcd,
							uint32x2_t e,
							uint32x4_t wk)
{
	__asm__("sha1c %q0, %s1, %2.4s" : "+w"(abcd) : "w"(e), "w"(wk));
	return abcd;
}

SHA1DC_TGT_SHA1 SHA1DC_INLINE uint32x4_t sha1dc_sha1p_v(uint32x4_t abcd,
							uint32x2_t e,
							uint32x4_t wk)
{
	__asm__("sha1p %q0, %s1, %2.4s" : "+w"(abcd) : "w"(e), "w"(wk));
	return abcd;
}

SHA1DC_TGT_SHA1 SHA1DC_INLINE uint32x4_t sha1dc_sha1m_v(uint32x4_t abcd,
							uint32x2_t e,
							uint32x4_t wk)
{
	__asm__("sha1m %q0, %s1, %2.4s" : "+w"(abcd) : "w"(e), "w"(wk));
	return abcd;
}

/* 32-bit lane rotates: fused movprfx+xar under SVE2, shl+sri on baseline NEON. */
#ifdef __ARM_FEATURE_SVE2
SHA1DC_INLINE uint32x4_t sha1dc_vrol2(uint32x4_t x, uint32x4_t zero)
{
	uint32x4_t r;

	__asm__("movprfx %Z0, %Z1\n\txar %Z0.s, %Z0.s, %Z2.s, #30"
		: "=&w"(r) : "w"(x), "w"(zero));
	return r;
}

SHA1DC_INLINE uint32x4_t sha1dc_vrol5(uint32x4_t x, uint32x4_t zero)
{
	uint32x4_t r;

	__asm__("movprfx %Z0, %Z1\n\txar %Z0.s, %Z0.s, %Z2.s, #27"
		: "=&w"(r) : "w"(x), "w"(zero));
	return r;
}

SHA1DC_INLINE uint32x4_t sha1dc_vrol30(uint32x4_t x, uint32x4_t zero)
{
	uint32x4_t r;

	__asm__("movprfx %Z0, %Z1\n\txar %Z0.s, %Z0.s, %Z2.s, #2"
		: "=&w"(r) : "w"(x), "w"(zero));
	return r;
}
#else
SHA1DC_INLINE uint32x4_t sha1dc_vrol2(uint32x4_t x, uint32x4_t zero)
{
	(void)zero;
	return vsriq_n_u32(vshlq_n_u32(x, 2), x, 30);
}

SHA1DC_INLINE uint32x4_t sha1dc_vrol5(uint32x4_t x, uint32x4_t zero)
{
	(void)zero;
	return vsriq_n_u32(vshlq_n_u32(x, 5), x, 27);
}

SHA1DC_INLINE uint32x4_t sha1dc_vrol30(uint32x4_t x, uint32x4_t zero)
{
	(void)zero;
	return vsriq_n_u32(vshlq_n_u32(x, 30), x, 2);
}
#endif

/* 4-lane NEON forward steps for rounds 56..59 (R3) and 64..67 (R4). */
#define SHA1DC_NEON_FW_R3(a, b, c, d, e, wk, z) do { \
	uint32x4_t _f = vbslq_u32(veorq_u32((b), (c)), (d), (b)); \
	uint32x4_t _tmp = vaddq_u32(vaddq_u32(sha1dc_vrol5((a), (z)), _f), \
				    vaddq_u32((e), (wk))); \
	(e) = (d); (d) = (c); (c) = sha1dc_vrol30((b), (z)); (b) = (a); (a) = _tmp; \
} while (0)

#if defined(__ARM_FEATURE_SHA3)
#define SHA1DC_NEON_FW_R4(a, b, c, d, e, wk, z) do { \
	uint32x4_t _f = veor3q_u32((b), (c), (d)); \
	uint32x4_t _tmp = vaddq_u32(vaddq_u32(sha1dc_vrol5((a), (z)), _f), \
				    vaddq_u32((e), (wk))); \
	(e) = (d); (d) = (c); (c) = sha1dc_vrol30((b), (z)); (b) = (a); (a) = _tmp; \
} while (0)
#else
#define SHA1DC_NEON_FW_R4(a, b, c, d, e, wk, z) do { \
	uint32x4_t _f = veorq_u32(veorq_u32((b), (c)), (d)); \
	uint32x4_t _tmp = vaddq_u32(vaddq_u32(sha1dc_vrol5((a), (z)), _f), \
				    vaddq_u32((e), (wk))); \
	(e) = (d); (d) = (c); (c) = sha1dc_vrol30((b), (z)); (b) = (a); (a) = _tmp; \
} while (0)
#endif

/*
 * Zero-rotation 4-lane NEON backwards steps. Each step updates C in-place to
 * rol2(C) (new b) and overwrites A with new e, so after 5 steps the logical
 * state returns to the original variable order with zero register moves.
 */
#define SHA1DC_NSTEP_R1(A, B, C, D, E, wk, z) do { \
	uint32x4_t _pre; \
	(C) = sha1dc_vrol2((C), (z)); \
	_pre = vsubq_u32((A), vaddq_u32(sha1dc_vrol5((B), (z)), (wk))); \
	SHA1DC_PIN_W(_pre); \
	(A) = vsubq_u32(_pre, vbslq_u32((C), (D), (E))); \
} while (0)

#if defined(__ARM_FEATURE_SHA3)
#define SHA1DC_NSTEP_R24(A, B, C, D, E, wk, z) do { \
	uint32x4_t _pre; \
	(C) = sha1dc_vrol2((C), (z)); \
	_pre = vsubq_u32((A), vaddq_u32(sha1dc_vrol5((B), (z)), (wk))); \
	SHA1DC_PIN_W(_pre); \
	(A) = vsubq_u32(_pre, veor3q_u32((C), (D), (E))); \
} while (0)
#else
#define SHA1DC_NSTEP_R24(A, B, C, D, E, wk, z) do { \
	uint32x4_t _pre, _bc; \
	(C) = sha1dc_vrol2((C), (z)); \
	_pre = vsubq_u32((A), vaddq_u32(sha1dc_vrol5((B), (z)), (wk))); \
	_bc = veorq_u32((C), (D)); \
	SHA1DC_PIN_W(_pre); \
	SHA1DC_PIN_W(_bc); \
	(A) = vsubq_u32(_pre, veorq_u32(_bc, (E))); \
} while (0)
#endif

#define SHA1DC_NSTEP_R3(A, B, C, D, E, wk, z) do { \
	uint32x4_t _pre, _bc; \
	(C) = sha1dc_vrol2((C), (z)); \
	_pre = vsubq_u32((A), vaddq_u32(sha1dc_vrol5((B), (z)), (wk))); \
	_bc = veorq_u32((C), (D)); \
	SHA1DC_PIN_W(_pre); \
	SHA1DC_PIN_W(_bc); \
	(A) = vsubq_u32(_pre, vbslq_u32(_bc, (E), (C))); \
} while (0)

#define SHA1DC_NSTEP5_1X(M, a, b, c, d, e, WT, t0, z) do { \
	M(a, b, c, d, e, (WT)[(t0) - 0], z); \
	M(b, c, d, e, a, (WT)[(t0) - 1], z); \
	M(c, d, e, a, b, (WT)[(t0) - 2], z); \
	M(d, e, a, b, c, (WT)[(t0) - 3], z); \
	M(e, a, b, c, d, (WT)[(t0) - 4], z); \
} while (0)

#define SHA1DC_NSTEP5_2X(M, a0, b0, c0, d0, e0, WT0, a1, b1, c1, d1, e1, WT1, t0, z) do { \
	M(a0, b0, c0, d0, e0, (WT0)[(t0) - 0], z); M(a1, b1, c1, d1, e1, (WT1)[(t0) - 0], z); \
	M(b0, c0, d0, e0, a0, (WT0)[(t0) - 1], z); M(b1, c1, d1, e1, a1, (WT1)[(t0) - 1], z); \
	M(c0, d0, e0, a0, b0, (WT0)[(t0) - 2], z); M(c1, d1, e1, a1, b1, (WT1)[(t0) - 2], z); \
	M(d0, e0, a0, b0, c0, (WT0)[(t0) - 3], z); M(d1, e1, a1, b1, c1, (WT1)[(t0) - 3], z); \
	M(e0, a0, b0, c0, d0, (WT0)[(t0) - 4], z); M(e1, a1, b1, c1, d1, (WT1)[(t0) - 4], z); \
} while (0)

#define SHA1DC_TRANSPOSE_4X4(r0, r1, r2, r3, dst) do { \
	uint32x4_t _t0 = vtrn1q_u32((r0), (r1)); \
	uint32x4_t _t1 = vtrn2q_u32((r0), (r1)); \
	uint32x4_t _t2 = vtrn1q_u32((r2), (r3)); \
	uint32x4_t _t3 = vtrn2q_u32((r2), (r3)); \
	(dst)[0] = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(_t0), vreinterpretq_u64_u32(_t2))); \
	(dst)[1] = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(_t1), vreinterpretq_u64_u32(_t3))); \
	(dst)[2] = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(_t0), vreinterpretq_u64_u32(_t2))); \
	(dst)[3] = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(_t1), vreinterpretq_u64_u32(_t3))); \
} while (0)

/* Queued single-DV flagged block waiting for 8-way batched verification. */
typedef struct {
	uint32_t ihvin[5];
	uint32_t ihvout[5];
	const unsigned char *blk;
	const uint32_t *dm;
	uint32_t dvmask;
} sha1dc_flagged_item_t;

/* Per-stream queues separating testt=58 and testt=65 DVs for branchless batching. */
typedef struct {
	SHA1_CTX *ctx;
	sha1dc_verify_fn fallback;
	sha1dc_flagged_item_t q58[8];
	sha1dc_flagged_item_t q65[8];
	int n58;
	int n65;
} sha1dc_verify_queue_t;

/*
 * Single SHA-1 block compression using zero-fmov vector E (uint32x2_t).
 * With collect == 0, updates *pABCD and *pEv in place.
 * With collect == 1, expands W[0..79] and returns the round-56 working state
 * in *pABCD and *pE56 without modifying *pEv.
 */
SHA1DC_TGT_SHA1 SHA1DC_INLINE
void sha1neon_block1_impl(uint32x4_t *pABCD, uint32x2_t *pEv,
			  const unsigned char *data, const int collect,
			  uint32_t *W, uint32_t *pE56)
{
	uint32x4_t ABCD = *pABCD, ABCD_SAVE = *pABCD;
	uint32x2_t Ev_SAVE = *pEv;
	uint32_t E0 = 0, E1;
	uint32x4_t MSG0, MSG1, MSG2, MSG3, TMP0, TMP1;
	const uint32x4_t K0 = vdupq_n_u32(0x5A827999u);
	const uint32x4_t K1 = vdupq_n_u32(0x6ED9EBA1u);
	const uint32x4_t K2 = vdupq_n_u32(0x8F1BBCDCu);
	const uint32x4_t K3 = vdupq_n_u32(0xCA62C1D6u);

#define STORE_W(k, MSG) do { \
	if (collect) \
		vst1q_u32(W + (k), MSG); \
} while (0)

	/* Load and byteswap the 64-byte message block. */
	MSG0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0)));
	MSG1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
	MSG2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
	MSG3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
	STORE_W(0, MSG0);
	STORE_W(4, MSG1);
	STORE_W(8, MSG2);
	STORE_W(12, MSG3);

	/* Rounds 0-19 (choose). */
	TMP0 = vaddq_u32(MSG0, K0);
	TMP1 = vaddq_u32(MSG1, K0);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = sha1dc_sha1c_v(ABCD, Ev_SAVE, TMP0);
	TMP0 = vaddq_u32(MSG2, K0);
	MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);

	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1cq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG3, K0);
	MSG0 = vsha1su1q_u32(MSG0, MSG3);
	STORE_W(16, MSG0);
	MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1cq_u32(ABCD, E0, TMP0);
	TMP0 = vaddq_u32(MSG0, K0);
	MSG1 = vsha1su1q_u32(MSG1, MSG0);
	STORE_W(20, MSG1);
	MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);

	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1cq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG1, K1);
	MSG2 = vsha1su1q_u32(MSG2, MSG1);
	STORE_W(24, MSG2);
	MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1cq_u32(ABCD, E0, TMP0);
	TMP0 = vaddq_u32(MSG2, K1);
	MSG3 = vsha1su1q_u32(MSG3, MSG2);
	STORE_W(28, MSG3);
	MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);

	/* Rounds 20-39 (parity). */
	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG3, K1);
	MSG0 = vsha1su1q_u32(MSG0, MSG3);
	STORE_W(32, MSG0);
	MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E0, TMP0);
	TMP0 = vaddq_u32(MSG0, K1);
	MSG1 = vsha1su1q_u32(MSG1, MSG0);
	STORE_W(36, MSG1);
	MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);

	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG1, K1);
	MSG2 = vsha1su1q_u32(MSG2, MSG1);
	STORE_W(40, MSG2);
	MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E0, TMP0);
	TMP0 = vaddq_u32(MSG2, K2);
	MSG3 = vsha1su1q_u32(MSG3, MSG2);
	STORE_W(44, MSG3);
	MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);

	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG3, K2);
	MSG0 = vsha1su1q_u32(MSG0, MSG3);
	STORE_W(48, MSG0);
	MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);

	/* Rounds 40-55 (majority). */
	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1mq_u32(ABCD, E0, TMP0);
	TMP0 = vaddq_u32(MSG0, K2);
	MSG1 = vsha1su1q_u32(MSG1, MSG0);
	STORE_W(52, MSG1);
	MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);

	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1mq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG1, K2);
	MSG2 = vsha1su1q_u32(MSG2, MSG1);
	STORE_W(56, MSG2);
	MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1mq_u32(ABCD, E0, TMP0);
	TMP0 = vaddq_u32(MSG2, K2);
	MSG3 = vsha1su1q_u32(MSG3, MSG2);
	STORE_W(60, MSG3);
	MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);

	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	if (collect)
		*pE56 = E0;
	ABCD = vsha1mq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG3, K3);
	MSG0 = vsha1su1q_u32(MSG0, MSG3);
	STORE_W(64, MSG0);
	MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);

	/* Rounds 56-67 (collect mode finishes only the message schedule). */
	if (!collect) {
		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
		ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG0, K3);
	}
	MSG1 = vsha1su1q_u32(MSG1, MSG0);
	STORE_W(68, MSG1);
	MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);

	if (!collect) {
		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
		ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG1, K3);
	}
	MSG2 = vsha1su1q_u32(MSG2, MSG1);
	STORE_W(72, MSG2);
	MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);

	if (!collect) {
		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
		ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG2, K3);
	}
	MSG3 = vsha1su1q_u32(MSG3, MSG2);
	STORE_W(76, MSG3);

	if (collect) {
		*pABCD = ABCD;
		return;
	}

	/* Rounds 68-79 and vector feed-forward (zero fmov across block boundaries). */
	E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E1, TMP1);
	TMP1 = vaddq_u32(MSG3, K3);

	E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
	ABCD = vsha1pq_u32(ABCD, E0, TMP0);

	*pEv = vadd_u32(sha1dc_sha1h_v(ABCD), Ev_SAVE);
	ABCD = vsha1pq_u32(ABCD, E1, TMP1);
	*pABCD = vaddq_u32(ABCD, ABCD_SAVE);

#undef STORE_W
}

/* Compress a whole number of 64-byte blocks with plain hardware SHA-1. */
SHA1DC_TGT_SHA1
void sha1dc_fast_compress(uint32_t ihv[5], const unsigned char *data, size_t len)
{
	uint32x4_t ABCD = vld1q_u32(ihv);
	uint32x2_t Ev = vld1_dup_u32(ihv + 4);

	while (len >= 64) {
		sha1neon_block1_impl(&ABCD, &Ev, data, 0, NULL, NULL);
		data += 64;
		len -= 64;
	}
	vst1q_u32(ihv, ABCD);
	ihv[4] = vget_lane_u32(Ev, 0);
}

/*
 * Expand W[0..79] and compute the step-58 and step-65 state snapshots for
 * exact collision verification in sha1_verify_flagged(). Snapshots match
 * SHA1_STORE_STATE in sha1.c: step 58 is {D,E,A,B,C}, step 65 is {A,B,C,D,E}.
 */
SHA1DC_TGT_SHA1
void sha1dc_fast_states(const unsigned char *block, uint32_t W[80],
			const uint32_t ihvin[5],
			uint32_t state58[5], uint32_t state65[5])
{
	uint32x4_t ABCD = vld1q_u32(ihvin);
	uint32x2_t Ev = vld1_dup_u32(ihvin + 4);
	uint32_t a, b, c, d, e;

	/* Run rounds 0-55 and full message expansion W[0..79] in hardware. */
	sha1neon_block1_impl(&ABCD, &Ev, block, 1, W, &e);
	a = vgetq_lane_u32(ABCD, 0);
	b = vgetq_lane_u32(ABCD, 1);
	c = vgetq_lane_u32(ABCD, 2);
	d = vgetq_lane_u32(ABCD, 3);

	/* Advance scalar rounds 56-64 to record step-58 and step-65 snapshots. */
	SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, a, b, c, d, e, W[56]);
	SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, a, b, c, d, e, W[57]);
	state58[0] = d; state58[1] = e; state58[2] = a;
	state58[3] = b; state58[4] = c;

	SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, a, b, c, d, e, W[58]);
	SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, a, b, c, d, e, W[59]);
	SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, a, b, c, d, e, W[60]);
	SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, a, b, c, d, e, W[61]);
	SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, a, b, c, d, e, W[62]);
	SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, a, b, c, d, e, W[63]);
	SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, a, b, c, d, e, W[64]);
	state65[0] = a; state65[1] = b; state65[2] = c;
	state65[3] = d; state65[4] = e;
}

/*
 * Cold exact UBC finisher (~0.67% of random blocks). Re-expands W[32..64]
 * from the raw 64-byte block and checks the residual bit conditions not
 * already proven by the inline 4-plane + SWAR filter.
 */
SHA1DC_TGT_SHA1 static SHA1DC_VPCS_NOINLINE
uint32_t finish_from_block_cold(const unsigned char *data,
				uint32_t s_I0, uint32_t s_I2,
				uint32_t s_II0, uint32_t s_II2)
{
	uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0)));
	uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
	uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
	uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
	uint32_t W[68];
	uint8_t lo[32], hi[32];
	int i;

	/* Expand message schedule to W[64], storing W[32..63] and W[64]. */
	for (i = 16; i <= 64; i += 16) {
		m0 = vsha1su1q_u32(vsha1su0q_u32(m0, m1, m2), m3);
		if (i == 64) {
			W[64] = vgetq_lane_u32(m0, 0);
			break;
		}
		if (i >= 32)
			vst1q_u32(W + i, m0);
		m1 = vsha1su1q_u32(vsha1su0q_u32(m1, m2, m3), m0);
		if (i >= 32)
			vst1q_u32(W + i + 4, m1);
		m2 = vsha1su1q_u32(vsha1su0q_u32(m2, m3, m0), m1);
		if (i >= 32)
			vst1q_u32(W + i + 8, m2);
		m3 = vsha1su1q_u32(vsha1su0q_u32(m3, m0, m1), m2);
		if (i >= 32)
			vst1q_u32(W + i + 12, m3);
	}

	/* Extract low and high bytes and run generated exact residual checks. */
	for (i = 0; i < 32; i++) {
		lo[i] = (uint8_t)W[32 + i];
		hi[i] = (uint8_t)(W[32 + i] >> 24);
	}
	return ubc_bitplane_finish(lo, hi, W[64], s_I0, s_I2, s_II0, s_II2);
}

/*
 * Fast single-block verifier for multi-DV blocks or queue leftovers (1..2
 * items). Uses hardware SHA-1 forward rounds, 2-cycle pinned scalar backwards
 * recompression, and exact early exit at t=4 (where a0 = rol32(e4, 2)).
 */
SHA1DC_TGT_SHA1 static SHA1DC_VPCS_NOINLINE
void verify_single_opt1x(SHA1_CTX *ctx, sha1dc_verify_fn fallback,
			 const uint32_t ihvin[5], const uint32_t ihvout[5],
			 const unsigned char *blk, uint32_t dvmask)
{
	const uint32x4_t K0 = vdupq_n_u32(0x5A827999u);
	const uint32x4_t K1 = vdupq_n_u32(0x6ED9EBA1u);
	const uint32x4_t K2 = vdupq_n_u32(0x8F1BBCDCu);
	const uint32x4_t K3 = vdupq_n_u32(0xCA62C1D6u);
	uint32_t W[80], m2[80];
	uint32_t s58[5], s65[5] = { 0, 0, 0, 0, 0 };
	uint32x4_t A = vld1q_u32(ihvin);
	uint32x2_t E0 = vld1_dup_u32(ihvin + 4), E1;
	uint32x4_t M0, M1, M2, M3;
	uint32_t sa, sb, sc, sd, se, rem;

	/* Expand W[0..79] and advance state to round 56 in hardware. */
	M0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0)));
	M1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
	M2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
	M3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
	vst1q_u32(W + 0, M0);
	vst1q_u32(W + 4, M1);
	vst1q_u32(W + 8, M2);
	vst1q_u32(W + 12, M3);

#define RS1(op, K, a, b, c, d, wk, ei, eo) do { \
	eo = sha1dc_sha1h_v(A); \
	A = op(A, ei, vaddq_u32(a, K)); \
	a = vsha1su1q_u32(vsha1su0q_u32(a, b, c), d); \
	vst1q_u32(W + (wk), a); \
} while (0)
	RS1(sha1dc_sha1c_v, K0, M0, M1, M2, M3, 16, E0, E1);
	RS1(sha1dc_sha1c_v, K0, M1, M2, M3, M0, 20, E1, E0);
	RS1(sha1dc_sha1c_v, K0, M2, M3, M0, M1, 24, E0, E1);
	RS1(sha1dc_sha1c_v, K0, M3, M0, M1, M2, 28, E1, E0);
	RS1(sha1dc_sha1c_v, K0, M0, M1, M2, M3, 32, E0, E1);
	RS1(sha1dc_sha1p_v, K1, M1, M2, M3, M0, 36, E1, E0);
	RS1(sha1dc_sha1p_v, K1, M2, M3, M0, M1, 40, E0, E1);
	RS1(sha1dc_sha1p_v, K1, M3, M0, M1, M2, 44, E1, E0);
	RS1(sha1dc_sha1p_v, K1, M0, M1, M2, M3, 48, E0, E1);
	RS1(sha1dc_sha1p_v, K1, M1, M2, M3, M0, 52, E1, E0);
	RS1(sha1dc_sha1m_v, K2, M2, M3, M0, M1, 56, E0, E1);
	RS1(sha1dc_sha1m_v, K2, M3, M0, M1, M2, 60, E1, E0);
	RS1(sha1dc_sha1m_v, K2, M0, M1, M2, M3, 64, E0, E1);
	RS1(sha1dc_sha1m_v, K2, M1, M2, M3, M0, 68, E1, E0);
#undef RS1
	M2 = vsha1su1q_u32(vsha1su0q_u32(M2, M3, M0), M1);
	vst1q_u32(W + 72, M2);
	M3 = vsha1su1q_u32(vsha1su0q_u32(M3, M0, M1), M2);
	vst1q_u32(W + 76, M3);

	/* Compute step-58 state, and step-65 state only if any testt=65 DV is set. */
	sa = vgetq_lane_u32(A, 0);
	sb = vgetq_lane_u32(A, 1);
	sc = vgetq_lane_u32(A, 2);
	sd = vgetq_lane_u32(A, 3);
	se = vget_lane_u32(E0, 0);
	SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, sa, sb, sc, sd, se, W[56]);
	SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, sa, sb, sc, sd, se, W[57]);
	s58[0] = sa; s58[1] = sb; s58[2] = sc; s58[3] = sd; s58[4] = se;

	if (dvmask & 0xff80f800u) {
		SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, sa, sb, sc, sd, se, W[58]);
		SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, sa, sb, sc, sd, se, W[59]);
		SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, sa, sb, sc, sd, se, W[60]);
		SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, sa, sb, sc, sd, se, W[61]);
		SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, sa, sb, sc, sd, se, W[62]);
		SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, sa, sb, sc, sd, se, W[63]);
		SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, sa, sb, sc, sd, se, W[64]);
		s65[0] = sa; s65[1] = sb; s65[2] = sc; s65[3] = sd; s65[4] = se;
	}

	/* Verify each flagged DV in dvmask via ctz iteration. */
	rem = dvmask;
	while (rem) {
		int dv = __builtin_ctz(rem);
		const uint32_t *dm = sha1_dvs[dv].dm;
		uint32_t a, b, c, d, e, f0, a0;
		int j;

		rem &= rem - 1;
		for (j = 4; j < 80; j += 4)
			vst1q_u32(m2 + j, veorq_u32(vld1q_u32(W + j), vld1q_u32(dm + j)));

		if (sha1_dvs[dv].testt == 58) {
			uint32_t fa, fb, fc, fd, fe;
			uint32x4_t FA;
			uint32x2_t FE0, FE1;

			a = s58[0]; b = s58[1]; c = s58[2]; d = s58[3]; e = s58[4];
			fa = a; fb = b; fc = c; fd = d; fe = e;
			SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, fa, fb, fc, fd, fe, m2[58]);
			SHA1DC_FW_STEP(SHA1DC_F3, 0x8F1BBCDCu, fa, fb, fc, fd, fe, m2[59]);
			FA = sha1dc_v4_u32(fa, fb, fc, fd);
			FE0 = vdup_n_u32(fe);
			FE1 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE0, vaddq_u32(vld1q_u32(m2 + 60), K3));
			FE0 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE1, vaddq_u32(vld1q_u32(m2 + 64), K3));
			FE1 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE0, vaddq_u32(vld1q_u32(m2 + 68), K3));
			FE0 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE1, vaddq_u32(vld1q_u32(m2 + 72), K3));
			FE1 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE0, vaddq_u32(vld1q_u32(m2 + 76), K3));
			(void)FE1;
			f0 = vgetq_lane_u32(FA, 0);
		} else {
			uint32_t fa, fb, fc, fd, fe;
			uint32x4_t FA;
			uint32x2_t FE0, FE1;

			a = s65[0]; b = s65[1]; c = s65[2]; d = s65[3]; e = s65[4];
			fa = a; fb = b; fc = c; fd = d; fe = e;
			SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, fa, fb, fc, fd, fe, m2[65]);
			SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, fa, fb, fc, fd, fe, m2[66]);
			SHA1DC_FW_STEP(SHA1DC_F4, 0xCA62C1D6u, fa, fb, fc, fd, fe, m2[67]);
			FA = sha1dc_v4_u32(fa, fb, fc, fd);
			FE0 = vdup_n_u32(fe);
			FE1 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE0, vaddq_u32(vld1q_u32(m2 + 68), K3));
			FE0 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE1, vaddq_u32(vld1q_u32(m2 + 72), K3));
			FE1 = sha1dc_sha1h_v(FA); FA = sha1dc_sha1p_v(FA, FE0, vaddq_u32(vld1q_u32(m2 + 76), K3));
			(void)FE1;
			f0 = vgetq_lane_u32(FA, 0);
			SHA1DC_BW_5(SHA1DC_BW_R4, a, b, c, d, e, m2, 64);
			SHA1DC_BW_R3(a, b, c, d, e, m2[59]);
			SHA1DC_BW_R3(a, b, c, d, e, m2[58]);
		}

		SHA1DC_BW_R3(a, b, c, d, e, m2[57]);
		SHA1DC_BW_R3(a, b, c, d, e, m2[56]);
		SHA1DC_BW_R3(a, b, c, d, e, m2[55]);
		SHA1DC_BW_5(SHA1DC_BW_R3, a, b, c, d, e, m2, 54);
		SHA1DC_BW_5(SHA1DC_BW_R3, a, b, c, d, e, m2, 49);
		SHA1DC_BW_5(SHA1DC_BW_R3, a, b, c, d, e, m2, 44);
		SHA1DC_BW_5(SHA1DC_BW_R2, a, b, c, d, e, m2, 39);
		SHA1DC_BW_5(SHA1DC_BW_R2, a, b, c, d, e, m2, 34);
		SHA1DC_BW_5(SHA1DC_BW_R2, a, b, c, d, e, m2, 29);
		SHA1DC_BW_5(SHA1DC_BW_R2, a, b, c, d, e, m2, 24);
		SHA1DC_BW_5(SHA1DC_BW_R1, a, b, c, d, e, m2, 19);
		SHA1DC_BW_5(SHA1DC_BW_R1, a, b, c, d, e, m2, 14);
		SHA1DC_BW_5(SHA1DC_BW_R1, a, b, c, d, e, m2, 9);
		SHA1DC_BW_R1(a, b, c, d, e, m2[4]);

		a0 = SHA1DC_ROL32(e, 2);
		if (__builtin_expect(a0 + f0 == ihvout[0] ||
				     (ctx->reduced_round_coll && a0 == ihvin[0]), 0)) {
			fallback(ctx, ihvin, ihvout, blk, dvmask);
			return;
		}
	}
}

/*
 * Interleaved 4-block hardware SHA-1 round + transposed WT store. The empty
 * asm pin prevents aggressive out-of-order schedulers (such as -mcpu=native on
 * Apple Silicon) from hoisting sha1su chains across rounds and spilling M[k].
 */
#define SHA1DC_R4_TR_PIN(q, WT, op, Kr, mi, m1, m2, m3, wk, Kwt) do { \
	uint32x4_t _x[4]; \
	int _k; \
	for (_k = 0; _k < 4; _k++) { \
		uint32x4_t _t = vaddq_u32(M[_k][mi], Kr); \
		uint32x2_t _en = sha1dc_sha1h_v(A[_k]); \
		A[_k] = op(A[_k], E[_k], _t); \
		E[_k] = _en; \
		M[_k][mi] = vsha1su1q_u32(vsha1su0q_u32(M[_k][mi], M[_k][m1], M[_k][m2]), M[_k][m3]); \
		_x[_k] = vaddq_u32(veorq_u32(M[_k][mi], vld1q_u32((q)[_k].dm + (wk))), Kwt); \
	} \
	SHA1DC_TRANSPOSE_4X4(_x[0], _x[1], _x[2], _x[3], (WT) + (wk)); \
	__asm__ volatile("" : "+w"(A[0]), "+w"(A[1]), "+w"(A[2]), "+w"(A[3]), \
			      "+w"(M[0][mi]), "+w"(M[1][mi]), "+w"(M[2][mi]), "+w"(M[3][mi])); \
} while (0)

/*
 * Shared all-NEON 4-block prep for testt=58. Produces transposed WT[4..59]
 * (with round constants pre-added) and st[0..5] = {a, b, c, d, e, f0} without
 * vector-to-GPR crossings.
 */
SHA1DC_TGT_SHA1 static __attribute__((noinline))
void prep4_58_neon(const sha1dc_flagged_item_t q[4], uint32x4_t WT[60],
		   uint32x4_t st[6])
{
	const uint32x4_t K0 = vdupq_n_u32(0x5A827999u);
	const uint32x4_t K1 = vdupq_n_u32(0x6ED9EBA1u);
	const uint32x4_t K2 = vdupq_n_u32(0x8F1BBCDCu);
	const uint32x4_t K3 = vdupq_n_u32(0xCA62C1D6u);
	const uint32x4_t Z  = vdupq_n_u32(0);
	uint32x4_t m2_tail[4][5], A[4], M[4][4], w56t[4], _st[4], FA[4];
	uint32x2_t E[4];
	uint32x4_t sa, sb, sc, sd, se;
	int k, j, r;

	/* Load chaining values and message blocks, and transpose WT[4..15]. */
	for (k = 0; k < 4; k++) {
		A[k] = vld1q_u32(q[k].ihvin);
		E[k] = vld1_dup_u32(q[k].ihvin + 4);
		M[k][0] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 0)));
		M[k][1] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 16)));
		M[k][2] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 32)));
		M[k][3] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 48)));
	}
	for (j = 1; j < 4; j++) {
		uint32x4_t x0 = vaddq_u32(veorq_u32(M[0][j], vld1q_u32(q[0].dm + j * 4)), K0);
		uint32x4_t x1 = vaddq_u32(veorq_u32(M[1][j], vld1q_u32(q[1].dm + j * 4)), K0);
		uint32x4_t x2 = vaddq_u32(veorq_u32(M[2][j], vld1q_u32(q[2].dm + j * 4)), K0);
		uint32x4_t x3 = vaddq_u32(veorq_u32(M[3][j], vld1q_u32(q[3].dm + j * 4)), K0);

		SHA1DC_TRANSPOSE_4X4(x0, x1, x2, x3, WT + j * 4);
	}
	__asm__ volatile("" : "+w"(A[0]), "+w"(A[1]), "+w"(A[2]), "+w"(A[3]));

	/* Interleaved hardware rounds 0..39 producing WT[16..55]. */
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 0, 1, 2, 3, 16, K0);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 1, 2, 3, 0, 20, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 2, 3, 0, 1, 24, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 3, 0, 1, 2, 28, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 0, 1, 2, 3, 32, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 1, 2, 3, 0, 36, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 2, 3, 0, 1, 40, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 3, 0, 1, 2, 44, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 0, 1, 2, 3, 48, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 1, 2, 3, 0, 52, K2);

	/* Rounds 40..55 producing WT[56..59], raw w56t[0..1], and m2_tail[60..79]. */
	{
		uint32x4_t _x[4], _w[4];

		for (k = 0; k < 4; k++) {
			uint32x2_t en = sha1dc_sha1h_v(A[k]);

			A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][2], K2));
			E[k] = en;
			M[k][2] = vsha1su1q_u32(vsha1su0q_u32(M[k][2], M[k][3], M[k][0]), M[k][1]);
			_w[k] = vaddq_u32(M[k][2], K2);
			_x[k] = vaddq_u32(veorq_u32(M[k][2], vld1q_u32(q[k].dm + 56)), K2);
		}
		SHA1DC_TRANSPOSE_4X4(_w[0], _w[1], _w[2], _w[3], w56t);
		SHA1DC_TRANSPOSE_4X4(_x[0], _x[1], _x[2], _x[3], WT + 56);
		__asm__ volatile("" : "+w"(A[0]), "+w"(A[1]), "+w"(A[2]), "+w"(A[3]));
	}
	for (k = 0; k < 4; k++) {
		uint32x2_t en = sha1dc_sha1h_v(A[k]);

		A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][3], K2));
		E[k] = en;
		M[k][3] = vsha1su1q_u32(vsha1su0q_u32(M[k][3], M[k][0], M[k][1]), M[k][2]);
		m2_tail[k][0] = vaddq_u32(veorq_u32(M[k][3], vld1q_u32(q[k].dm + 60)), K3);
	}
	for (k = 0; k < 4; k++) {
		uint32x2_t en = sha1dc_sha1h_v(A[k]);

		A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][0], K2));
		E[k] = en;
		M[k][0] = vsha1su1q_u32(vsha1su0q_u32(M[k][0], M[k][1], M[k][2]), M[k][3]);
		m2_tail[k][1] = vaddq_u32(veorq_u32(M[k][0], vld1q_u32(q[k].dm + 64)), K3);
	}
	for (k = 0; k < 4; k++) {
		uint32x2_t en = sha1dc_sha1h_v(A[k]);

		A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][1], K2));
		E[k] = en;
		M[k][1] = vsha1su1q_u32(vsha1su0q_u32(M[k][1], M[k][2], M[k][3]), M[k][0]);
		m2_tail[k][2] = vaddq_u32(veorq_u32(M[k][1], vld1q_u32(q[k].dm + 68)), K3);
		M[k][2] = vsha1su1q_u32(vsha1su0q_u32(M[k][2], M[k][3], M[k][0]), M[k][1]);
		m2_tail[k][3] = vaddq_u32(veorq_u32(M[k][2], vld1q_u32(q[k].dm + 72)), K3);
		M[k][3] = vsha1su1q_u32(vsha1su0q_u32(M[k][3], M[k][0], M[k][1]), M[k][2]);
		m2_tail[k][4] = vaddq_u32(veorq_u32(M[k][3], vld1q_u32(q[k].dm + 76)), K3);
	}

	/* Transpose round-56 state into NEON lanes, step 56..57 -> s58, 58..59 -> round 60. */
	SHA1DC_TRANSPOSE_4X4(A[0], A[1], A[2], A[3], _st);
	sa = _st[0]; sb = _st[1]; sc = _st[2]; sd = _st[3];
	se = vcombine_u32(vzip1_u32(E[0], E[1]), vzip1_u32(E[2], E[3]));
	SHA1DC_NEON_FW_R3(sa, sb, sc, sd, se, w56t[0], Z);
	SHA1DC_NEON_FW_R3(sa, sb, sc, sd, se, w56t[1], Z);
	st[0] = sa; st[1] = sb; st[2] = sc; st[3] = sd; st[4] = se;

	SHA1DC_NEON_FW_R3(sa, sb, sc, sd, se, WT[58], Z);
	SHA1DC_NEON_FW_R3(sa, sb, sc, sd, se, WT[59], Z);

	/* Transpose back and finish disturbed forward rounds 60..79 in hardware. */
	SHA1DC_TRANSPOSE_4X4(sa, sb, sc, sd, FA);
	E[0] = vget_low_u32(se);
	E[1] = vdup_lane_u32(vget_low_u32(se), 1);
	E[2] = vget_high_u32(se);
	E[3] = vdup_lane_u32(vget_high_u32(se), 1);
	for (r = 0; r < 5; r++) {
		for (k = 0; k < 4; k++) {
			uint32x2_t en = sha1dc_sha1h_v(FA[k]);

			FA[k] = sha1dc_sha1p_v(FA[k], E[k], m2_tail[k][r]);
			E[k] = en;
		}
	}
	st[5] = vcombine_u32(vzip1_u32(vget_low_u32(FA[0]), vget_low_u32(FA[1])),
			     vzip1_u32(vget_low_u32(FA[2]), vget_low_u32(FA[3])));
}

/*
 * Shared all-NEON 4-block prep for testt=65. Produces transposed WT[4..67]
 * and st[0..5] = {a, b, c, d, e, f0} at step 65.
 */
SHA1DC_TGT_SHA1 static __attribute__((noinline))
void prep4_65_neon(const sha1dc_flagged_item_t q[4], uint32x4_t WT[68],
		   uint32x4_t st[6])
{
	const uint32x4_t K0 = vdupq_n_u32(0x5A827999u);
	const uint32x4_t K1 = vdupq_n_u32(0x6ED9EBA1u);
	const uint32x4_t K2 = vdupq_n_u32(0x8F1BBCDCu);
	const uint32x4_t K3 = vdupq_n_u32(0xCA62C1D6u);
	const uint32x4_t Z  = vdupq_n_u32(0);
	uint32x4_t m2_tail[4][3], A[4], M[4][4], _st[4], FA[4];
	uint32x2_t E[4];
	uint32x4_t w64t, sa, sb, sc, sd, se;
	int k, j, r;

	/* Load chaining values and message blocks, and transpose WT[4..15]. */
	for (k = 0; k < 4; k++) {
		A[k] = vld1q_u32(q[k].ihvin);
		E[k] = vld1_dup_u32(q[k].ihvin + 4);
		M[k][0] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 0)));
		M[k][1] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 16)));
		M[k][2] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 32)));
		M[k][3] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(q[k].blk + 48)));
	}
	for (j = 1; j < 4; j++) {
		uint32x4_t x0 = vaddq_u32(veorq_u32(M[0][j], vld1q_u32(q[0].dm + j * 4)), K0);
		uint32x4_t x1 = vaddq_u32(veorq_u32(M[1][j], vld1q_u32(q[1].dm + j * 4)), K0);
		uint32x4_t x2 = vaddq_u32(veorq_u32(M[2][j], vld1q_u32(q[2].dm + j * 4)), K0);
		uint32x4_t x3 = vaddq_u32(veorq_u32(M[3][j], vld1q_u32(q[3].dm + j * 4)), K0);

		SHA1DC_TRANSPOSE_4X4(x0, x1, x2, x3, WT + j * 4);
	}
	__asm__ volatile("" : "+w"(A[0]), "+w"(A[1]), "+w"(A[2]), "+w"(A[3]));

	/* Interleaved hardware rounds 0..47 producing WT[16..63]. */
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 0, 1, 2, 3, 16, K0);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 1, 2, 3, 0, 20, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 2, 3, 0, 1, 24, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 3, 0, 1, 2, 28, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1c_v, K0, 0, 1, 2, 3, 32, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 1, 2, 3, 0, 36, K1);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 2, 3, 0, 1, 40, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 3, 0, 1, 2, 44, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 0, 1, 2, 3, 48, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1p_v, K1, 1, 2, 3, 0, 52, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1m_v, K2, 2, 3, 0, 1, 56, K2);
	SHA1DC_R4_TR_PIN(q, WT, sha1dc_sha1m_v, K2, 3, 0, 1, 2, 60, K3);

	/* Rounds 48..63 producing WT[64..67], raw w64t, and m2_tail[68..79]. */
	{
		uint32x4_t _x[4], _w[4];

		for (k = 0; k < 4; k++) {
			uint32x2_t en = sha1dc_sha1h_v(A[k]);

			A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][0], K2));
			E[k] = en;
			M[k][0] = vsha1su1q_u32(vsha1su0q_u32(M[k][0], M[k][1], M[k][2]), M[k][3]);
			_w[k] = vaddq_u32(M[k][0], K3);
			_x[k] = vaddq_u32(veorq_u32(M[k][0], vld1q_u32(q[k].dm + 64)), K3);
		}
		w64t = vcombine_u32(vzip1_u32(vget_low_u32(_w[0]), vget_low_u32(_w[1])),
				    vzip1_u32(vget_low_u32(_w[2]), vget_low_u32(_w[3])));
		SHA1DC_TRANSPOSE_4X4(_x[0], _x[1], _x[2], _x[3], WT + 64);
		__asm__ volatile("" : "+w"(A[0]), "+w"(A[1]), "+w"(A[2]), "+w"(A[3]));
	}
	for (k = 0; k < 4; k++) {
		uint32x2_t en = sha1dc_sha1h_v(A[k]);

		A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][1], K2));
		E[k] = en;
		M[k][1] = vsha1su1q_u32(vsha1su0q_u32(M[k][1], M[k][2], M[k][3]), M[k][0]);
		m2_tail[k][0] = vaddq_u32(veorq_u32(M[k][1], vld1q_u32(q[k].dm + 68)), K3);
	}
	for (k = 0; k < 4; k++) {
		uint32x2_t en = sha1dc_sha1h_v(A[k]);

		A[k] = sha1dc_sha1m_v(A[k], E[k], vaddq_u32(M[k][2], K2));
		E[k] = en;
		M[k][2] = vsha1su1q_u32(vsha1su0q_u32(M[k][2], M[k][3], M[k][0]), M[k][1]);
		m2_tail[k][1] = vaddq_u32(veorq_u32(M[k][2], vld1q_u32(q[k].dm + 72)), K3);
	}
	for (k = 0; k < 4; k++) {
		uint32x2_t en = sha1dc_sha1h_v(A[k]);

		A[k] = sha1dc_sha1p_v(A[k], E[k], vaddq_u32(M[k][3], K3));
		E[k] = en;
		M[k][3] = vsha1su1q_u32(vsha1su0q_u32(M[k][3], M[k][0], M[k][1]), M[k][2]);
		m2_tail[k][2] = vaddq_u32(veorq_u32(M[k][3], vld1q_u32(q[k].dm + 76)), K3);
	}

	/* Transpose round-64 state, step 64 -> s65, 65..67 -> round 68, HW 68..79. */
	SHA1DC_TRANSPOSE_4X4(A[0], A[1], A[2], A[3], _st);
	sa = _st[0]; sb = _st[1]; sc = _st[2]; sd = _st[3];
	se = vcombine_u32(vzip1_u32(E[0], E[1]), vzip1_u32(E[2], E[3]));
	SHA1DC_NEON_FW_R4(sa, sb, sc, sd, se, w64t, Z);
	st[0] = sa; st[1] = sb; st[2] = sc; st[3] = sd; st[4] = se;

	SHA1DC_NEON_FW_R4(sa, sb, sc, sd, se, WT[65], Z);
	SHA1DC_NEON_FW_R4(sa, sb, sc, sd, se, WT[66], Z);
	SHA1DC_NEON_FW_R4(sa, sb, sc, sd, se, WT[67], Z);

	SHA1DC_TRANSPOSE_4X4(sa, sb, sc, sd, FA);
	E[0] = vget_low_u32(se);
	E[1] = vdup_lane_u32(vget_low_u32(se), 1);
	E[2] = vget_high_u32(se);
	E[3] = vdup_lane_u32(vget_high_u32(se), 1);
	for (r = 0; r < 3; r++) {
		for (k = 0; k < 4; k++) {
			uint32x2_t en = sha1dc_sha1h_v(FA[k]);

			FA[k] = sha1dc_sha1p_v(FA[k], E[k], m2_tail[k][r]);
			E[k] = en;
		}
	}
	st[5] = vcombine_u32(vzip1_u32(vget_low_u32(FA[0]), vget_low_u32(FA[1])),
			     vzip1_u32(vget_low_u32(FA[2]), vget_low_u32(FA[3])));
}

/* 4-way branchless verifier for testt=58; returns nonzero on any collision match. */
SHA1DC_TGT_SHA1 static SHA1DC_VPCS_NOINLINE
uint32_t verify_58_x4(const sha1dc_flagged_item_t q[4], int reduced)
{
	const uint32x4_t Z = vdupq_n_u32(0);
	uint32x4_t WT[60], st[6];
	uint32x4_t a, b, c, d, e, f0, a0, out0, hit;
	int t;

	prep4_58_neon(q, WT, st);
	a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f0 = st[5];

	SHA1DC_NSTEP_R3(a, b, c, d, e, WT[57], Z);
	SHA1DC_NSTEP_R3(b, c, d, e, a, WT[56], Z);
	SHA1DC_NSTEP_R3(c, d, e, a, b, WT[55], Z);
	for (t = 54; t >= 44; t -= 5)
		SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R3, d, e, a, b, c, WT, t, Z);
	for (t = 39; t >= 24; t -= 5)
		SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R24, d, e, a, b, c, WT, t, Z);
	for (t = 19; t >= 9; t -= 5)
		SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R1, d, e, a, b, c, WT, t, Z);
	SHA1DC_NSTEP_R1(d, e, a, b, c, WT[4], Z);

	a0 = sha1dc_vrol2(d, Z);
	out0 = sha1dc_v4_u32(q[0].ihvout[0], q[1].ihvout[0], q[2].ihvout[0], q[3].ihvout[0]);
	hit = vceqq_u32(vaddq_u32(a0, f0), out0);
	if (__builtin_expect(reduced, 0)) {
		uint32x4_t in0 = sha1dc_v4_u32(q[0].ihvin[0], q[1].ihvin[0],
					       q[2].ihvin[0], q[3].ihvin[0]);
		hit = vorrq_u32(hit, vceqq_u32(a0, in0));
	}
	return vmaxvq_u32(hit);
}

/* 8-way interleaved verifier for testt=58 (two 4-lane chains saturate NEON pipes). */
SHA1DC_TGT_SHA1 static SHA1DC_VPCS_NOINLINE
uint32_t verify_58_x8(const sha1dc_flagged_item_t q[8], int reduced)
{
	const uint32x4_t Z = vdupq_n_u32(0);
	uint32x4_t WT0[60], WT1[60], st0[6], st1[6];
	uint32x4_t a0, b0, c0, d0, e0, f0, a1, b1, c1, d1, e1, f1;
	uint32x4_t r0, r1, o0, o1, hit;
	int t;

	prep4_58_neon(q, WT0, st0);
	prep4_58_neon(q + 4, WT1, st1);
	a0 = st0[0]; b0 = st0[1]; c0 = st0[2]; d0 = st0[3]; e0 = st0[4]; f0 = st0[5];
	a1 = st1[0]; b1 = st1[1]; c1 = st1[2]; d1 = st1[3]; e1 = st1[4]; f1 = st1[5];

	SHA1DC_NSTEP_R3(a0, b0, c0, d0, e0, WT0[57], Z);
	SHA1DC_NSTEP_R3(a1, b1, c1, d1, e1, WT1[57], Z);
	SHA1DC_NSTEP_R3(b0, c0, d0, e0, a0, WT0[56], Z);
	SHA1DC_NSTEP_R3(b1, c1, d1, e1, a1, WT1[56], Z);
	SHA1DC_NSTEP_R3(c0, d0, e0, a0, b0, WT0[55], Z);
	SHA1DC_NSTEP_R3(c1, d1, e1, a1, b1, WT1[55], Z);
	for (t = 54; t >= 44; t -= 5)
		SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R3, d0, e0, a0, b0, c0, WT0,
				 d1, e1, a1, b1, c1, WT1, t, Z);
	for (t = 39; t >= 24; t -= 5)
		SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R24, d0, e0, a0, b0, c0, WT0,
				 d1, e1, a1, b1, c1, WT1, t, Z);
	for (t = 19; t >= 9; t -= 5)
		SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R1, d0, e0, a0, b0, c0, WT0,
				 d1, e1, a1, b1, c1, WT1, t, Z);
	SHA1DC_NSTEP_R1(d0, e0, a0, b0, c0, WT0[4], Z);
	SHA1DC_NSTEP_R1(d1, e1, a1, b1, c1, WT1[4], Z);

	r0 = sha1dc_vrol2(d0, Z);
	r1 = sha1dc_vrol2(d1, Z);
	o0 = sha1dc_v4_u32(q[0].ihvout[0], q[1].ihvout[0], q[2].ihvout[0], q[3].ihvout[0]);
	o1 = sha1dc_v4_u32(q[4].ihvout[0], q[5].ihvout[0], q[6].ihvout[0], q[7].ihvout[0]);
	hit = vorrq_u32(vceqq_u32(vaddq_u32(r0, f0), o0),
			vceqq_u32(vaddq_u32(r1, f1), o1));
	if (__builtin_expect(reduced, 0)) {
		uint32x4_t i0 = sha1dc_v4_u32(q[0].ihvin[0], q[1].ihvin[0],
					      q[2].ihvin[0], q[3].ihvin[0]);
		uint32x4_t i1 = sha1dc_v4_u32(q[4].ihvin[0], q[5].ihvin[0],
					      q[6].ihvin[0], q[7].ihvin[0]);
		hit = vorrq_u32(hit, vorrq_u32(vceqq_u32(r0, i0), vceqq_u32(r1, i1)));
	}
	return vmaxvq_u32(hit);
}

/* 4-way branchless verifier for testt=65; returns nonzero on any collision match. */
SHA1DC_TGT_SHA1 static SHA1DC_VPCS_NOINLINE
uint32_t verify_65_x4(const sha1dc_flagged_item_t q[4], int reduced)
{
	const uint32x4_t Z = vdupq_n_u32(0);
	uint32x4_t WT[68], st[6];
	uint32x4_t a, b, c, d, e, f0, a0, out0, hit;
	int t;

	prep4_65_neon(q, WT, st);
	a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f0 = st[5];

	SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R24, a, b, c, d, e, WT, 64, Z);
	for (t = 59; t >= 44; t -= 5)
		SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R3, a, b, c, d, e, WT, t, Z);
	for (t = 39; t >= 24; t -= 5)
		SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R24, a, b, c, d, e, WT, t, Z);
	for (t = 19; t >= 9; t -= 5)
		SHA1DC_NSTEP5_1X(SHA1DC_NSTEP_R1, a, b, c, d, e, WT, t, Z);
	SHA1DC_NSTEP_R1(a, b, c, d, e, WT[4], Z);

	a0 = sha1dc_vrol2(a, Z);
	out0 = sha1dc_v4_u32(q[0].ihvout[0], q[1].ihvout[0], q[2].ihvout[0], q[3].ihvout[0]);
	hit = vceqq_u32(vaddq_u32(a0, f0), out0);
	if (__builtin_expect(reduced, 0)) {
		uint32x4_t in0 = sha1dc_v4_u32(q[0].ihvin[0], q[1].ihvin[0],
					       q[2].ihvin[0], q[3].ihvin[0]);
		hit = vorrq_u32(hit, vceqq_u32(a0, in0));
	}
	return vmaxvq_u32(hit);
}

/* 8-way interleaved verifier for testt=65. */
SHA1DC_TGT_SHA1 static SHA1DC_VPCS_NOINLINE
uint32_t verify_65_x8(const sha1dc_flagged_item_t q[8], int reduced)
{
	const uint32x4_t Z = vdupq_n_u32(0);
	uint32x4_t WT0[68], WT1[68], st0[6], st1[6];
	uint32x4_t a0, b0, c0, d0, e0, f0, a1, b1, c1, d1, e1, f1;
	uint32x4_t r0, r1, o0, o1, hit;
	int t;

	prep4_65_neon(q, WT0, st0);
	prep4_65_neon(q + 4, WT1, st1);
	a0 = st0[0]; b0 = st0[1]; c0 = st0[2]; d0 = st0[3]; e0 = st0[4]; f0 = st0[5];
	a1 = st1[0]; b1 = st1[1]; c1 = st1[2]; d1 = st1[3]; e1 = st1[4]; f1 = st1[5];

	SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R24, a0, b0, c0, d0, e0, WT0,
			 a1, b1, c1, d1, e1, WT1, 64, Z);
	for (t = 59; t >= 44; t -= 5)
		SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R3, a0, b0, c0, d0, e0, WT0,
				 a1, b1, c1, d1, e1, WT1, t, Z);
	for (t = 39; t >= 24; t -= 5)
		SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R24, a0, b0, c0, d0, e0, WT0,
				 a1, b1, c1, d1, e1, WT1, t, Z);
	for (t = 19; t >= 9; t -= 5)
		SHA1DC_NSTEP5_2X(SHA1DC_NSTEP_R1, a0, b0, c0, d0, e0, WT0,
				 a1, b1, c1, d1, e1, WT1, t, Z);
	SHA1DC_NSTEP_R1(a0, b0, c0, d0, e0, WT0[4], Z);
	SHA1DC_NSTEP_R1(a1, b1, c1, d1, e1, WT1[4], Z);

	r0 = sha1dc_vrol2(a0, Z);
	r1 = sha1dc_vrol2(a1, Z);
	o0 = sha1dc_v4_u32(q[0].ihvout[0], q[1].ihvout[0], q[2].ihvout[0], q[3].ihvout[0]);
	o1 = sha1dc_v4_u32(q[4].ihvout[0], q[5].ihvout[0], q[6].ihvout[0], q[7].ihvout[0]);
	hit = vorrq_u32(vceqq_u32(vaddq_u32(r0, f0), o0),
			vceqq_u32(vaddq_u32(r1, f1), o1));
	if (__builtin_expect(reduced, 0)) {
		uint32x4_t i0 = sha1dc_v4_u32(q[0].ihvin[0], q[1].ihvin[0],
					      q[2].ihvin[0], q[3].ihvin[0]);
		uint32x4_t i1 = sha1dc_v4_u32(q[4].ihvin[0], q[5].ihvin[0],
					      q[6].ihvin[0], q[7].ihvin[0]);
		hit = vorrq_u32(hit, vorrq_u32(vceqq_u32(r0, i0), vceqq_u32(r1, i1)));
	}
	return vmaxvq_u32(hit);
}

/* Vector-PCS wrapper for exact collision fallback so handle_cand stays vector-free. */
static SHA1DC_VPCS_NOINLINE
void fallback_verify_batch(SHA1_CTX *ctx, sha1dc_verify_fn fallback,
			   const sha1dc_flagged_item_t *q, int n)
{
	int k;

	for (k = 0; k < n; k++)
		fallback(ctx, q[k].ihvin, q[k].ihvout, q[k].blk, q[k].dvmask);
}

/*
 * Cold handler for blocks surviving the inline 95% PPV filter (~4.94% of
 * random blocks). Resolves exact dvmask (87% inline, 13% cold re-expansion),
 * enqueues single-DV blocks into q58/q65, and flushes full batches of 8.
 */
static SHA1DC_VPCS_NOINLINE
void handle_cand_x8(sha1dc_verify_queue_t *vq, const uint32_t ihvin[5],
		    const uint32_t ihvout[5], const unsigned char *blk,
		    uint32_t s_I0, uint32_t s_I2, uint32_t s_II0, uint32_t s_II2)
{
	uint32_t dvmask;
	int dv;

	/* Resolve exact dvmask, calling finish_from_block_cold only when needed. */
	if (__builtin_expect(((s_I0 & UBC_BP_NEED_SLOW_I0) |
			      (s_I2 & UBC_BP_NEED_SLOW_I2) |
			      (s_II0 & UBC_BP_NEED_SLOW_II0) |
			      (s_II2 & UBC_BP_NEED_SLOW_II2)) == 0, 1)) {
		dvmask = ubc_bitplane_pack_exact(s_I0, s_I2, s_II0, s_II2);
	} else {
		dvmask = finish_from_block_cold(blk, s_I0, s_I2, s_II0, s_II2);
		if (!dvmask)
			return;
	}

	/* Handle rare multi-DV blocks immediately with single-block verifier. */
	if (__builtin_expect((dvmask & (dvmask - 1)) != 0, 0)) {
		verify_single_opt1x(vq->ctx, vq->fallback, ihvin, ihvout, blk, dvmask);
		return;
	}

	/* Enqueue into the matching testt queue and flush at batch size 8. */
	dv = __builtin_ctz(dvmask);
	if (sha1_dvs[dv].testt == 58) {
		sha1dc_flagged_item_t *it = &vq->q58[vq->n58++];

		memcpy(it->ihvin, ihvin, 20);
		memcpy(it->ihvout, ihvout, 20);
		it->blk = blk;
		it->dm = sha1_dvs[dv].dm;
		it->dvmask = dvmask;
		if (vq->n58 == 8) {
			if (__builtin_expect(verify_58_x8(vq->q58, vq->ctx->reduced_round_coll) != 0, 0))
				fallback_verify_batch(vq->ctx, vq->fallback, vq->q58, 8);
			vq->n58 = 0;
		}
	} else {
		sha1dc_flagged_item_t *it = &vq->q65[vq->n65++];

		memcpy(it->ihvin, ihvin, 20);
		memcpy(it->ihvout, ihvout, 20);
		it->blk = blk;
		it->dm = sha1_dvs[dv].dm;
		it->dvmask = dvmask;
		if (vq->n65 == 8) {
			if (__builtin_expect(verify_65_x8(vq->q65, vq->ctx->reduced_round_coll) != 0, 0))
				fallback_verify_batch(vq->ctx, vq->fallback, vq->q65, 8);
			vq->n65 = 0;
		}
	}
}

/* Flush any remaining queued items (< 8) at the end of a streaming call. */
static __attribute__((noinline))
void flush_verify_queue(sha1dc_verify_queue_t *vq)
{
	SHA1_CTX *ctx = vq->ctx;
	sha1dc_verify_fn fb = vq->fallback;
	int n58 = vq->n58, n65 = vq->n65, k;

	/* Flush q58 using 4-way NEON for 3..4 items and scalar opt1x for 1..2. */
	if (n58 >= 4) {
		int rem = n58 - 4;

		if (__builtin_expect(verify_58_x4(vq->q58, ctx->reduced_round_coll) != 0, 0))
			fallback_verify_batch(ctx, fb, vq->q58, 4);
		if (rem == 3) {
			vq->q58[7] = vq->q58[4];
			if (__builtin_expect(verify_58_x4(vq->q58 + 4, ctx->reduced_round_coll) != 0, 0))
				fallback_verify_batch(ctx, fb, vq->q58 + 4, 3);
		} else {
			for (k = 4; k < n58; k++)
				verify_single_opt1x(ctx, fb, vq->q58[k].ihvin,
						    vq->q58[k].ihvout,
						    vq->q58[k].blk, vq->q58[k].dvmask);
		}
	} else if (n58 == 3) {
		vq->q58[3] = vq->q58[0];
		if (__builtin_expect(verify_58_x4(vq->q58, ctx->reduced_round_coll) != 0, 0))
			fallback_verify_batch(ctx, fb, vq->q58, 3);
	} else {
		for (k = 0; k < n58; k++)
			verify_single_opt1x(ctx, fb, vq->q58[k].ihvin,
					    vq->q58[k].ihvout,
					    vq->q58[k].blk, vq->q58[k].dvmask);
	}

	/* Flush q65 with the same 3..4 -> 4-way, 1..2 -> opt1x dispatch. */
	if (n65 >= 4) {
		int rem = n65 - 4;

		if (__builtin_expect(verify_65_x4(vq->q65, ctx->reduced_round_coll) != 0, 0))
			fallback_verify_batch(ctx, fb, vq->q65, 4);
		if (rem == 3) {
			vq->q65[7] = vq->q65[4];
			if (__builtin_expect(verify_65_x4(vq->q65 + 4, ctx->reduced_round_coll) != 0, 0))
				fallback_verify_batch(ctx, fb, vq->q65 + 4, 3);
		} else {
			for (k = 4; k < n65; k++)
				verify_single_opt1x(ctx, fb, vq->q65[k].ihvin,
						    vq->q65[k].ihvout,
						    vq->q65[k].blk, vq->q65[k].dvmask);
		}
	} else if (n65 == 3) {
		vq->q65[3] = vq->q65[0];
		if (__builtin_expect(verify_65_x4(vq->q65, ctx->reduced_round_coll) != 0, 0))
			fallback_verify_batch(ctx, fb, vq->q65, 3);
	} else {
		for (k = 0; k < n65; k++)
			verify_single_opt1x(ctx, fb, vq->q65[k].ihvin,
					    vq->q65[k].ihvout,
					    vq->q65[k].blk, vq->q65[k].dvmask);
	}
}

/*
 * Pipelined single-block streaming SHA-1DC engine. Compresses optional
 * first_block (e.g. ctx->buffer at chunk boundaries or SHA1DCFinal) followed
 * by len/64 blocks from data, pipelining each block's scalar UBC filter into
 * the next block's hardware SHA-1 rounds.
 */
SHA1DC_TGT_SHA1
void sha1dc_fast_stream(SHA1_CTX *ctx, const unsigned char *first_block,
			const unsigned char *data, size_t len,
			sha1dc_verify_fn fallback_verify)
{
	static const uint8_t pow2_arr[16] = {
		1, 2, 4, 8, 16, 32, 64, 128,
		1, 2, 4, 8, 16, 32, 64, 128
	};
	const uint8x16_t pow2 = vld1q_u8(pow2_arr);
	const uint32x4_t K0 = vdupq_n_u32(0x5A827999u);
	const uint32x4_t K1 = vdupq_n_u32(0x6ED9EBA1u);
	const uint32x4_t K2 = vdupq_n_u32(0x8F1BBCDCu);
	const uint32x4_t K3 = vdupq_n_u32(0xCA62C1D6u);
	uint32x4_t ABCD;
	uint32x2_t Ev;
	uint32_t ihv_hist[2][5];
	sha1dc_verify_queue_t vq;
	const unsigned char *prev_blk;
	uint32_t p_b29, p_b4, p_b6, p_b1, p_lo60, p_lo36, p_hi40, p_w64;
	int slot;

	if (!first_block && len < 64)
		return;

	ABCD = vld1q_u32(ctx->ihv);
	Ev = vld1_dup_u32(ctx->ihv + 4);
	vq.ctx = ctx;
	vq.fallback = fallback_verify;
	vq.n58 = 0;
	vq.n65 = 0;

	/* Select block 0 (ctx->buffer if provided, else first block of data). */
	if (first_block) {
		prev_blk = first_block;
	} else {
		prev_blk = data;
		data += 64;
		len -= 64;
	}

	/* Prologue: compress block 0 and extract its 4 bit-planes + SWAR words. */
	vst1q_u32(ihv_hist[0], ABCD);
	ihv_hist[0][4] = ctx->ihv[4];
	{
		uint32x4_t ABCD_SAVE = ABCD;
		uint32x2_t Ev_SAVE = Ev;
		uint32_t E0, E1;
		uint32x4_t M0, M1, M2, M3, TMP0, TMP1;
		uint32x4_t W32, W40, W48, W56, r;
		uint16x8_t T0, T1, T2, T3, U0, U1, U2, U3;
		uint8x16_t lo0, lo1, hi0, hi1, p0, p1, p2, p3, q0;
		uint64_t r0, r1;

		M0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(prev_blk + 0)));
		M1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(prev_blk + 16)));
		M2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(prev_blk + 32)));
		M3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(prev_blk + 48)));
		TMP0 = vaddq_u32(M0, K0);
		TMP1 = vaddq_u32(M1, K0);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
		ABCD = sha1dc_sha1c_v(ABCD, Ev, TMP0);
		TMP0 = vaddq_u32(M2, K0); M0 = vsha1su0q_u32(M0, M1, M2);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M3, K0); M0 = vsha1su1q_u32(M0, M3); M1 = vsha1su0q_u32(M1, M2, M3);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M0, K0); M1 = vsha1su1q_u32(M1, M0); M2 = vsha1su0q_u32(M2, M3, M0);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M1, K1); M2 = vsha1su1q_u32(M2, M1); M3 = vsha1su0q_u32(M3, M0, M1);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M2, K1); M3 = vsha1su1q_u32(M3, M2); M0 = vsha1su0q_u32(M0, M1, M2);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M3, K1); M0 = vsha1su1q_u32(M0, M3); W32 = M0; M1 = vsha1su0q_u32(M1, M2, M3);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M0, K1); M1 = vsha1su1q_u32(M1, M0);
		T0 = vuzp1q_u16(vreinterpretq_u16_u32(W32), vreinterpretq_u16_u32(M1));
		U0 = vuzp2q_u16(vreinterpretq_u16_u32(W32), vreinterpretq_u16_u32(M1));
		M2 = vsha1su0q_u32(M2, M3, M0);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M1, K1); M2 = vsha1su1q_u32(M2, M1); W40 = M2; M3 = vsha1su0q_u32(M3, M0, M1);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M2, K2); M3 = vsha1su1q_u32(M3, M2);
		T1 = vuzp1q_u16(vreinterpretq_u16_u32(W40), vreinterpretq_u16_u32(M3));
		U1 = vuzp2q_u16(vreinterpretq_u16_u32(W40), vreinterpretq_u16_u32(M3));
		lo0 = vuzp1q_u8(vreinterpretq_u8_u16(T0), vreinterpretq_u8_u16(T1));
		hi0 = vuzp2q_u8(vreinterpretq_u8_u16(U0), vreinterpretq_u8_u16(U1));
		M0 = vsha1su0q_u32(M0, M1, M2);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M3, K2); M0 = vsha1su1q_u32(M0, M3); W48 = M0; M1 = vsha1su0q_u32(M1, M2, M3);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M0, K2); M1 = vsha1su1q_u32(M1, M0);
		T2 = vuzp1q_u16(vreinterpretq_u16_u32(W48), vreinterpretq_u16_u32(M1));
		U2 = vuzp2q_u16(vreinterpretq_u16_u32(W48), vreinterpretq_u16_u32(M1));
		M2 = vsha1su0q_u32(M2, M3, M0);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M1, K2); M2 = vsha1su1q_u32(M2, M1); W56 = M2; M3 = vsha1su0q_u32(M3, M0, M1);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M2, K2); M3 = vsha1su1q_u32(M3, M2);
		T3 = vuzp1q_u16(vreinterpretq_u16_u32(W56), vreinterpretq_u16_u32(M3));
		U3 = vuzp2q_u16(vreinterpretq_u16_u32(W56), vreinterpretq_u16_u32(M3));
		lo1 = vuzp1q_u8(vreinterpretq_u8_u16(T2), vreinterpretq_u8_u16(T3));
		hi1 = vuzp2q_u8(vreinterpretq_u8_u16(U2), vreinterpretq_u8_u16(U3));
		M0 = vsha1su0q_u32(M0, M1, M2);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M3, K3); M0 = vsha1su1q_u32(M0, M3);
		p_w64 = vgetq_lane_u32(M0, 0);
		M1 = vsha1su0q_u32(M1, M2, M3);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M0, K3); M1 = vsha1su1q_u32(M1, M0); M2 = vsha1su0q_u32(M2, M3, M0);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M1, K3); M2 = vsha1su1q_u32(M2, M1); M3 = vsha1su0q_u32(M3, M0, M1);

		p_hi40 = vgetq_lane_u32(vreinterpretq_u32_u8(hi0), 2);
		p0 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(hi0, vdupq_n_u8(1u << 5)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(hi1, vdupq_n_u8(1u << 5)), pow2));
		p1 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(lo0, vdupq_n_u8(1u << 4)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(lo1, vdupq_n_u8(1u << 4)), pow2));
		q0 = vpaddq_u8(p0, p1);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(M2, K3); M3 = vsha1su1q_u32(M3, M2);

		p2 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(lo0, vdupq_n_u8(1u << 6)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(lo1, vdupq_n_u8(1u << 6)), pow2));
		p3 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(lo0, vdupq_n_u8(1u << 1)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(lo1, vdupq_n_u8(1u << 1)), pow2));
		p_lo36 = vgetq_lane_u32(vreinterpretq_u32_u8(lo0), 1);
		p_lo60 = vgetq_lane_u32(vreinterpretq_u32_u8(lo1), 3);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(M3, K3);
		r = vreinterpretq_u32_u8(vpaddq_u8(q0, vpaddq_u8(p2, p3)));

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		Ev = vadd_u32(sha1dc_sha1h_v(ABCD), Ev_SAVE);
		ABCD = vaddq_u32(vsha1pq_u32(ABCD, E1, TMP1), ABCD_SAVE);

		r0 = vgetq_lane_u64(vreinterpretq_u64_u32(r), 0);
		r1 = vgetq_lane_u64(vreinterpretq_u64_u32(r), 1);
		p_b29 = ((uint32_t)r0 >> 1) | ((p_w64 << 2) & 0x80000000u);
		p_b4  = ((uint32_t)(r0 >> 32) >> 1);
		p_b6  = ((uint32_t)r1 >> 1) | ((p_w64 << 25) & 0x80000000u);
		p_b1  = ((uint32_t)(r1 >> 32) >> 1);
	}
	vst1q_u32(ihv_hist[1], ABCD);
	vst1_lane_u32(&ihv_hist[1][4], Ev, 0);
	slot = 0;

	/*
	 * Main pipelined loop: compress current block in hardware while running
	 * the previous block's scalar 4-plane + SWAR UBC filter across the idle
	 * integer slots of rounds 0..39. Data-dependency asm gates prevent the
	 * compiler from hoisting scalar filter ops ahead of sha1c or SLP-packing
	 * them onto NEON pipes.
	 */
	while (len >= 64) {
		uint32x4_t ABCD_SAVE = ABCD;
		uint32x2_t Ev_SAVE = Ev;
		uint32_t E0, E1, w64;
		uint32x4_t MSG0, MSG1, MSG2, MSG3, TMP0, TMP1;
		uint16x8_t T0, T1, T2, T3, U0, U1, U2, U3;
		uint32x4_t W32, W40, W48, W56, r;
		uint8x16_t lo0, lo1, hi0, hi1, p0, p1, p2, p3, q0;
		uint32_t nx_4_4_1, nx_4_4_2, x_4_29_2, x_4_29_3, x_4_29_4;
		uint32_t x_29_29_1, nx_29_29_2, nx_29_29_3, nx_29_29_7;
		uint32_t c3, c2, c5, k_I0, s_I0, k_I2, s_I2, k_II0, s_II0, k_II2, s_II2;
		uint32_t x_1_1_2, x_1_1_4, x_1_1_8, x_1_6_0, nx_1_6_1, x_6_1_1, x_6_6_2;
		uint32_t x27, k27, x05, k05, h30, fII2, kII2_hi;
		uint64_t r0, r1;

		MSG0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0)));
		MSG1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
		MSG2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
		MSG3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
		TMP0 = vaddq_u32(MSG0, K0);
		TMP1 = vaddq_u32(MSG1, K0);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0));
		ABCD = sha1dc_sha1c_v(ABCD, Ev, TMP0);
		TMP0 = vaddq_u32(MSG2, K0);
		MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);
		__asm__ volatile("" : "+w"(ABCD), "+w"(MSG0), "+r"(p_b29), "+r"(p_b4));

		nx_4_4_1   = ~(p_b4 ^ (p_b4 >> 1));
		nx_4_4_2   = ~(p_b4 ^ (p_b4 >> 2));
		x_4_29_2   = p_b4 ^ (p_b29 >> 2);
		x_4_29_3   = p_b4 ^ (p_b29 >> 3);
		x_4_29_4   = p_b4 ^ (p_b29 >> 4);
		x_29_29_1  = p_b29 ^ (p_b29 >> 1);
		nx_29_29_2 = ~(p_b29 ^ (p_b29 >> 2));
		nx_29_29_3 = ~(p_b29 ^ (p_b29 >> 3));
		nx_29_29_7 = ~(p_b29 ^ (p_b29 >> 7));
		__asm__("" : "+r"(nx_29_29_2), "+r"(nx_29_29_3), "+r"(nx_29_29_7));

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG3, K0); MSG0 = vsha1su1q_u32(MSG0, MSG3); MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);
		c3 = x_4_29_3 | (x_29_29_1 >> 3);
		c2 = x_4_29_3 | (x_29_29_1 >> 2);
		c5 = x_4_29_4 | (x_29_29_1 >> 5);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG0, K0); MSG1 = vsha1su1q_u32(MSG1, MSG0); MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);
		k_I0 = (x_4_29_3 >> 4) | (x_4_29_3 >> 6) | (x_4_29_3 >> 8) | (c3 >> 10);
		k_I0 |= (x_29_29_1 >> 6) & 0x3feu;
		k_I0 |= (nx_29_29_2 >> 11) & 0x7fu;
		k_I0 |= (nx_29_29_2 >> 9) & 0x1fcu;
		k_I0 |= (c3 | (nx_29_29_2 >> 7)) & 0x3f0u;
		k_I0 |= (c5 << 3) & 0x3e0u;

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG1, K1); MSG2 = vsha1su1q_u32(MSG2, MSG1); MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);
		__asm__ volatile("" : "+w"(ABCD), "+w"(MSG2), "+r"(p_b1), "+r"(p_b6), "+r"(p_lo60), "+r"(p_w64));

		x_1_1_2  = p_b1 ^ (p_b1 >> 2);
		x_1_1_4  = p_b1 ^ (p_b1 >> 4);
		x_1_1_8  = p_b1 ^ (p_b1 >> 8);
		x_1_6_0  = p_b1 ^ p_b6;
		nx_1_6_1 = ~(p_b1 ^ (p_b6 >> 1));
		x_6_1_1  = p_b6 ^ (p_b1 >> 1);
		x_6_6_2  = p_b6 ^ (p_b6 >> 2);
		x27 = (p_lo60 >> 10) ^ ((p_lo60 >> 23) | ((p_w64 << 9) & 0x10000u));
		k27 = (((~x27) & 0x00010101u) * 0x01020400u) >> 24;
		x05 = p_lo60 ^ ((p_lo60 >> 13) | ((p_w64 << 19) & 0x01000000u));
		k05 = (((~x05) & 0x01010101u) * 0x01020408u) >> 24;

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1cq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG2, K1); MSG3 = vsha1su1q_u32(MSG3, MSG2); MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);
		k_I0 |= (k05 << 2);
		k_I0 |= (nx_4_4_2 >> 4) & 0xfu;
		k_I0 |= (nx_1_6_1 >> 28) & 0x7u;
		k_I0 |= (nx_4_4_1 << 4) & 0x380u;
		k_I0 |= (nx_4_4_2 >> 6) & 0x3u;
		k_I0 |= x_4_29_4 & 0xcu;
		k_I0 |= (nx_29_29_3 >> 11) & 0x280u;
		k_I0 |= (nx_29_29_7 >> 7) & 0x100u;
		k_I0 |= (nx_29_29_7 >> 6) & 0x200u;
		s_I0 = (~k_I0) & 0x3ffu;

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG3, K1); MSG0 = vsha1su1q_u32(MSG0, MSG3); W32 = MSG0; MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);
		k_I2 = (x_6_1_1 >> 13) | (x_6_6_2 >> 7) | (x_6_6_2 >> 9) | (x_6_6_2 >> 11) | k27;
		k_I2 |= (nx_1_6_1 >> 2) & 0x37u;
		k_I2 |= (nx_1_6_1 >> 6) & 0x27u;
		k_I2 |= ((nx_1_6_1 << 1) | (x_6_1_1 >> 3)) & 0x38u;
		k_I2 |= ((~x_1_1_8) >> 6) & 0x18u;
		k_I2 |= ((~x_1_1_2) >> 2) & 0x8u;
		k_I2 |= (x_1_6_0 << 1) & 0x20u;
		s_I2 = (~k_I2) & 0x3fu;

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG0, K1); MSG1 = vsha1su1q_u32(MSG1, MSG0);
		T0 = vuzp1q_u16(vreinterpretq_u16_u32(W32), vreinterpretq_u16_u32(MSG1));
		U0 = vuzp2q_u16(vreinterpretq_u16_u32(W32), vreinterpretq_u16_u32(MSG1));
		MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);
		__asm__ volatile("" : "+w"(ABCD), "+r"(c2), "+r"(c3), "+r"(c5));

		k_II0 = (c2 >> 8) | (x_29_29_1 >> 11) | k05;
		k_II0 |= (c3 >> 3) & 0xffeu;
		k_II0 |= (c2 >> 14) & 0x3ffu;
		k_II0 |= c5 & 0xffcu;
		k_II0 |= (c3 >> 16) & 0xffu;

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG1, K1); MSG2 = vsha1su1q_u32(MSG2, MSG1); W40 = MSG2; MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);
		k_II0 |= (nx_29_29_3 >> 17) & 0x16au;
		k_II0 |= (nx_4_4_2 << 4) & 0xf80u;
		k_II0 |= ((x_4_29_3 << 4) | (x_4_29_4 >> 16)) & 0xf00u;
		k_II0 |= (nx_29_29_3 >> 16) & 0x94u;
		k_II0 |= (nx_4_4_2 << 6) & 0xe00u;
		k_II0 |= (x_4_29_3 << 6) & 0xc00u;
		k_II0 |= ((nx_1_6_1 >> 30) | (x_4_29_4 >> 3) | (nx_29_29_2 >> 17)) & 0x1u;
		k_II0 |= (x_4_29_2 >> 14) & 0x400u;
		k_II0 |= (x_29_29_1 << 4) & 0x800u;
		s_II0 = (~k_II0) & 0xfffu;

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG2, K2); MSG3 = vsha1su1q_u32(MSG3, MSG2);
		T1 = vuzp1q_u16(vreinterpretq_u16_u32(W40), vreinterpretq_u16_u32(MSG3));
		U1 = vuzp2q_u16(vreinterpretq_u16_u32(W40), vreinterpretq_u16_u32(MSG3));
		lo0 = vuzp1q_u8(vreinterpretq_u8_u16(T0), vreinterpretq_u8_u16(T1));
		hi0 = vuzp2q_u8(vreinterpretq_u8_u16(U0), vreinterpretq_u8_u16(U1));
		MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);
		__asm__ volatile("" : "+w"(ABCD), "+r"(p_lo36), "+r"(p_hi40), "+r"(x_1_1_4), "+r"(x_6_1_1));

		h30 = p_hi40 >> 14;
		fII2 = (((p_lo36 >> 13) ^ h30) | ~(p_lo36 ^ h30)) & 0x00010101u;
		kII2_hi = (fII2 * 0x08102000u) >> 24;
		k_II2 = ((~x_1_1_4) >> 14) | (nx_1_6_1 >> 3) | (x_6_1_1 >> 9) |
			(x_6_1_1 >> 17) | (x_6_6_2 >> 15) | (k27 & 1u) | kII2_hi;
		k_II2 |= (x_6_1_1 >> 4) & 0x38u;
		k_II2 |= (nx_1_6_1 >> 8) & 0x9u;
		k_II2 |= ((~x_1_1_2) >> 8) & 0x30u;
		s_II2 = (~k_II2) & 0x39u;

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG3, K2); MSG0 = vsha1su1q_u32(MSG0, MSG3); W48 = MSG0; MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG0, K2); MSG1 = vsha1su1q_u32(MSG1, MSG0);
		T2 = vuzp1q_u16(vreinterpretq_u16_u32(W48), vreinterpretq_u16_u32(MSG1));
		U2 = vuzp2q_u16(vreinterpretq_u16_u32(W48), vreinterpretq_u16_u32(MSG1));
		MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG1, K2); MSG2 = vsha1su1q_u32(MSG2, MSG1); W56 = MSG2; MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG2, K2); MSG3 = vsha1su1q_u32(MSG3, MSG2);
		T3 = vuzp1q_u16(vreinterpretq_u16_u32(W56), vreinterpretq_u16_u32(MSG3));
		U3 = vuzp2q_u16(vreinterpretq_u16_u32(W56), vreinterpretq_u16_u32(MSG3));
		lo1 = vuzp1q_u8(vreinterpretq_u8_u16(T2), vreinterpretq_u8_u16(T3));
		hi1 = vuzp2q_u8(vreinterpretq_u8_u16(U2), vreinterpretq_u8_u16(U3));
		MSG0 = vsha1su0q_u32(MSG0, MSG1, MSG2);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG3, K3); MSG0 = vsha1su1q_u32(MSG0, MSG3);
		w64 = vgetq_lane_u32(MSG0, 0);
		MSG1 = vsha1su0q_u32(MSG1, MSG2, MSG3);
		__asm__ volatile("" : "+w"(ABCD), "+w"(lo1), "+w"(hi1));

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1mq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG0, K3); MSG1 = vsha1su1q_u32(MSG1, MSG0); MSG2 = vsha1su0q_u32(MSG2, MSG3, MSG0);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG1, K3); MSG2 = vsha1su1q_u32(MSG2, MSG1); MSG3 = vsha1su0q_u32(MSG3, MSG0, MSG1);

		p_hi40 = vgetq_lane_u32(vreinterpretq_u32_u8(hi0), 2);
		p0 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(hi0, vdupq_n_u8(1u << 5)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(hi1, vdupq_n_u8(1u << 5)), pow2));
		p1 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(lo0, vdupq_n_u8(1u << 4)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(lo1, vdupq_n_u8(1u << 4)), pow2));
		q0 = vpaddq_u8(p0, p1);

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		TMP0 = vaddq_u32(MSG2, K3); MSG3 = vsha1su1q_u32(MSG3, MSG2);

		p2 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(lo0, vdupq_n_u8(1u << 6)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(lo1, vdupq_n_u8(1u << 6)), pow2));
		p3 = vpaddq_u8(vandq_u8(sha1dc_cmtst_u8(lo0, vdupq_n_u8(1u << 1)), pow2),
			       vandq_u8(sha1dc_cmtst_u8(lo1, vdupq_n_u8(1u << 1)), pow2));
		p_lo36 = vgetq_lane_u32(vreinterpretq_u32_u8(lo0), 1);
		p_lo60 = vgetq_lane_u32(vreinterpretq_u32_u8(lo1), 3);

		E0 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E1, TMP1);
		TMP1 = vaddq_u32(MSG3, K3);
		r = vreinterpretq_u32_u8(vpaddq_u8(q0, vpaddq_u8(p2, p3)));

		E1 = vsha1h_u32(vgetq_lane_u32(ABCD, 0)); ABCD = vsha1pq_u32(ABCD, E0, TMP0);
		Ev = vadd_u32(sha1dc_sha1h_v(ABCD), Ev_SAVE);
		ABCD = vaddq_u32(vsha1pq_u32(ABCD, E1, TMP1), ABCD_SAVE);

		r0 = vgetq_lane_u64(vreinterpretq_u64_u32(r), 0);
		r1 = vgetq_lane_u64(vreinterpretq_u64_u32(r), 1);
		p_b29 = ((uint32_t)r0 >> 1) | ((w64 << 2) & 0x80000000u);
		p_b4  = ((uint32_t)(r0 >> 32) >> 1);
		p_b6  = ((uint32_t)r1 >> 1) | ((w64 << 25) & 0x80000000u);
		p_b1  = ((uint32_t)(r1 >> 32) >> 1);
		p_w64 = w64;

		/* Keep round 68..79 schedule/packing ahead of the cold branch. */
		__asm__ volatile("" : "+w"(ABCD), "+w"(Ev), "+r"(p_b29), "+r"(s_I0));

		if (__builtin_expect((s_I0 | s_I2 | s_II0 | s_II2) != 0, 0))
			handle_cand_x8(&vq, ihv_hist[slot], ihv_hist[slot ^ 1],
				       prev_blk, s_I0, s_I2, s_II0, s_II2);

		vst1q_u32(ihv_hist[slot], ABCD);
		vst1_lane_u32(&ihv_hist[slot][4], Ev, 0);
		slot ^= 1;
		prev_blk = data;
		data += 64;
		len -= 64;
	}

	/* Epilogue: filter the last compressed block and flush any queued items. */
	{
		uint32_t s_I0, s_I2, s_II0, s_II2;

		if (ubc_bitplane_filter(p_b29, p_b4, p_b6, p_b1,
					p_lo60, p_lo36, p_hi40, p_w64,
					&s_I0, &s_I2, &s_II0, &s_II2))
			handle_cand_x8(&vq, ihv_hist[slot], ihv_hist[slot ^ 1],
				       prev_blk, s_I0, s_I2, s_II0, s_II2);
	}
	if (__builtin_expect((vq.n58 | vq.n65) != 0, 0))
		flush_verify_queue(&vq);

	vst1q_u32(ctx->ihv, ABCD);
	ctx->ihv[4] = vget_lane_u32(Ev, 0);
}

#if defined(__APPLE__)
#include <sys/sysctl.h>
static int sha1dc_detect_fast_level(void)
{
	int v = 0;
	size_t sz = sizeof(v);

	if (sysctlbyname("hw.optional.arm.FEAT_SHA1", &v, &sz, NULL, 0) != 0)
		return 0;
	return v ? 2 : 0;
}
#elif defined(__linux__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA1
#define HWCAP_SHA1 (1UL << 5)
#endif
static int sha1dc_detect_fast_level(void)
{
	return (getauxval(AT_HWCAP) & HWCAP_SHA1) ? 2 : 0;
}
#else
static int sha1dc_detect_fast_level(void)
{
	return 0;
}
#endif

static void sha1dc_fast_init(void) __attribute__((constructor));
static void sha1dc_fast_init(void)
{
	const char *s;

	if (getenv("SHA1DC_NO_FAST"))
		return;
	sha1dc_fast_level = sha1dc_detect_fast_level();
	/* SHA1DC_FAST_LEVEL can lower (never raise) the level, for A/B tests. */
	s = getenv("SHA1DC_FAST_LEVEL");
	if (s && s[0] >= '0' && s[0] <= '2' && !s[1] &&
	    s[0] - '0' < sha1dc_fast_level)
		sha1dc_fast_level = s[0] - '0';
}

#endif /* SHA1DC_FAST_ARM64 */
#endif /* __aarch64__ && __GNUC__ && !SHA1DC_NO_FAST_SHANI && little-endian */
