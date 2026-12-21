/*******************************************************************************
 * Copyright (C) 2022-2026 Simone Rubinacci
 * Copyright (C) 2022-2026 Olivier Delaneau
 *
 * MIT Licence
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 ******************************************************************************/

#ifndef _DIPLOTYPE_HMM_H
#define _DIPLOTYPE_HMM_H

#include <utils/otools.h>
#include <containers/conditioning_set.h>
#include <cstdint>
#include <cstring>
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#include <boost/align/aligned_allocator.hpp>

template <typename T>
using aligned_vector32 = std::vector<T, boost::alignment::aligned_allocator < T, 32 > >;

template <typename T>
using aligned_vector64 = std::vector<T, boost::alignment::aligned_allocator < T, 64 > >;

#define HAP_NUMBER 8

#define VAR_PEAK_HET 0
#define VAR_PEAK_HOM -1
#define VAR_FLAT_HET -2

#define ALLELE(hap , pos) ((hap) & (1<<(pos)))

inline
float horizontal_add (const __m256& a) //@simo: implemented horizontal add with instructions in the 4B minimum
{
    __m128 vlow = _mm256_castps256_ps128(a);
    __m128 vhigh = _mm256_extractf128_ps(a, 1); // high 128
   vlow = _mm_add_ps(vlow, vhigh);     // add the low 128
   __m128 shuf = _mm_movehdup_ps(vlow);        // broadcast elements 3,1 to 2,0
   __m128 sums = _mm_add_ps(vlow, shuf);
   shuf = _mm_movehl_ps(shuf, sums); // high half -> low half
   sums = _mm_add_ss(sums, shuf);
   return _mm_cvtss_f32(sums);
}

#if defined(__AVX512F__) && defined(__AVX512VL__)
static constexpr __mmask16 PHS_PAIR_MASK[4] = { 0x0000, 0x00FF, 0xFF00, 0xFFFF };

static inline __m512 phs_pair_bcast(const float * __restrict__ psk, const int k) {
	return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_broadcast_ss(&psk[k])),
	                          _mm256_broadcast_ss(&psk[k + 1]), 1);
}

static inline __m512 phs_load_bf16_16(const uint16_t * __restrict__ ptr) {
	const __m256i raw16 = _mm256_load_si256((const __m256i *)ptr);
	const __m512i ext32 = _mm512_cvtepu16_epi32(raw16);
	return _mm512_castsi512_ps(_mm512_slli_epi32(ext32, 16));
}

static inline __m256 phs_load_bf16_8(const uint16_t * __restrict__ ptr) {
	const __m128i raw8 = _mm_loadu_si128((const __m128i *)ptr);
	const __m256i ext32 = _mm256_cvtepu16_epi32(raw8);
	return _mm256_castsi256_ps(_mm256_slli_epi32(ext32, 16));
}

static inline __m256 phs_reduce_sum4(const __m512& s0, const __m512& s1, const __m512& s2, const __m512& s3) {
	const __m512 s = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
	return _mm256_add_ps(_mm512_castps512_ps256(s), _mm512_extractf32x8_ps(s, 1));
}
#else
static inline __m256 phs_load_bf16_8(const uint16_t * __restrict__ ptr) {
	const __m128i raw8 = _mm_loadu_si128((const __m128i *)ptr);
	const __m256i ext32 = _mm256_cvtepu16_epi32(raw8);
	return _mm256_castsi256_ps(_mm256_slli_epi32(ext32, 16));
}
#endif

class phasing_hmm {
private:

	conditioning_set * C;

	//EXTERNAL DATA
	std::vector < signed char > VAR_TYP;
	std::vector < bool > VAR_ALT;
	std::vector < int > VAR_ABS;
	std::vector < int > VAR_REL;
	std::vector < float > VAR_YT;

	//COORDINATES & CONSTANTS
	unsigned int n_segs;
	unsigned int n_miss;
	unsigned int pad_states;
	bool use_nt_store;

	//SEGMENTATION
	std::vector < int > segments;

	//CURSORS
	int curr_idx_locus;
	int curr_abs_locus;
	int curr_rel_locus;
	int curr_segment_index;
	int curr_segment_locus;
	int curr_missing_locus;

	//DYNAMIC ARRAYS (P8/P10: 64B-aligned prob; bfloat16 storage for phasingProb/imputeProb)
	float probSumT;
	double lazy_alpha;
	aligned_vector32 < float > lazy_beta;
	bool lazy_active;
	aligned_vector64 < float > prob;
	aligned_vector64 < float > probSumK;
	aligned_vector32 < float > probSumH;

	aligned_vector64 < uint16_t > phasingProb;
	aligned_vector32 < float > phasingProbSum;
	std::vector < float > phasingProbSumSum;

	aligned_vector64 < uint16_t > imputeProb;
	aligned_vector32 < float > imputeProbSum;
	std::vector < float > imputeProbSumSum;
	aligned_vector32 < float > imputeProbOf1s;
	std::vector < int > dip_sampled;

	//STATIC ARRAYS
	std::vector < float > DProbs;
	std::vector<aligned_vector32<float> > EMIT0;
	std::vector<aligned_vector32<float> > EMIT1;
	aligned_vector32 < float > HProbs;
	float sumHProbs, sumDProbs;
	float nt, yt;

	//INLINED ROUTINES
	void reset_lazy();
	void materialize_lazy();
	void materialize_and_resum();
	void store_prob_bf16(uint16_t * __restrict__ dst);

	void INIT_PEAK_HET(int);
	void INIT_PEAK_HOM(bool);
	void INIT_FLAT_HET();

	void RUN_PEAK_HET(int);
	void RUN_PEAK_HOM(bool);
	void RUN_FLAT_HET();

	void COLLAPSE_PEAK_HET(int);
	void COLLAPSE_PEAK_HOM(bool);
	void COLLAPSE_FLAT_HET();

	void SUMK();
	bool TRANS_HAP();
	bool SAMPLE_DIP(fast_local_rng * local_rng);
	void IMPUTE_FLAT_HET();

public:
	//CONSTRUCTOR/DESTRUCTOR
	phasing_hmm(conditioning_set * C);
	~phasing_hmm();

	void reallocate(const std::vector < bool > &, const std::vector < bool > &, std::vector < bool > &);
	void forward(fast_local_rng * local_rng = nullptr);
	void backward();
	void rephaseHaplotypes(std::vector < bool > &, std::vector < bool > &, std::vector < bool > &, fast_local_rng * local_rng = nullptr);
};

inline
void phasing_hmm::reset_lazy()
{
	lazy_alpha = 1.0;
	_mm256_store_ps(&lazy_beta[0], _mm256_setzero_ps());
	lazy_active = false;
}

inline
void phasing_hmm::materialize_lazy()
{
	if (!lazy_active) return;
	float * __restrict__ p = prob.data();
	const int n_states = (int)C->n_states;
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 a512 = _mm512_set1_ps((float)lazy_alpha);
	const __m512 b512 = _mm512_broadcast_f32x8(_mm256_load_ps(&lazy_beta[0]));
	const int n_full = (n_states / 8) * 8;
	for (; k < n_full; k += 8, i += 8 * HAP_NUMBER) {
		_mm512_store_ps(&p[i +  0], _mm512_fmadd_ps(_mm512_load_ps(&p[i +  0]), a512, b512));
		_mm512_store_ps(&p[i + 16], _mm512_fmadd_ps(_mm512_load_ps(&p[i + 16]), a512, b512));
		_mm512_store_ps(&p[i + 32], _mm512_fmadd_ps(_mm512_load_ps(&p[i + 32]), a512, b512));
		_mm512_store_ps(&p[i + 48], _mm512_fmadd_ps(_mm512_load_ps(&p[i + 48]), a512, b512));
	}
#endif
	const __m256 a256 = _mm256_set1_ps((float)lazy_alpha);
	const __m256 b256 = _mm256_load_ps(&lazy_beta[0]);
	for (; k < n_states; ++k, i += HAP_NUMBER) {
		_mm256_store_ps(&p[i], _mm256_fmadd_ps(_mm256_load_ps(&p[i]), a256, b256));
	}
	reset_lazy();
}

inline
void phasing_hmm::materialize_and_resum()
{
	float * __restrict__ p = prob.data();
	const int n_states = (int)C->n_states;
	__m256 _sum = _mm256_setzero_ps();
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 a512 = _mm512_set1_ps((float)lazy_alpha);
	const __m512 b512 = _mm512_broadcast_f32x8(_mm256_load_ps(&lazy_beta[0]));
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	const int n_full = (n_states / 8) * 8;
	for (; k < n_full; k += 8, i += 8 * HAP_NUMBER) {
		const __m512 c0 = _mm512_fmadd_ps(_mm512_load_ps(&p[i +  0]), a512, b512);
		const __m512 c1 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 16]), a512, b512);
		const __m512 c2 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 32]), a512, b512);
		const __m512 c3 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 48]), a512, b512);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#endif
	const __m256 a256 = _mm256_set1_ps((float)lazy_alpha);
	const __m256 b256 = _mm256_load_ps(&lazy_beta[0]);
	for (; k < n_states; ++k, i += HAP_NUMBER) {
		const __m256 c = _mm256_fmadd_ps(_mm256_load_ps(&p[i]), a256, b256);
		_mm256_store_ps(&p[i], c);
		_sum = _mm256_add_ps(_sum, c);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
	reset_lazy();
}

inline
void phasing_hmm::store_prob_bf16(uint16_t * __restrict__ dst)
{
	if (lazy_active) materialize_lazy();
	const float * __restrict__ src = prob.data();
	const size_t n_floats = (size_t)pad_states * HAP_NUMBER; // always a multiple of 32 floats = 64B bf16
	size_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
	if (use_nt_store) {
		for (; i < n_floats; i += 32) {
			const __m512 v0 = _mm512_load_ps(&src[i]);
			const __m512 v1 = _mm512_load_ps(&src[i + 16]);
			const __m512bh bf = _mm512_cvtne2ps_pbh(v1, v0);
			_mm512_stream_si512((__m512i *)(dst + i), (__m512i)bf);
		}
	} else {
		for (; i < n_floats; i += 32) {
			const __m512 v0 = _mm512_load_ps(&src[i]);
			const __m512 v1 = _mm512_load_ps(&src[i + 16]);
			const __m512bh bf = _mm512_cvtne2ps_pbh(v1, v0);
			_mm512_store_si512((__m512i *)(dst + i), (__m512i)bf);
		}
	}
#else
	for (; i < n_floats; ++i) {
		uint32_t u;
		std::memcpy(&u, &src[i], 4);
		// Round-to-nearest-even to bfloat16
		const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
		dst[i] = (uint16_t)((u + rounding_bias) >> 16);
	}
#endif
}

inline
void phasing_hmm::INIT_PEAK_HET(int curr_het)
{
	reset_lazy();
	const __m256 e0 = _mm256_load_ps(&EMIT0[curr_het][0]);
	const __m256 e1 = _mm256_load_ps(&EMIT1[curr_het][0]);
	__m256 _sum = _mm256_setzero_ps();
	const unsigned int n_states = C->n_states;
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	float * __restrict__ p = prob.data();
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 e00 = _mm512_broadcast_f32x8(e0);
	const __m512 e11 = _mm512_broadcast_f32x8(e1);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		const __m512 c0 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[byte & 3], e11);
		const __m512 c1 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[(byte >> 2) & 3], e11);
		const __m512 c2 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[(byte >> 4) & 3], e11);
		const __m512 c3 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[byte >> 6], e11);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		for (int b = 0 ; b < 8 ; ++b) {
			const __m256 em = ((byte >> b) & 1) ? e1 : e0;
			_sum = _mm256_add_ps(_sum, em);
			_mm256_store_ps(&p[i + b * HAP_NUMBER], em);
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER)
	{
		const __m256 em = C->Hvar.getLsb(curr_rel_locus, k) ? e1 : e0;
		_sum = _mm256_add_ps(_sum, em);
		_mm256_store_ps(&p[i], em);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::INIT_PEAK_HOM(bool ag)
{
	reset_lazy();
	const __m256 e_match = _mm256_set1_ps(1.0f);
	const __m256 e_mism = _mm256_set1_ps(C->ed_phs/C->ee_phs);
	__m256 _sum = _mm256_setzero_ps();
	const unsigned int n_states = C->n_states;
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	float * __restrict__ p = prob.data();
	const unsigned char xor_mask = ag ? 0xFF : 0x00;
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 em0 = _mm512_set1_ps(1.0f);
	const __m512 em1 = _mm512_set1_ps(C->ed_phs / C->ee_phs);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char mism = hrow[k >> 3] ^ xor_mask;
		const __m512 c0 = _mm512_mask_mov_ps(em0, PHS_PAIR_MASK[mism & 3], em1);
		const __m512 c1 = _mm512_mask_mov_ps(em0, PHS_PAIR_MASK[(mism >> 2) & 3], em1);
		const __m512 c2 = _mm512_mask_mov_ps(em0, PHS_PAIR_MASK[(mism >> 4) & 3], em1);
		const __m512 c3 = _mm512_mask_mov_ps(em0, PHS_PAIR_MASK[mism >> 6], em1);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char mism = hrow[k >> 3] ^ xor_mask;
		for (int b = 0 ; b < 8 ; ++b) {
			const __m256 em = ((mism >> b) & 1) ? e_mism : e_match;
			_sum = _mm256_add_ps(_sum, em);
			_mm256_store_ps(&p[i + b * HAP_NUMBER], em);
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER)
	{
		const __m256 em = (C->Hvar.getLsb(curr_rel_locus, k) != ag) ? e_mism : e_match;
		_sum = _mm256_add_ps(_sum, em);
		_mm256_store_ps(&p[i], em);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::INIT_FLAT_HET() {
	reset_lazy();
	fill(prob.begin(), prob.begin() + (size_t)C->n_states * HAP_NUMBER, 1.0f/(HAP_NUMBER * C->n_states));
	fill(probSumH.begin(), probSumH.end(), 1.0f/HAP_NUMBER);
	probSumT = 1.0f;
}

inline
void phasing_hmm::RUN_PEAK_HET(int curr_het)
{
	const float invT = 1.0f / probSumT;
	const float step_nt = nt * invT;
	const __m256 _step_tFreq = _mm256_mul_ps(_mm256_load_ps(&probSumH[0]), _mm256_set1_ps(yt * invT / C->n_states));
	const float eff_nt = lazy_active ? (float)(lazy_alpha * (double)step_nt) : step_nt;
	const __m256 _tFreq = lazy_active ? _mm256_fmadd_ps(_mm256_load_ps(&lazy_beta[0]), _mm256_set1_ps(step_nt), _step_tFreq) : _step_tFreq;
	const __m256 _nt = _mm256_set1_ps(eff_nt);
	if (lazy_active) reset_lazy();
	const __m256 e0 = _mm256_load_ps(&EMIT0[curr_het][0]);
	const __m256 e1 = _mm256_load_ps(&EMIT1[curr_het][0]);
	__m256 _sum = _mm256_setzero_ps();
	const unsigned int n_states = C->n_states;
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	float * __restrict__ p = prob.data();
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 _tFreq512 = _mm512_broadcast_f32x8(_tFreq);
	const __m512 _nt512 = _mm512_set1_ps(eff_nt);
	const __m512 e00 = _mm512_broadcast_f32x8(e0);
	const __m512 e11 = _mm512_broadcast_f32x8(e1);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		const __m512 em0 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[byte & 3], e11);
		const __m512 em1 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[(byte >> 2) & 3], e11);
		const __m512 em2 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[(byte >> 4) & 3], e11);
		const __m512 em3 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[byte >> 6], e11);
		const __m512 c0 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&p[i +  0]), _nt512, _tFreq512), em0);
		const __m512 c1 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&p[i + 16]), _nt512, _tFreq512), em1);
		const __m512 c2 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&p[i + 32]), _nt512, _tFreq512), em2);
		const __m512 c3 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&p[i + 48]), _nt512, _tFreq512), em3);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		for (int b = 0 ; b < 8 ; ++b) {
			const __m256 em = ((byte >> b) & 1) ? e1 : e0;
			const __m256 _prob_curr = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_load_ps(&p[i + b * HAP_NUMBER]), _nt, _tFreq), em);
			_sum = _mm256_add_ps(_sum, _prob_curr);
			_mm256_store_ps(&p[i + b * HAP_NUMBER], _prob_curr);
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER)
	{
		const __m256 em = C->Hvar.getLsb(curr_rel_locus, k) ? e1 : e0;
		const __m256 _prob_curr = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_load_ps(&p[i]), _nt, _tFreq), em);
		_sum = _mm256_add_ps(_sum, _prob_curr);
		_mm256_store_ps(&p[i], _prob_curr);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::RUN_PEAK_HOM(bool ag)
{
	const unsigned int n_states = C->n_states;
	const float invT = 1.0f / probSumT;
	const float step_nt = nt * invT;
	const __m256 cur_sumH = _mm256_load_ps(&probSumH[0]);
	const __m256 _step_tFreq = _mm256_mul_ps(cur_sumH, _mm256_set1_ps(yt * invT / n_states));
	const double alpha_new = lazy_active ? (lazy_alpha * (double)step_nt) : (double)step_nt;
	const __m256 beta_new = lazy_active
		? _mm256_fmadd_ps(_mm256_load_ps(&lazy_beta[0]), _mm256_set1_ps(step_nt), _step_tFreq)
		: _step_tFreq;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	float * __restrict__ p = prob.data();

	// P7 Sparse-Mismatch Lazy Affine Fast Path:
	// At ~75-85% of homozygous sites (rare & low-MAF variants), <=6.25% of states mismatch ag.
	// Representing prob[k] = alpha * raw[k] + beta updates all K matching states in O(1) and
	// touches only the M mismatched states via ctzll (exact HMM algebra with precision guards).
	const float beta_limit = 0.02f / (HAP_NUMBER * n_states);
	const bool params_ok = (alpha_new > 1e-5 && alpha_new < 1e5 &&
		(_mm256_movemask_ps(_mm256_cmp_ps(beta_new, _mm256_set1_ps(beta_limit), _CMP_GT_OQ)) == 0));

	if (params_ok) {
		// P7/P8: sparse ctzll path up to 25% of states (500/2000 = 16 KB << 48 KB L1d vs 64 KB full scan)
		const unsigned int sparse_limit = std::max(16u, n_states >> 2);
		const uint64_t xor64 = ag ? ~0ULL : 0ULL;
		const unsigned int n_qwords = n_states >> 6;
		const unsigned int rem_bits = n_states & 63u;
		const uint64_t tail_mask = rem_bits ? ((1ULL << rem_bits) - 1ULL) : 0ULL;
		unsigned int n_mism = 0;
		unsigned int q = 0;
		for (; q + 4u <= n_qwords; q += 4u) {
			uint64_t w0, w1, w2, w3;
			std::memcpy(&w0, hrow + ((size_t)q << 3), 8);
			std::memcpy(&w1, hrow + ((size_t)(q + 1u) << 3), 8);
			std::memcpy(&w2, hrow + ((size_t)(q + 2u) << 3), 8);
			std::memcpy(&w3, hrow + ((size_t)(q + 3u) << 3), 8);
			n_mism += (unsigned int)(__builtin_popcountll(w0 ^ xor64)
			                       + __builtin_popcountll(w1 ^ xor64)
			                       + __builtin_popcountll(w2 ^ xor64)
			                       + __builtin_popcountll(w3 ^ xor64));
			if (n_mism > sparse_limit) break;
		}
		if (n_mism <= sparse_limit) {
			for (; q < n_qwords; ++q) {
				uint64_t w;
				std::memcpy(&w, hrow + ((size_t)q << 3), 8);
				n_mism += (unsigned int)__builtin_popcountll(w ^ xor64);
				if (n_mism > sparse_limit) break;
			}
		}
		if (n_mism <= sparse_limit && rem_bits) {
			uint64_t w = 0ULL;
			std::memcpy(&w, hrow + (n_qwords << 3), (rem_bits + 7u) >> 3);
			n_mism += (unsigned int)__builtin_popcountll((w ^ xor64) & tail_mask);
		}
		if (n_mism <= sparse_limit) {
			lazy_alpha = alpha_new;
			_mm256_store_ps(&lazy_beta[0], beta_new);
			lazy_active = true;
			const __m256 sumH_new = _mm256_mul_ps(cur_sumH, _mm256_set1_ps(invT));
			if (n_mism == 0) {
				_mm256_store_ps(&probSumH[0], sumH_new);
				probSumT = horizontal_add(sumH_new);
				return;
			}
			const float m_val = C->ed_phs / C->ee_phs;
			const float m_minus_1 = m_val - 1.0f;
			const __m256 _m = _mm256_set1_ps(m_val);
			const __m256 _mm1 = _mm256_set1_ps(m_minus_1);
			const __m256 _a = _mm256_set1_ps((float)alpha_new);
			const __m256 _delta_raw = _mm256_mul_ps(_mm256_set1_ps((float)((double)m_minus_1 / alpha_new)), beta_new);
			__m256 _delta_sum = _mm256_setzero_ps();
			for (unsigned int q = 0; q < n_qwords; ++q) {
				uint64_t w;
				std::memcpy(&w, hrow + (q << 3), 8);
				w ^= xor64;
				const unsigned int base_k = q << 6;
				while (w) {
					const unsigned int k_idx = base_k + (unsigned int)__builtin_ctzll(w);
					float * pk = &p[(size_t)k_idx * HAP_NUMBER];
					const __m256 r = _mm256_load_ps(pk);
					const __m256 v = _mm256_fmadd_ps(r, _a, beta_new);
					_mm256_store_ps(pk, _mm256_fmadd_ps(r, _m, _delta_raw));
					_delta_sum = _mm256_fmadd_ps(v, _mm1, _delta_sum);
					w &= (w - 1ULL);
				}
			}
			if (rem_bits) {
				uint64_t w = 0ULL;
				std::memcpy(&w, hrow + (n_qwords << 3), (rem_bits + 7u) >> 3);
				w = (w ^ xor64) & tail_mask;
				const unsigned int base_k = n_qwords << 6;
				while (w) {
					const unsigned int k_idx = base_k + (unsigned int)__builtin_ctzll(w);
					float * pk = &p[(size_t)k_idx * HAP_NUMBER];
					const __m256 r = _mm256_load_ps(pk);
					const __m256 v = _mm256_fmadd_ps(r, _a, beta_new);
					_mm256_store_ps(pk, _mm256_fmadd_ps(r, _m, _delta_raw));
					_delta_sum = _mm256_fmadd_ps(v, _mm1, _delta_sum);
					w &= (w - 1ULL);
				}
			}
			const __m256 final_sumH = _mm256_add_ps(sumH_new, _delta_sum);
			// Guard against catastrophic cancellation when mismatched states carried >95% of mass
			if (_mm256_movemask_ps(_mm256_cmp_ps(final_sumH, _mm256_mul_ps(sumH_new, _mm256_set1_ps(0.05f)), _CMP_LT_OQ)) != 0) {
				materialize_and_resum();
				return;
			}
			_mm256_store_ps(&probSumH[0], final_sumH);
			probSumT = horizontal_add(final_sumH);
			return;
		}
	}

	// Dense 512-bit fused path (fuses pending lazy_alpha/lazy_beta directly with zero extra pass)
	const float eff_nt = (float)alpha_new;
	const __m256 _tFreq = beta_new;
	const __m256 _nt = _mm256_set1_ps(eff_nt);
	if (lazy_active) reset_lazy();
	const __m256 _mism = _mm256_set1_ps(C->ed_phs/C->ee_phs);
	__m256 _sum = _mm256_setzero_ps();
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char xor_mask = ag ? 0xFF : 0x00;
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 _tFreq512 = _mm512_broadcast_f32x8(_tFreq);
	const __m512 _nt512 = _mm512_set1_ps(eff_nt);
	const __m512 _mism512 = _mm512_set1_ps(C->ed_phs / C->ee_phs);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char mism = hrow[k >> 3] ^ xor_mask;
		__m512 c0 = _mm512_fmadd_ps(_mm512_load_ps(&p[i +  0]), _nt512, _tFreq512);
		__m512 c1 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 16]), _nt512, _tFreq512);
		__m512 c2 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 32]), _nt512, _tFreq512);
		__m512 c3 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 48]), _nt512, _tFreq512);
		if (mism != 0) {
			c0 = _mm512_mask_mul_ps(c0, PHS_PAIR_MASK[mism & 3], c0, _mism512);
			c1 = _mm512_mask_mul_ps(c1, PHS_PAIR_MASK[(mism >> 2) & 3], c1, _mism512);
			c2 = _mm512_mask_mul_ps(c2, PHS_PAIR_MASK[(mism >> 4) & 3], c2, _mism512);
			c3 = _mm512_mask_mul_ps(c3, PHS_PAIR_MASK[mism >> 6], c3, _mism512);
		}
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char mism = hrow[k >> 3] ^ xor_mask;
		if (mism == 0) {
			for (int b = 0 ; b < 8 ; ++b) {
				const __m256 c = _mm256_fmadd_ps(_mm256_load_ps(&p[i + b * HAP_NUMBER]), _nt, _tFreq);
				_mm256_store_ps(&p[i + b * HAP_NUMBER], c);
				_sum = _mm256_add_ps(_sum, c);
			}
		} else {
			for (int b = 0 ; b < 8 ; ++b) {
				__m256 _prob_curr = _mm256_fmadd_ps(_mm256_load_ps(&p[i + b * HAP_NUMBER]), _nt, _tFreq);
				if ((mism >> b) & 1) _prob_curr = _mm256_mul_ps(_prob_curr, _mism);
				_sum = _mm256_add_ps(_sum, _prob_curr);
				_mm256_store_ps(&p[i + b * HAP_NUMBER], _prob_curr);
			}
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER)
	{
		const bool ah = C->Hvar.getLsb(curr_rel_locus, k);
		__m256 _prob_curr = _mm256_fmadd_ps(_mm256_load_ps(&p[i]), _nt, _tFreq);
		if (ag != ah) _prob_curr = _mm256_mul_ps(_prob_curr, _mism);
		_sum = _mm256_add_ps(_sum, _prob_curr);
		_mm256_store_ps(&p[i], _prob_curr);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::RUN_FLAT_HET()
{
	const float invT = 1.0f / probSumT;
	const float step_nt = nt * invT;
	const __m256 _step_tFreq = _mm256_mul_ps(_mm256_load_ps(&probSumH[0]), _mm256_set1_ps(yt * invT / C->n_states));
	const float eff_nt = lazy_active ? (float)(lazy_alpha * (double)step_nt) : step_nt;
	const __m256 _tFreq = lazy_active ? _mm256_fmadd_ps(_mm256_load_ps(&lazy_beta[0]), _mm256_set1_ps(step_nt), _step_tFreq) : _step_tFreq;
	const __m256 _nt = _mm256_set1_ps(eff_nt);
	if (lazy_active) reset_lazy();
	__m256 _sum = _mm256_setzero_ps();
	float * __restrict__ p = prob.data();
	const int n_states = (int)C->n_states;
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const int n_states_full = (n_states / 8) * 8;
	const __m512 _tFreq512 = _mm512_broadcast_f32x8(_tFreq);
	const __m512 _nt512 = _mm512_set1_ps(eff_nt);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for (; k < n_states_full; k += 8, i += 8 * HAP_NUMBER)
	{
		const __m512 c0 = _mm512_fmadd_ps(_mm512_load_ps(&p[i +  0]), _nt512, _tFreq512);
		const __m512 c1 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 16]), _nt512, _tFreq512);
		const __m512 c2 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 32]), _nt512, _tFreq512);
		const __m512 c3 = _mm512_fmadd_ps(_mm512_load_ps(&p[i + 48]), _nt512, _tFreq512);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#endif
	for (; k < n_states; ++k, i += HAP_NUMBER)
	{
		const __m256 _prob_curr = _mm256_fmadd_ps(_mm256_load_ps(&p[i]), _nt, _tFreq);
		_sum = _mm256_add_ps(_sum, _prob_curr);
		_mm256_store_ps(&p[i], _prob_curr);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::COLLAPSE_PEAK_HET(int curr_het)
{
	reset_lazy();
	const __m256 _tFreq = _mm256_mul_ps(_mm256_load_ps(&probSumH[0]), _mm256_set1_ps(yt / (C->n_states * probSumT)));
	const __m256 _nt = _mm256_set1_ps(nt / probSumT);
	const __m256 e0 = _mm256_load_ps(&EMIT0[curr_het][0]);
	const __m256 e1 = _mm256_load_ps(&EMIT1[curr_het][0]);
	__m256 _sum = _mm256_setzero_ps();
	const unsigned int n_states = C->n_states;
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	const float * __restrict__ psk = probSumK.data();
	float * __restrict__ p = prob.data();
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 _tFreq512 = _mm512_broadcast_f32x8(_tFreq);
	const __m512 _nt512 = _mm512_set1_ps(nt / probSumT);
	const __m512 e00 = _mm512_broadcast_f32x8(e0);
	const __m512 e11 = _mm512_broadcast_f32x8(e1);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		const __m512 em0 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[byte & 3], e11);
		const __m512 em1 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[(byte >> 2) & 3], e11);
		const __m512 em2 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[(byte >> 4) & 3], e11);
		const __m512 em3 = _mm512_mask_mov_ps(e00, PHS_PAIR_MASK[byte >> 6], e11);
		const __m512 c0 = _mm512_mul_ps(_mm512_fmadd_ps(phs_pair_bcast(psk, k + 0), _nt512, _tFreq512), em0);
		const __m512 c1 = _mm512_mul_ps(_mm512_fmadd_ps(phs_pair_bcast(psk, k + 2), _nt512, _tFreq512), em1);
		const __m512 c2 = _mm512_mul_ps(_mm512_fmadd_ps(phs_pair_bcast(psk, k + 4), _nt512, _tFreq512), em2);
		const __m512 c3 = _mm512_mul_ps(_mm512_fmadd_ps(phs_pair_bcast(psk, k + 6), _nt512, _tFreq512), em3);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		for (int b = 0 ; b < 8 ; ++b) {
			const __m256 em = ((byte >> b) & 1) ? e1 : e0;
			const __m256 _prob_curr = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_set1_ps(psk[k + b]), _nt, _tFreq), em);
			_sum = _mm256_add_ps(_sum, _prob_curr);
			_mm256_store_ps(&p[i + b * HAP_NUMBER], _prob_curr);
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER)
	{
		const __m256 em = C->Hvar.getLsb(curr_rel_locus, k) ? e1 : e0;
		const __m256 _prob_curr = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_set1_ps(psk[k]), _nt, _tFreq), em);
		_sum = _mm256_add_ps(_sum, _prob_curr);
		_mm256_store_ps(&p[i], _prob_curr);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::COLLAPSE_PEAK_HOM(bool ag)
{
	reset_lazy();
	const __m256 _tFreq = _mm256_mul_ps(_mm256_load_ps(&probSumH[0]), _mm256_set1_ps(yt / (C->n_states * probSumT)));
	const __m256 _nt = _mm256_set1_ps(nt / probSumT);
	__m256 _sum = _mm256_setzero_ps();
	const __m256 _mism = _mm256_set1_ps(C->ed_phs/C->ee_phs);
	const unsigned int n_states = C->n_states;
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	const float * __restrict__ psk = probSumK.data();
	float * __restrict__ p = prob.data();
	const unsigned char xor_mask = ag ? 0xFF : 0x00;
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 _tFreq512 = _mm512_broadcast_f32x8(_tFreq);
	const __m512 _nt512 = _mm512_set1_ps(nt / probSumT);
	const __m512 _mism512 = _mm512_set1_ps(C->ed_phs / C->ee_phs);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char mism = hrow[k >> 3] ^ xor_mask;
		__m512 c0 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 0), _nt512, _tFreq512);
		__m512 c1 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 2), _nt512, _tFreq512);
		__m512 c2 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 4), _nt512, _tFreq512);
		__m512 c3 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 6), _nt512, _tFreq512);
		if (mism != 0) {
			c0 = _mm512_mask_mul_ps(c0, PHS_PAIR_MASK[mism & 3], c0, _mism512);
			c1 = _mm512_mask_mul_ps(c1, PHS_PAIR_MASK[(mism >> 2) & 3], c1, _mism512);
			c2 = _mm512_mask_mul_ps(c2, PHS_PAIR_MASK[(mism >> 4) & 3], c2, _mism512);
			c3 = _mm512_mask_mul_ps(c3, PHS_PAIR_MASK[mism >> 6], c3, _mism512);
		}
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char mism = hrow[k >> 3] ^ xor_mask;
		for (int b = 0 ; b < 8 ; ++b) {
			__m256 _prob_curr = _mm256_fmadd_ps(_mm256_set1_ps(psk[k + b]), _nt, _tFreq);
			if ((mism >> b) & 1) _prob_curr = _mm256_mul_ps(_prob_curr, _mism);
			_sum = _mm256_add_ps(_sum, _prob_curr);
			_mm256_store_ps(&p[i + b * HAP_NUMBER], _prob_curr);
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER)
	{
		const bool ah = C->Hvar.getLsb(curr_rel_locus, k);
		__m256 _prob_curr = _mm256_fmadd_ps(_mm256_set1_ps(psk[k]), _nt, _tFreq);
		if (ag != ah) _prob_curr = _mm256_mul_ps(_prob_curr, _mism);
		_sum = _mm256_add_ps(_sum, _prob_curr);
		_mm256_store_ps(&p[i], _prob_curr);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::COLLAPSE_FLAT_HET ()
{
	reset_lazy();
	const __m256 _tFreq = _mm256_mul_ps(_mm256_load_ps(&probSumH[0]), _mm256_set1_ps(yt / (C->n_states * probSumT)));
	const __m256 _nt = _mm256_set1_ps(nt / probSumT);
	__m256 _sum = _mm256_setzero_ps();
	const float * __restrict__ psk = probSumK.data();
	float * __restrict__ p = prob.data();
	const int n_states = (int)C->n_states;
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const int n_states_full = (n_states / 8) * 8;
	const __m512 _tFreq512 = _mm512_broadcast_f32x8(_tFreq);
	const __m512 _nt512 = _mm512_set1_ps(nt / probSumT);
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	__m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
	for (; k < n_states_full; k += 8, i += 8 * HAP_NUMBER)
	{
		const __m512 c0 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 0), _nt512, _tFreq512);
		const __m512 c1 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 2), _nt512, _tFreq512);
		const __m512 c2 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 4), _nt512, _tFreq512);
		const __m512 c3 = _mm512_fmadd_ps(phs_pair_bcast(psk, k + 6), _nt512, _tFreq512);
		_mm512_store_ps(&p[i +  0], c0);
		_mm512_store_ps(&p[i + 16], c1);
		_mm512_store_ps(&p[i + 32], c2);
		_mm512_store_ps(&p[i + 48], c3);
		s0 = _mm512_add_ps(s0, c0);
		s1 = _mm512_add_ps(s1, c1);
		s2 = _mm512_add_ps(s2, c2);
		s3 = _mm512_add_ps(s3, c3);
	}
	_sum = phs_reduce_sum4(s0, s1, s2, s3);
#endif
	for (; k < n_states; ++k, i += HAP_NUMBER)
	{
		const __m256 _prob_curr = _mm256_fmadd_ps(_mm256_set1_ps(psk[k]), _nt, _tFreq);
		_sum = _mm256_add_ps(_sum, _prob_curr);
		_mm256_store_ps(&p[i], _prob_curr);
	}
	_mm256_store_ps(&probSumH[0], _sum);
	probSumT = horizontal_add(_sum);
}

inline
void phasing_hmm::SUMK() {
	if (lazy_active) materialize_lazy();
	const float * __restrict__ p = prob.data();
	float * __restrict__ psk = probSumK.data();
	const int n_states = (int)C->n_states;
	for(int k = 0, i = 0 ; k != n_states ; ++k, i += HAP_NUMBER)
		psk[k] = horizontal_add(_mm256_load_ps(&p[i]));
}

inline
bool phasing_hmm::TRANS_HAP()
{
	if (lazy_active) materialize_lazy();
	// P8 + P9: single-pass 512-bit AVX-512 over 2 states/iter reading bfloat16 phasingProb
	// (2x less DRAM bandwidth + fused fmadd accumulation across 8 independent ZMM registers).
	const size_t stride = (size_t)pad_states * HAP_NUMBER;
	sumHProbs = 0.0f;
	yt = VAR_YT[curr_idx_locus];
	nt = 1.0f - yt;
	const float inv_t = 1.0f / probSumT;
	const float f2 = nt * inv_t;
	const float f1_scale = (yt * inv_t) / C->n_states;

	const float * __restrict__ p_base = prob.data();
	const uint16_t * __restrict__ ph_base = &phasingProb[(size_t)(curr_segment_index + 1) * stride];
	const int n_states = (int)C->n_states;

	__m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
	__m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
	__m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
	__m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
	int k = 0, i = 0;

#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 _f2 = _mm512_set1_ps(f2);
	const __m512 f1_0 = _mm512_set1_ps(probSumH[0] * f1_scale);
	const __m512 f1_1 = _mm512_set1_ps(probSumH[1] * f1_scale);
	const __m512 f1_2 = _mm512_set1_ps(probSumH[2] * f1_scale);
	const __m512 f1_3 = _mm512_set1_ps(probSumH[3] * f1_scale);
	const __m512 f1_4 = _mm512_set1_ps(probSumH[4] * f1_scale);
	const __m512 f1_5 = _mm512_set1_ps(probSumH[5] * f1_scale);
	const __m512 f1_6 = _mm512_set1_ps(probSumH[6] * f1_scale);
	const __m512 f1_7 = _mm512_set1_ps(probSumH[7] * f1_scale);
	__m512 z0 = _mm512_setzero_ps(), z1 = _mm512_setzero_ps();
	__m512 z2 = _mm512_setzero_ps(), z3 = _mm512_setzero_ps();
	__m512 z4 = _mm512_setzero_ps(), z5 = _mm512_setzero_ps();
	__m512 z6 = _mm512_setzero_ps(), z7 = _mm512_setzero_ps();
	const int n_even = n_states & ~1;
	for (; k < n_even; k += 2, i += 2 * HAP_NUMBER)
	{
		const __m512 _ph = phs_load_bf16_16(&ph_base[i]);
		auto pair_p = [&](const int h) -> __m512 {
			return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_broadcast_ss(&p_base[i + h])),
			                          _mm256_broadcast_ss(&p_base[i + 8 + h]), 1);
		};
		z0 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(0), _f2, f1_0), _ph, z0);
		z1 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(1), _f2, f1_1), _ph, z1);
		z2 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(2), _f2, f1_2), _ph, z2);
		z3 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(3), _f2, f1_3), _ph, z3);
		z4 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(4), _f2, f1_4), _ph, z4);
		z5 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(5), _f2, f1_5), _ph, z5);
		z6 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(6), _f2, f1_6), _ph, z6);
		z7 = _mm512_fmadd_ps(_mm512_fmadd_ps(pair_p(7), _f2, f1_7), _ph, z7);
	}
	s0 = _mm256_add_ps(_mm512_castps512_ps256(z0), _mm512_extractf32x8_ps(z0, 1));
	s1 = _mm256_add_ps(_mm512_castps512_ps256(z1), _mm512_extractf32x8_ps(z1, 1));
	s2 = _mm256_add_ps(_mm512_castps512_ps256(z2), _mm512_extractf32x8_ps(z2, 1));
	s3 = _mm256_add_ps(_mm512_castps512_ps256(z3), _mm512_extractf32x8_ps(z3, 1));
	s4 = _mm256_add_ps(_mm512_castps512_ps256(z4), _mm512_extractf32x8_ps(z4, 1));
	s5 = _mm256_add_ps(_mm512_castps512_ps256(z5), _mm512_extractf32x8_ps(z5, 1));
	s6 = _mm256_add_ps(_mm512_castps512_ps256(z6), _mm512_extractf32x8_ps(z6, 1));
	s7 = _mm256_add_ps(_mm512_castps512_ps256(z7), _mm512_extractf32x8_ps(z7, 1));
#endif
	if (k < n_states) {
		const __m256 _fact2 = _mm256_set1_ps(f2);
		const __m256 f1_0_256 = _mm256_set1_ps(probSumH[0] * f1_scale);
		const __m256 f1_1_256 = _mm256_set1_ps(probSumH[1] * f1_scale);
		const __m256 f1_2_256 = _mm256_set1_ps(probSumH[2] * f1_scale);
		const __m256 f1_3_256 = _mm256_set1_ps(probSumH[3] * f1_scale);
		const __m256 f1_4_256 = _mm256_set1_ps(probSumH[4] * f1_scale);
		const __m256 f1_5_256 = _mm256_set1_ps(probSumH[5] * f1_scale);
		const __m256 f1_6_256 = _mm256_set1_ps(probSumH[6] * f1_scale);
		const __m256 f1_7_256 = _mm256_set1_ps(probSumH[7] * f1_scale);
		for (; k < n_states; ++k, i += HAP_NUMBER)
		{
			const __m256 _ph = phs_load_bf16_8(&ph_base[i]);
			s0 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 0]), _fact2, f1_0_256), _ph, s0);
			s1 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 1]), _fact2, f1_1_256), _ph, s1);
			s2 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 2]), _fact2, f1_2_256), _ph, s2);
			s3 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 3]), _fact2, f1_3_256), _ph, s3);
			s4 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 4]), _fact2, f1_4_256), _ph, s4);
			s5 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 5]), _fact2, f1_5_256), _ph, s5);
			s6 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 6]), _fact2, f1_6_256), _ph, s6);
			s7 = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_broadcast_ss(&p_base[i + 7]), _fact2, f1_7_256), _ph, s7);
		}
	}
	_mm256_store_ps(&HProbs[0 * HAP_NUMBER], s0); sumHProbs += horizontal_add(s0);
	_mm256_store_ps(&HProbs[1 * HAP_NUMBER], s1); sumHProbs += horizontal_add(s1);
	_mm256_store_ps(&HProbs[2 * HAP_NUMBER], s2); sumHProbs += horizontal_add(s2);
	_mm256_store_ps(&HProbs[3 * HAP_NUMBER], s3); sumHProbs += horizontal_add(s3);
	_mm256_store_ps(&HProbs[4 * HAP_NUMBER], s4); sumHProbs += horizontal_add(s4);
	_mm256_store_ps(&HProbs[5 * HAP_NUMBER], s5); sumHProbs += horizontal_add(s5);
	_mm256_store_ps(&HProbs[6 * HAP_NUMBER], s6); sumHProbs += horizontal_add(s6);
	_mm256_store_ps(&HProbs[7 * HAP_NUMBER], s7); sumHProbs += horizontal_add(s7);

	return (std::isnan(sumHProbs) || std::isinf(sumHProbs) || sumHProbs < std::numeric_limits<float>::min());
}

inline
bool phasing_hmm::SAMPLE_DIP(fast_local_rng * local_rng) {
	sumDProbs = 0.0f;
	for (int d = 0 ; d < HAP_NUMBER ; d ++) {
		int prev_h0 = dip_sampled[curr_segment_index];
		int prev_h1 = HAP_NUMBER - dip_sampled[curr_segment_index] - 1;
		DProbs[d] = (HProbs[prev_h0 * HAP_NUMBER + d] / sumHProbs) * (HProbs[prev_h1 * HAP_NUMBER + (HAP_NUMBER - d - 1)] / sumHProbs);
		sumDProbs += DProbs[d];
	}
	if (std::isnan(sumDProbs) || std::isinf(sumDProbs) || sumDProbs < std::numeric_limits<float>::min()) return true;
	dip_sampled[curr_segment_index+1] = local_rng ? local_rng->sample(DProbs, sumDProbs) : rng.sample(DProbs, sumDProbs);
	return false;
}

inline
void phasing_hmm::IMPUTE_FLAT_HET()
{
	if (lazy_active) materialize_lazy();
	const size_t stride = (size_t)pad_states * HAP_NUMBER;
	const __m256 _one = _mm256_set1_ps(1.0f);
	const __m256 _zero = _mm256_setzero_ps();
	__m256 _scaleR = _mm256_div_ps(_one, _mm256_load_ps(&imputeProbSum[curr_missing_locus * HAP_NUMBER]));
	__m256 _scaleL = _mm256_div_ps(_one, _mm256_load_ps(&probSumH[0]));
	__m256 sum0 = _zero, sum1 = _zero;
	const unsigned int n_states = C->n_states;
	const unsigned int n_states_full = (n_states / 8) * 8;
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(curr_rel_locus);
	const uint16_t * __restrict__ imp_base = &imputeProb[(size_t)curr_missing_locus * stride];
	const float * __restrict__ p_base = prob.data();
	int k = 0, i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const __m512 _sR = _mm512_broadcast_f32x8(_scaleR);
	const __m512 _sL = _mm512_broadcast_f32x8(_scaleL);
	__m512 z0a = _mm512_setzero_ps(), z0b = _mm512_setzero_ps();
	__m512 z1a = _mm512_setzero_ps(), z1b = _mm512_setzero_ps();
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		const __mmask16 m0 = PHS_PAIR_MASK[byte & 3];
		const __mmask16 m1 = PHS_PAIR_MASK[(byte >> 2) & 3];
		const __mmask16 m2 = PHS_PAIR_MASK[(byte >> 4) & 3];
		const __mmask16 m3 = PHS_PAIR_MASK[byte >> 6];
		const __m512 pr0 = _mm512_mul_ps(_mm512_mul_ps(phs_load_bf16_16(&imp_base[i +  0]), _sR), _mm512_mul_ps(_mm512_load_ps(&p_base[i +  0]), _sL));
		const __m512 pr1 = _mm512_mul_ps(_mm512_mul_ps(phs_load_bf16_16(&imp_base[i + 16]), _sR), _mm512_mul_ps(_mm512_load_ps(&p_base[i + 16]), _sL));
		const __m512 pr2 = _mm512_mul_ps(_mm512_mul_ps(phs_load_bf16_16(&imp_base[i + 32]), _sR), _mm512_mul_ps(_mm512_load_ps(&p_base[i + 32]), _sL));
		const __m512 pr3 = _mm512_mul_ps(_mm512_mul_ps(phs_load_bf16_16(&imp_base[i + 48]), _sR), _mm512_mul_ps(_mm512_load_ps(&p_base[i + 48]), _sL));
		z0a = _mm512_mask_add_ps(z0a, (__mmask16)(~m0), z0a, pr0);
		z1a = _mm512_mask_add_ps(z1a, m0, z1a, pr0);
		z0b = _mm512_mask_add_ps(z0b, (__mmask16)(~m1), z0b, pr1);
		z1b = _mm512_mask_add_ps(z1b, m1, z1b, pr1);
		z0a = _mm512_mask_add_ps(z0a, (__mmask16)(~m2), z0a, pr2);
		z1a = _mm512_mask_add_ps(z1a, m2, z1a, pr2);
		z0b = _mm512_mask_add_ps(z0b, (__mmask16)(~m3), z0b, pr3);
		z1b = _mm512_mask_add_ps(z1b, m3, z1b, pr3);
	}
	const __m512 z0 = _mm512_add_ps(z0a, z0b);
	const __m512 z1 = _mm512_add_ps(z1a, z1b);
	sum0 = _mm256_add_ps(_mm512_castps512_ps256(z0), _mm512_extractf32x8_ps(z0, 1));
	sum1 = _mm256_add_ps(_mm512_castps512_ps256(z1), _mm512_extractf32x8_ps(z1, 1));
#else
	for ( ; k < (int)n_states_full ; k += 8, i += 8 * HAP_NUMBER)
	{
		const unsigned char byte = hrow[k >> 3];
		for (int b = 0 ; b < 8 ; ++b) {
			const __m256 _p1 = _mm256_mul_ps(phs_load_bf16_8(&imp_base[i + b * HAP_NUMBER]), _scaleR);
			const __m256 _p2 = _mm256_mul_ps(_mm256_load_ps(&p_base[i + b * HAP_NUMBER]), _scaleL);
			const __m256 prod = _mm256_mul_ps(_p1, _p2);
			if ((byte >> b) & 1) sum1 = _mm256_add_ps(sum1, prod);
			else sum0 = _mm256_add_ps(sum0, prod);
		}
	}
#endif
	for ( ; k < (int)n_states ; ++k, i += HAP_NUMBER) {
		const bool ah = C->Hvar.getLsb(curr_rel_locus, k);
		const __m256 _p1 = _mm256_mul_ps(phs_load_bf16_8(&imp_base[i]), _scaleR);
		const __m256 _p2 = _mm256_mul_ps(_mm256_load_ps(&p_base[i]), _scaleL);
		const __m256 prod = _mm256_mul_ps(_p1, _p2);
		if (ah) sum1 = _mm256_add_ps(sum1, prod);
		else sum0 = _mm256_add_ps(sum0, prod);
	}
	const __m256 _norm_sum = _mm256_div_ps(sum1, _mm256_add_ps(sum0, sum1));
	const __m256 _clamp = _mm256_max_ps(_zero, _mm256_min_ps(_one, _norm_sum));
	_mm256_store_ps(&imputeProbOf1s[curr_missing_locus * HAP_NUMBER], _clamp);
}

#endif
