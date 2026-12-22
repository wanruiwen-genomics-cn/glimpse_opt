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

#include <models/imputation_hmm.h>
#include <cstring>

inline
float horizontal_add (const __m256& a)
{
    __m128 vlow = _mm256_castps256_ps128(a);
    __m128 vhigh = _mm256_extractf128_ps(a, 1); // high 128
   vlow = _mm_add_ps(vlow, vhigh);     // add the low 128
   __m128 shuf = _mm_movehdup_ps(vlow);        // broadcast elements 3,1 to 2,0
   __m128 sums = _mm_add_ps(vlow, shuf);
   shuf = _mm_movehl_ps(shuf, sums); // high half -> low half
   sums = _mm_add_ss(sums, shuf);    // (no wasted instructions, and all of them are the 4B minimum)
   return _mm_cvtss_f32(sums);
}

#if defined(__AVX512F__) && defined(__AVX512VL__)
inline
float horizontal_add_512 (const __m512& a)
{
	return horizontal_add(_mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1)));
}

static inline __mmask16 load_mask16(const unsigned char * __restrict__ hrow, const unsigned int byte_idx)
{
	uint16_t raw;
	std::memcpy(&raw, hrow + byte_idx, 2);
	return (__mmask16)raw;
}

static inline uint32_t load_mask32(const unsigned char * __restrict__ hrow, const unsigned int byte_idx)
{
	uint32_t raw;
	std::memcpy(&raw, hrow + byte_idx, 4);
	return raw;
}

static inline uint64_t load_mask64(const unsigned char * __restrict__ hrow, const unsigned int byte_idx)
{
	uint64_t raw;
	std::memcpy(&raw, hrow + byte_idx, 8);
	return raw;
}
#endif

static inline void pack_fp32_to_bf16(const float * __restrict__ src, uint16_t * __restrict__ dst, const unsigned int modK)
{
	unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
	const unsigned int n32 = (modK / 32) * 32;
	for (; k < n32; k += 32) {
		const __m512 v0 = _mm512_load_ps(&src[k]);
		const __m512 v1 = _mm512_load_ps(&src[k + 16]);
		_mm512_storeu_si512((__m512i *)(dst + k), (__m512i)_mm512_cvtne2ps_pbh(v1, v0));
	}
#endif
	for (; k < modK; ++k) {
		uint32_t u;
		std::memcpy(&u, &src[k], 4);
		dst[k] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
	}
}

static inline void unpack_bf16_to_fp32(const uint16_t * __restrict__ src, float * __restrict__ dst, const unsigned int modK)
{
	unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const unsigned int n16 = (modK / 16) * 16;
	for (; k < n16; k += 16) {
		const __m256i raw16 = _mm256_load_si256((const __m256i *)(src + k));
		_mm512_store_ps(&dst[k], _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw16), 16)));
	}
#endif
	for (; k < modK; ++k) {
		const uint32_t u = (uint32_t)src[k] << 16;
		std::memcpy(&dst[k], &u, 4);
	}
}

static inline float dot_prod(const float * __restrict__ x, const float * __restrict__ y, const unsigned int nstates)
{
	unsigned int k = 0;
	float s = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const unsigned int n32 = (nstates / 32) * 32;
	const unsigned int n16 = (nstates / 16) * 16;
	__m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
	for (; k < n32; k += 32) {
		s0 = _mm512_fmadd_ps(_mm512_load_ps(&x[k]), _mm512_load_ps(&y[k]), s0);
		s1 = _mm512_fmadd_ps(_mm512_load_ps(&x[k + 16]), _mm512_load_ps(&y[k + 16]), s1);
	}
	for (; k < n16; k += 16) {
		s0 = _mm512_fmadd_ps(_mm512_load_ps(&x[k]), _mm512_load_ps(&y[k]), s0);
	}
	if (k) s = horizontal_add_512(_mm512_add_ps(s0, s1));
#endif
	for (; k < nstates; ++k) s += x[k] * y[k];
	return s;
}

const char * imputation_hmm::simd_mode() {
#if defined(__AVX512F__) && defined(__AVX512BF16__) && defined(__AVX512VL__)
	return "AVX-512 BF16";
#elif defined(__AVX512F__) && defined(__AVX512VL__)
	return "AVX-512";
#elif defined(__AVX2__)
	return "AVX2";
#else
	return "Scalar";
#endif
}

imputation_hmm::imputation_hmm(conditioning_set * _C, const unsigned int _checkpoint_block) : checkpoint_block(_checkpoint_block), alpha_block(1) {
	C = _C;
	modK=0;
	Emissions = aligned_vector64 < float > (2*C->n_tot_sites);
}

imputation_hmm::~imputation_hmm() {
	AlphaCheckpointsBF16.clear();
	AlphaCheckpointBuf.clear();
	AlphaBlock.clear();
	AlphaSum.clear();
	Emissions.clear();
}

void imputation_hmm::resize()
{
	modK = ((C->n_states + 31) / 32) * 32;
	AlphaSum.resize(C->polymorphic_sites.size(), 0.0f);
	const size_t n_sites = C->polymorphic_sites.size();
	alpha_block = std::max < size_t > (1, std::min < size_t > (checkpoint_block ? checkpoint_block : n_sites, n_sites));
	const size_t n_blocks = (C->polymorphic_sites.size() + alpha_block - 1) / alpha_block;
	const size_t ckpt_stride = (modK + 15u) & ~15u;
	resize_discarding_contents(AlphaCheckpointsBF16, n_blocks * ckpt_stride);
	AlphaCheckpointBuf.resize(modK);
	resize_discarding_contents(AlphaBlock, (size_t)alpha_block * modK);
	Beta.resize(modK);
	block_alpha_src.resize(alpha_block);
	block_alpha_a.resize(alpha_block);
	block_alpha_b.resize(alpha_block);
	block_alpha_sum.resize(alpha_block);
}

void imputation_hmm::init(const std::vector < float > & HL)
{
	for (int l = 0 ; l < C->n_tot_sites ; l ++)
	{
		float p0 = HL[2*l+0] * C->ee_imp + HL[2*l+1] * C->ed_imp;
		float p1 = HL[2*l+0] * C->ed_imp + HL[2*l+1] * C->ee_imp;
		Emissions[2*l+0] = p0 / (p0+p1);
		Emissions[2*l+1] = p1 / (p0+p1);
	}
}

void imputation_hmm::computePosteriors(const std::vector < float > & HL, std::vector < bool > & flat, std::vector < float > & HP) {
	resize();
	init(HL);
	forward(flat);
	backward(HL, flat, HP);
}

void imputation_hmm::forwardAffineNoSum(const float * __restrict__ prev, float * __restrict__ curr, const float fact1, const float fact2) {
	const unsigned int nstates = C->n_states;
	unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const unsigned int nstatesMD32 = (nstates / 32) * 32;
	const unsigned int nstatesMD16 = (nstates / 16) * 16;
	const __m512 _fact1_512 = _mm512_set1_ps(fact1);
	const __m512 _fact2_512 = _mm512_set1_ps(fact2);
	for (; k < nstatesMD32; k += 32)
	{
		const __m512 p0 = _mm512_load_ps(&prev[k]);
		const __m512 p1 = _mm512_load_ps(&prev[k + 16]);
		_mm512_store_ps(&curr[k], _mm512_fmadd_ps(p0, _fact2_512, _fact1_512));
		_mm512_store_ps(&curr[k + 16], _mm512_fmadd_ps(p1, _fact2_512, _fact1_512));
	}
	for (; k < nstatesMD16; k += 16)
	{
		_mm512_store_ps(&curr[k], _mm512_fmadd_ps(_mm512_load_ps(&prev[k]), _fact2_512, _fact1_512));
	}
#endif
	const unsigned int nstatesMD8 = (nstates / 8) * 8;
	const __m256 _fact1 = _mm256_set1_ps(fact1);
	const __m256 _fact2 = _mm256_set1_ps(fact2);
	for (; k < nstatesMD8; k += 8)
	{
		_mm256_store_ps(&curr[k], _mm256_fmadd_ps(_mm256_load_ps(&prev[k]), _fact2, _fact1));
	}
	for (; k < nstates; ++k) curr[k] = prev[k] * fact2 + fact1;
}

void imputation_hmm::forwardSiteNonFlatFused(const int l, const float * __restrict__ prev, float * __restrict__ curr, const float fact1, const float fact2) {
	const unsigned int nstates = C->n_states;
	const unsigned int nstatesMD8 = (nstates / 8) * 8;
	const unsigned int site = C->polymorphic_sites[l];
	const std::array<float,2> emit = {Emissions[2*site+0], Emissions[2*site+1]};
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(l);
	float sum_val = 0.0f;
	unsigned int k = 0;

#if defined(__AVX512F__) && defined(__AVX512VL__)
	const unsigned int nstatesMD32 = (nstates / 32) * 32;
	const unsigned int nstatesMD16 = (nstates / 16) * 16;
	const __m512 _fact1_512 = _mm512_set1_ps(fact1);
	const __m512 _fact2_512 = _mm512_set1_ps(fact2);
	const __m512 _emit0_512 = _mm512_set1_ps(emit[0]);
	const __m512 _emit1_512 = _mm512_set1_ps(emit[1]);
	__m512 _sum0 = _mm512_setzero_ps();
	__m512 _sum1 = _mm512_setzero_ps();
	for (; k < nstatesMD32; k += 32)
	{
		const uint32_t m32 = load_mask32(hrow, k >> 3);
		const __m512 e0 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)m32, _emit1_512);
		const __m512 e1 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)(m32 >> 16), _emit1_512);
		const __m512 c0 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&prev[k]), _fact2_512, _fact1_512), e0);
		const __m512 c1 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&prev[k + 16]), _fact2_512, _fact1_512), e1);
		_mm512_store_ps(&curr[k], c0);
		_mm512_store_ps(&curr[k + 16], c1);
		_sum0 = _mm512_add_ps(_sum0, c0);
		_sum1 = _mm512_add_ps(_sum1, c1);
	}
	for (; k < nstatesMD16; k += 16)
	{
		const __mmask16 m1 = load_mask16(hrow, k >> 3);
		const __m512 e0 = _mm512_mask_mov_ps(_emit0_512, m1, _emit1_512);
		const __m512 c0 = _mm512_mul_ps(_mm512_fmadd_ps(_mm512_load_ps(&prev[k]), _fact2_512, _fact1_512), e0);
		_mm512_store_ps(&curr[k], c0);
		_sum0 = _mm512_add_ps(_sum0, c0);
	}
	if (k) sum_val = horizontal_add_512(_mm512_add_ps(_sum0, _sum1));
#endif
	if (k < nstatesMD8) {
		const __m256i _vshift_count = _mm256_set_epi32(24,25,26,27,28,29,30,31);
		const __m256 _emit0 = _mm256_set1_ps(emit[0]);
		const __m256 _emit1 = _mm256_set1_ps(emit[1]);
		const __m256 _fact1 = _mm256_set1_ps(fact1);
		const __m256 _fact2 = _mm256_set1_ps(fact2);
		__m256 _sum = _mm256_setzero_ps();
		for (; k < nstatesMD8; k += 8)
		{
			const __m256i _mask = _mm256_sllv_epi32(_mm256_set1_epi32((unsigned int)hrow[k >> 3]), _vshift_count);
			const __m256 _emiss = _mm256_blendv_ps(_emit0, _emit1, _mm256_castsi256_ps(_mask));
			const __m256 _prob_curr = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_load_ps(&prev[k]), _fact2, _fact1), _emiss);
			_sum = _mm256_add_ps(_sum, _prob_curr);
			_mm256_store_ps(&curr[k], _prob_curr);
		}
		sum_val += horizontal_add(_sum);
	}
	for (unsigned int offset = nstatesMD8; offset < nstates; ++offset)
	{
		curr[offset] = (prev[offset] * fact2 + fact1) * emit[C->Hvar.getLsb(l, offset)];
		sum_val += curr[offset];
	}
	AlphaSum[l] = sum_val;
}

void imputation_hmm::forwardSite(const int l, const std::vector < bool > & flat, const float * __restrict__ prev, float * __restrict__ curr) {
	const unsigned int nstates = C->n_states;
	const unsigned int nstatesMD8 = (nstates / 8) * 8;
	const unsigned int site = C->polymorphic_sites[l];

	if (flat[site] || C->lq_flag[site])
	{
		if (l == 0)
		{
			std::fill(curr, curr + modK, 1.0f / nstates);
			AlphaSum[l] = 1.0f;
		}
		else
		{
			const float fact1 = C->t[l-1] / nstates;
			const float fact2 = C->nt[l-1] / AlphaSum[l-1];
			forwardAffineNoSum(prev, curr, fact1, fact2);
			AlphaSum[l] = 1.0f;
		}
	}
	else
	{
		if (l == 0)
		{
			const std::array<float,2> emit = {Emissions[2*site+0], Emissions[2*site+1]};
			const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(l);
			const float fact1 = 1.0f / nstates;
			float sum_val = 0.0f;
			unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
			const unsigned int nstatesMD32 = (nstates / 32) * 32;
			const unsigned int nstatesMD16 = (nstates / 16) * 16;
			const __m512 _val0 = _mm512_set1_ps(emit[0] * fact1);
			const __m512 _val1 = _mm512_set1_ps(emit[1] * fact1);
			__m512 _sum0 = _mm512_setzero_ps();
			__m512 _sum1 = _mm512_setzero_ps();
			for (; k < nstatesMD32; k += 32)
			{
				const uint32_t m32 = load_mask32(hrow, k >> 3);
				const __m512 c0 = _mm512_mask_mov_ps(_val0, (__mmask16)m32, _val1);
				const __m512 c1 = _mm512_mask_mov_ps(_val0, (__mmask16)(m32 >> 16), _val1);
				_mm512_store_ps(&curr[k], c0);
				_mm512_store_ps(&curr[k + 16], c1);
				_sum0 = _mm512_add_ps(_sum0, c0);
				_sum1 = _mm512_add_ps(_sum1, c1);
			}
			for (; k < nstatesMD16; k += 16)
			{
				const __mmask16 m1 = load_mask16(hrow, k >> 3);
				const __m512 c0 = _mm512_mask_mov_ps(_val0, m1, _val1);
				_mm512_store_ps(&curr[k], c0);
				_sum0 = _mm512_add_ps(_sum0, c0);
			}
			if (k) sum_val = horizontal_add_512(_mm512_add_ps(_sum0, _sum1));
#endif
			if (k < nstatesMD8) {
				const __m256i _vshift_count = _mm256_set_epi32(24,25,26,27,28,29,30,31);
				const __m256 _emit0 = _mm256_set1_ps(emit[0]);
				const __m256 _emit1 = _mm256_set1_ps(emit[1]);
				const __m256 _fact1 = _mm256_set1_ps(fact1);
				__m256 _sum = _mm256_setzero_ps();
				for (; k < nstatesMD8; k += 8)
				{
					const __m256i _bcst = _mm256_set1_epi32((unsigned int)hrow[k >> 3]);
					const __m256i _mask = _mm256_sllv_epi32(_bcst, _vshift_count);
					const __m256 _emiss = _mm256_blendv_ps(_emit0, _emit1, _mm256_castsi256_ps(_mask));
					const __m256 _prob_curr = _mm256_mul_ps(_emiss, _fact1);
					_sum = _mm256_add_ps(_sum, _prob_curr);
					_mm256_store_ps(&curr[k], _prob_curr);
				}
				sum_val += horizontal_add(_sum);
			}
			for (unsigned int offset = nstatesMD8; offset < nstates; ++offset)
			{
				curr[offset] = emit[C->Hvar.getLsb(l, offset)] * fact1;
				sum_val += curr[offset];
			}
			AlphaSum[l] = sum_val;
		}
		else
		{
			const float fact1 = C->t[l-1] / nstates;
			const float fact2 = C->nt[l-1] / AlphaSum[l-1];
			forwardSiteNonFlatFused(l, prev, curr, fact1, fact2);
		}
	}
}

void imputation_hmm::forward(std::vector < bool > & flat) {
	// P7 Algebraic Flat-Site Collapse: for all sites before last_block_start, intermediate
	// rows inside each checkpoint block are never stored, and every flat/LQ site has
	// AlphaSum[l] = 1.0f with purely affine transition alpha_l = (1-t)*alpha_{l-1} + t/K.
	// Any run of consecutive flat/LQ sites inside a block collapses in O(1) into a single
	// fused affine transition applied directly at the next non-flat site (zero vector ops!).
	const int n_poly = (int)C->polymorphic_sites.size();
	if (n_poly == 0) return;
	const int ab = (int)alpha_block;
	const int last_block_start = ((n_poly - 1) / ab) * ab;
	float * row0 = &AlphaBlock[0];
	float * row1 = (alpha_block > 1) ? &AlphaBlock[modK] : row0;
	const float * prev = nullptr;

	int l = 0;
	if (l < last_block_start) {
		float * curr0 = AlphaCheckpointBuf.data();
		forwardSite(0, flat, nullptr, curr0);
		pack_fp32_to_bf16(curr0, &AlphaCheckpointsBF16[0], modK);
		prev = curr0;
		l = 1;
	}
	while (l < last_block_start) {
		const int rem = l % ab;
		if (rem == 0) {
			float * curr = AlphaCheckpointBuf.data();
			forwardSite(l, flat, prev, curr);
			pack_fp32_to_bf16(curr, &AlphaCheckpointsBF16[(size_t)(l / ab) * modK], modK);
			prev = curr;
			++l;
			continue;
		}
		const unsigned int site = C->polymorphic_sites[l];
		if (!(flat[site] || C->lq_flag[site])) {
			float * curr = (prev == row0) ? row1 : row0;
			const float fact1 = C->t[l-1] / C->n_states;
			const float fact2 = C->nt[l-1] / AlphaSum[l-1];
			forwardSiteNonFlatFused(l, prev, curr, fact1, fact2);
			prev = curr;
			++l;
			continue;
		}
		// Collapse maximal run of consecutive flat/LQ sites inside the current block
		const float prev_sum = AlphaSum[l - 1];
		double keep = 1.0;
		const int block_end = std::min(((l / ab) + 1) * ab, last_block_start);
		int j = l;
		while (j < block_end) {
			const unsigned int s = C->polymorphic_sites[j];
			if (!(flat[s] || C->lq_flag[s])) break;
			keep *= (double)C->nt[j - 1];
			AlphaSum[j] = 1.0f;
			++j;
		}
		float * curr = (prev == row0) ? row1 : row0;
		if (j < block_end) {
			// Fold transition j-1 -> j directly into non-flat site j
			keep *= (double)C->nt[j - 1];
			const float fact2 = (float)(keep / (double)prev_sum);
			const float fact1 = (float)((1.0 - keep) / (double)C->n_states);
			forwardSiteNonFlatFused(j, prev, curr, fact1, fact2);
			prev = curr;
			l = j + 1;
		} else {
			// Run reached checkpoint boundary block_end: materialize row at j-1 once
			const float fact2 = (float)(keep / (double)prev_sum);
			const float fact1 = (float)((1.0 - keep) / (double)C->n_states);
			forwardAffineNoSum(prev, curr, fact1, fact2);
			prev = curr;
			l = j;
		}
	}
	// Final block [last_block_start .. n_poly - 1]: compute checkpoint row + lazy-affine descriptors directly
	{
		float * ckpt = AlphaCheckpointBuf.data();
		forwardSite(last_block_start, flat, prev, ckpt);
		block_alpha_src[0] = ckpt;
		block_alpha_a[0] = 1.0f;
		block_alpha_b[0] = 0.0f;
		block_alpha_sum[0] = AlphaSum[last_block_start];

		const unsigned int nstates = C->n_states;
		const float inv_nstates = 1.0f / (float)nstates;
		size_t next_slot = 0;
		for (l = last_block_start + 1 ; l < n_poly ; l ++)
		{
			const int idx = l - last_block_start;
			const unsigned int site = C->polymorphic_sites[l];
			const float fact1 = C->t[l - 1] * inv_nstates;
			const float fact2 = C->nt[l - 1] / AlphaSum[l - 1];
			const float eff_a = fact2 * block_alpha_a[idx - 1];
			const float eff_b = fact2 * block_alpha_b[idx - 1] + fact1;

			if (flat[site] || C->lq_flag[site])
			{
				AlphaSum[l] = 1.0f;
				if (eff_a >= 1e-6f) {
					block_alpha_src[idx] = block_alpha_src[idx - 1];
					block_alpha_a[idx] = eff_a;
					block_alpha_b[idx] = eff_b;
					block_alpha_sum[idx] = block_alpha_sum[idx - 1];
				} else {
					float * curr = &AlphaBlock[next_slot++ * modK];
					forwardAffineNoSum(block_alpha_src[idx - 1], curr, eff_b, eff_a);
					block_alpha_src[idx] = curr;
					block_alpha_a[idx] = 1.0f;
					block_alpha_b[idx] = 0.0f;
					block_alpha_sum[idx] = 1.0f;
				}
			}
			else
			{
				float * curr = &AlphaBlock[next_slot++ * modK];
				forwardSiteNonFlatFused(l, block_alpha_src[idx - 1], curr, eff_b, eff_a);
				block_alpha_src[idx] = curr;
				block_alpha_a[idx] = 1.0f;
				block_alpha_b[idx] = 0.0f;
				block_alpha_sum[idx] = AlphaSum[l];
			}
		}
	}
}

void imputation_hmm::forwardSiteNonFlatNoSum(const int l, const float * __restrict__ prev, float * __restrict__ curr, const float fact1, const float fact2) {
	const unsigned int nstates = C->n_states;
	const unsigned int site = C->polymorphic_sites[l];
	const std::array<float,2> emit = {Emissions[2*site+0], Emissions[2*site+1]};
	const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(l);
	unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const unsigned int nstatesMD64 = (nstates / 64) * 64;
	const unsigned int nstatesMD32 = (nstates / 32) * 32;
	const unsigned int nstatesMD16 = (nstates / 16) * 16;
	const __m512 _fact1_512 = _mm512_set1_ps(fact1);
	const __m512 _fact2_512 = _mm512_set1_ps(fact2);
	const __m512 _emit0_512 = _mm512_set1_ps(emit[0]);
	const __m512 _emit1_512 = _mm512_set1_ps(emit[1]);
	for (; k < nstatesMD64; k += 64)
	{
		const uint64_t m64 = load_mask64(hrow, k >> 3);
		const __m512 e0 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)m64, _emit1_512);
		const __m512 e1 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)(m64 >> 16), _emit1_512);
		const __m512 e2 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)(m64 >> 32), _emit1_512);
		const __m512 e3 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)(m64 >> 48), _emit1_512);
		const __m512 t0 = _mm512_fmadd_ps(_mm512_load_ps(&prev[k]), _fact2_512, _fact1_512);
		const __m512 t1 = _mm512_fmadd_ps(_mm512_load_ps(&prev[k + 16]), _fact2_512, _fact1_512);
		const __m512 t2 = _mm512_fmadd_ps(_mm512_load_ps(&prev[k + 32]), _fact2_512, _fact1_512);
		const __m512 t3 = _mm512_fmadd_ps(_mm512_load_ps(&prev[k + 48]), _fact2_512, _fact1_512);
		_mm512_store_ps(&curr[k], _mm512_mul_ps(t0, e0));
		_mm512_store_ps(&curr[k + 16], _mm512_mul_ps(t1, e1));
		_mm512_store_ps(&curr[k + 32], _mm512_mul_ps(t2, e2));
		_mm512_store_ps(&curr[k + 48], _mm512_mul_ps(t3, e3));
	}
	for (; k < nstatesMD32; k += 32)
	{
		const uint32_t m32 = load_mask32(hrow, k >> 3);
		const __m512 e0 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)m32, _emit1_512);
		const __m512 e1 = _mm512_mask_mov_ps(_emit0_512, (__mmask16)(m32 >> 16), _emit1_512);
		const __m512 t0 = _mm512_fmadd_ps(_mm512_load_ps(&prev[k]), _fact2_512, _fact1_512);
		const __m512 t1 = _mm512_fmadd_ps(_mm512_load_ps(&prev[k + 16]), _fact2_512, _fact1_512);
		_mm512_store_ps(&curr[k], _mm512_mul_ps(t0, e0));
		_mm512_store_ps(&curr[k + 16], _mm512_mul_ps(t1, e1));
	}
	for (; k < nstatesMD16; k += 16)
	{
		const __mmask16 m1 = load_mask16(hrow, k >> 3);
		const __m512 _emiss = _mm512_mask_mov_ps(_emit0_512, m1, _emit1_512);
		const __m512 _prob_temp = _mm512_fmadd_ps(_mm512_load_ps(&prev[k]), _fact2_512, _fact1_512);
		_mm512_store_ps(&curr[k], _mm512_mul_ps(_prob_temp, _emiss));
	}
#endif
	const unsigned int nstatesMD8 = (nstates / 8) * 8;
	if (k < nstatesMD8) {
		const __m256i _vshift_count = _mm256_set_epi32(24,25,26,27,28,29,30,31);
		const __m256 _emit0 = _mm256_set1_ps(emit[0]);
		const __m256 _emit1 = _mm256_set1_ps(emit[1]);
		const __m256 _fact1 = _mm256_set1_ps(fact1);
		const __m256 _fact2 = _mm256_set1_ps(fact2);
		for (; k < nstatesMD8; k += 8)
		{
			const __m256i _mask = _mm256_sllv_epi32(_mm256_set1_epi32((unsigned int)hrow[k >> 3]), _vshift_count);
			const __m256 _emiss = _mm256_blendv_ps(_emit0, _emit1, _mm256_castsi256_ps(_mask));
			const __m256 _prob_temp = _mm256_fmadd_ps(_mm256_load_ps(&prev[k]), _fact2, _fact1);
			_mm256_store_ps(&curr[k], _mm256_mul_ps(_prob_temp, _emiss));
		}
	}
	for (; k < nstates; ++k) curr[k] = (prev[k] * fact2 + fact1) * emit[C->Hvar.getLsb(l, k)];
}

void imputation_hmm::recomputeBlock(const int block, const std::vector < bool > & flat) {
	const int first = block * (int)alpha_block;
	const int last = std::min(first + (int)alpha_block, (int)C->polymorphic_sites.size()) - 1;
	float * ckpt = AlphaCheckpointBuf.data();
	unpack_bf16_to_fp32(&AlphaCheckpointsBF16[(size_t)block * modK], ckpt, modK);
	block_alpha_src[0] = ckpt;
	block_alpha_a[0] = 1.0f;
	block_alpha_b[0] = 0.0f;
	block_alpha_sum[0] = AlphaSum[first];
	if (first + 1 > last) return;

	const unsigned int nstates = C->n_states;
	const float inv_nstates = 1.0f / (float)nstates;
	size_t next_slot = 0;
	for (int l = first + 1 ; l <= last ; l ++) {
		const int idx = l - first;
		const unsigned int site = C->polymorphic_sites[l];
		const float fact1 = C->t[l - 1] * inv_nstates;
		const float fact2 = C->nt[l - 1] / AlphaSum[l - 1];
		const float eff_a = fact2 * block_alpha_a[idx - 1];
		const float eff_b = fact2 * block_alpha_b[idx - 1] + fact1;

		if (flat[site] || C->lq_flag[site]) {
			if (eff_a >= 1e-6f) {
				block_alpha_src[idx] = block_alpha_src[idx - 1];
				block_alpha_a[idx] = eff_a;
				block_alpha_b[idx] = eff_b;
				block_alpha_sum[idx] = block_alpha_sum[idx - 1];
			} else {
				float * curr = &AlphaBlock[next_slot++ * modK];
				forwardAffineNoSum(block_alpha_src[idx - 1], curr, eff_b, eff_a);
				block_alpha_src[idx] = curr;
				block_alpha_a[idx] = 1.0f;
				block_alpha_b[idx] = 0.0f;
				block_alpha_sum[idx] = 1.0f;
			}
		} else {
			float * curr = &AlphaBlock[next_slot++ * modK];
			forwardSiteNonFlatNoSum(l, block_alpha_src[idx - 1], curr, eff_b, eff_a);
			block_alpha_src[idx] = curr;
			block_alpha_a[idx] = 1.0f;
			block_alpha_b[idx] = 0.0f;
			block_alpha_sum[idx] = AlphaSum[l];
		}
	}
}

void imputation_hmm::backward(const std::vector < float > & HL, std::vector < bool > & flat, std::vector < float > & HP)
{
	float betaSum = 0.0f, betaSumNext = 0.0f;
	std::array<float,2> prob_hid, prob_obs;
	const __m256i _vshift_count = _mm256_set_epi32(24,25,26,27,28,29,30,31);
	const unsigned int nstates = C->n_states;
	const float inv_nstates = 1.0f / (float)nstates;
	const unsigned int nstatesMD8 = (nstates / 8) * 8;
	const unsigned int n_full_words64 = nstates >> 6;
	const unsigned int tail_bits = nstates & 63u;
	const uint64_t tail_mask = tail_bits ? ((1ULL << tail_bits) - 1ULL) : 0ULL;
	// P7/P8: sparse ctzll fast path for low-MAF flat sites (<= nstates/12 = ~8.3% minor allele)
	const unsigned int sparse_thresh = std::max(16u, nstates / 12u);
#if defined(__AVX512F__) && defined(__AVX512VL__)
	const unsigned int nstatesMD64 = (nstates / 64) * 64;
	const unsigned int nstatesMD32 = (nstates / 32) * 32;
	const unsigned int nstatesMD16 = (nstates / 16) * 16;
#endif
	const __m256 _zero = _mm256_set1_ps(0.0f);
	const __m256 _one = _mm256_set1_ps(1.0f);
	float * __restrict__ beta_ptr = Beta.data();
	std::fill(beta_ptr, beta_ptr + modK, 1.0f);

	// Lazy affine state for Beta: true Beta[k] = beta_a * beta_ptr[k] + beta_b
	float beta_a = 1.0f;
	float beta_b = 0.0f;
	float beta_raw_sum = (float)nstates;
	const float * cached_X = nullptr;
	float cached_sumXY = 0.0f;

	const int n_poly = (int)C->polymorphic_sites.size();
	for (int l = n_poly - 1 ; l >= 0 ; l --)
	{
		// forward() leaves the final block descriptors populated; earlier blocks recompute on entry.
		const size_t in_block = (size_t)(l % alpha_block);
		if ((in_block == alpha_block - 1) && (l != n_poly - 1)) {
			recomputeBlock(l / alpha_block, flat);
			cached_X = nullptr;
		}
		const float * __restrict__ alpha_src = block_alpha_src[in_block];
		const float alpha_a = block_alpha_a[in_block];
		const float alpha_b = block_alpha_b[in_block];
		const float alpha_src_sum = block_alpha_sum[in_block];
		const unsigned char * __restrict__ hrow = C->Hvar.rowBytes(l);
		const unsigned int site = C->polymorphic_sites[l];

		betaSum = 0.0f;
		prob_hid[0] = 0.0f;
		prob_hid[1] = 0.0f;

		if (flat[site] || C->lq_flag[site])
		{
			if (l == (n_poly - 1))
			{
				beta_a = 0.0f;
				beta_b = inv_nstates;
				betaSum = 1.0f;
			}
			else
			{
				const float fact1 = C->t[l] * inv_nstates;
				const float fact2 = C->nt[l] / betaSumNext;
				beta_a = fact2 * beta_a;
				beta_b = fact2 * beta_b + fact1;
				betaSum = 1.0f;
				if (beta_a > 0.0f && beta_a < 1e-6f) {
					forwardAffineNoSum(beta_ptr, beta_ptr, beta_b, beta_a);
					beta_a = 1.0f;
					beta_b = 0.0f;
					beta_raw_sum = 1.0f;
					cached_X = nullptr;
				}
			}

			// Check sparsity: all TYPE_RARE sites are inherently sparse; for TYPE_COMMON use fast 64-bit popcnt.
			bool try_sparse = false;
			unsigned int minor_allele = 1u;
			if (C->var_type[site] == TYPE_RARE) {
				try_sparse = true;
				minor_allele = C->major_alleles[site] ? 0u : 1u;
			} else {
				// P7 early-exit popcnt: stop as soon as both alleles exceed sparse_thresh
				unsigned int pop1 = 0u;
				unsigned int w = 0u;
				bool decided_dense = false;
				for (; w + 4u <= n_full_words64; w += 4u) {
					uint64_t v0, v1, v2, v3;
					std::memcpy(&v0, hrow + ((size_t)w << 3), 8);
					std::memcpy(&v1, hrow + ((size_t)(w + 1u) << 3), 8);
					std::memcpy(&v2, hrow + ((size_t)(w + 2u) << 3), 8);
					std::memcpy(&v3, hrow + ((size_t)(w + 3u) << 3), 8);
					pop1 += (unsigned int)(__builtin_popcountll(v0) + __builtin_popcountll(v1)
					                     + __builtin_popcountll(v2) + __builtin_popcountll(v3));
					const unsigned int seen_bits = (w + 4u) << 6;
					if (pop1 > sparse_thresh && (seen_bits - pop1) > sparse_thresh) {
						decided_dense = true;
						break;
					}
				}
				if (!decided_dense) {
					for (; w < n_full_words64; ++w) {
						uint64_t v;
						std::memcpy(&v, hrow + ((size_t)w << 3), 8);
						pop1 += (unsigned int)__builtin_popcountll(v);
					}
					if (tail_bits) {
						uint64_t v = 0ULL;
						std::memcpy(&v, hrow + ((size_t)n_full_words64 << 3), (tail_bits + 7u) >> 3);
						pop1 += (unsigned int)__builtin_popcountll(v & tail_mask);
					}
					if (pop1 <= sparse_thresh) {
						try_sparse = true;
						minor_allele = 1u;
					} else if (nstates - pop1 <= sparse_thresh) {
						try_sparse = true;
						minor_allele = 0u;
					}
				}
			}

			bool done_sparse = false;
			if (try_sparse)
			{
				float total;
				if (beta_a == 0.0f) {
					total = beta_b * (alpha_a * alpha_src_sum + alpha_b * (float)nstates);
				} else {
					if (cached_X != alpha_src) {
						cached_sumXY = dot_prod(alpha_src, beta_ptr, nstates);
						cached_X = alpha_src;
					}
					total = (alpha_a * beta_a) * cached_sumXY
					      + (alpha_a * beta_b) * alpha_src_sum
					      + (alpha_b * beta_a) * beta_raw_sum
					      + (alpha_b * beta_b) * (float)nstates;
				}
				const uint64_t xor_mask = minor_allele ? 0ULL : ~0ULL;
				float s_minor = 0.0f;
				if (beta_a == 0.0f) {
					for (unsigned int w = 0 ; w < n_full_words64 ; ++w) {
						uint64_t bits;
						std::memcpy(&bits, hrow + ((size_t)w << 3), 8);
						bits ^= xor_mask;
						const unsigned int base = w << 6;
						while (bits) {
							const unsigned int k = base + (unsigned int)__builtin_ctzll(bits);
							bits &= bits - 1ULL;
							s_minor += (alpha_a * alpha_src[k] + alpha_b) * beta_b;
						}
					}
					if (tail_bits) {
						uint64_t bits = 0ULL;
						std::memcpy(&bits, hrow + ((size_t)n_full_words64 << 3), (tail_bits + 7u) >> 3);
						bits = (bits ^ xor_mask) & tail_mask;
						const unsigned int base = n_full_words64 << 6;
						while (bits) {
							const unsigned int k = base + (unsigned int)__builtin_ctzll(bits);
							bits &= bits - 1ULL;
							s_minor += (alpha_a * alpha_src[k] + alpha_b) * beta_b;
						}
					}
				} else {
					// P6/P9: factor affine scalars out of per-bit sparse gather loop (exact algebra)
					const float ab_prod = alpha_a * beta_a;
					const float a_b = alpha_a * beta_b;
					const float b_a = alpha_b * beta_a;
					const float c_const = alpha_b * beta_b;
					float sum_xy = 0.0f, sum_x = 0.0f, sum_y = 0.0f;
					unsigned int cnt_m = 0u;
					for (unsigned int w = 0 ; w < n_full_words64 ; ++w) {
						uint64_t bits;
						std::memcpy(&bits, hrow + ((size_t)w << 3), 8);
						bits ^= xor_mask;
						const unsigned int base = w << 6;
						while (bits) {
							const unsigned int k = base + (unsigned int)__builtin_ctzll(bits);
							bits &= bits - 1ULL;
							const float av = alpha_src[k];
							const float bv = beta_ptr[k];
							sum_xy = std::fma(av, bv, sum_xy);
							sum_x += av;
							sum_y += bv;
							++cnt_m;
						}
					}
					if (tail_bits) {
						uint64_t bits = 0ULL;
						std::memcpy(&bits, hrow + ((size_t)n_full_words64 << 3), (tail_bits + 7u) >> 3);
						bits = (bits ^ xor_mask) & tail_mask;
						const unsigned int base = n_full_words64 << 6;
						while (bits) {
							const unsigned int k = base + (unsigned int)__builtin_ctzll(bits);
							bits &= bits - 1ULL;
							const float av = alpha_src[k];
							const float bv = beta_ptr[k];
							sum_xy = std::fma(av, bv, sum_xy);
							sum_x += av;
							sum_y += bv;
							++cnt_m;
						}
					}
					s_minor = ab_prod * sum_xy + a_b * sum_x + b_a * sum_y + c_const * (float)cnt_m;
				}
				if (s_minor <= 0.90f * total && total > 0.0f) {
					prob_hid[minor_allele] = s_minor;
					prob_hid[minor_allele ^ 1u] = total - s_minor;
					done_sparse = true;
				}
			}

			if (!done_sparse)
			{
				// Dense flat site: ZERO stores to Beta, reads only L1d-hot alpha_src and beta_ptr.
				unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
				const __m512 _aa = _mm512_set1_ps(alpha_a);
				const __m512 _ab = _mm512_set1_ps(alpha_b);
				const __m512 _ba = _mm512_set1_ps(beta_a);
				const __m512 _bb = _mm512_set1_ps(beta_b);
				__m512 _p0a = _mm512_setzero_ps(), _p0b = _mm512_setzero_ps();
				__m512 _p1a = _mm512_setzero_ps(), _p1b = _mm512_setzero_ps();
				__m512 _p0c = _mm512_setzero_ps(), _p0d = _mm512_setzero_ps();
				__m512 _p1c = _mm512_setzero_ps(), _p1d = _mm512_setzero_ps();
				for (; k < nstatesMD64; k += 64)
				{
					const uint64_t m64 = load_mask64(hrow, k >> 3);
					const __mmask16 m0 = (__mmask16)m64;
					const __mmask16 m1 = (__mmask16)(m64 >> 16);
					const __mmask16 m2 = (__mmask16)(m64 >> 32);
					const __mmask16 m3 = (__mmask16)(m64 >> 48);
					const __m512 a0 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k]), _aa, _ab);
					const __m512 a1 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k + 16]), _aa, _ab);
					const __m512 a2 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k + 32]), _aa, _ab);
					const __m512 a3 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k + 48]), _aa, _ab);
					const __m512 b0 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k]), _ba, _bb);
					const __m512 b1 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k + 16]), _ba, _bb);
					const __m512 b2 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k + 32]), _ba, _bb);
					const __m512 b3 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k + 48]), _ba, _bb);
					const __m512 d0 = _mm512_mul_ps(a0, b0);
					const __m512 d1 = _mm512_mul_ps(a1, b1);
					const __m512 d2 = _mm512_mul_ps(a2, b2);
					const __m512 d3 = _mm512_mul_ps(a3, b3);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, d0);
					_p0b = _mm512_mask_add_ps(_p0b, (__mmask16)(~m1), _p0b, d1);
					_p0c = _mm512_mask_add_ps(_p0c, (__mmask16)(~m2), _p0c, d2);
					_p0d = _mm512_mask_add_ps(_p0d, (__mmask16)(~m3), _p0d, d3);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, d0);
					_p1b = _mm512_mask_add_ps(_p1b, m1, _p1b, d1);
					_p1c = _mm512_mask_add_ps(_p1c, m2, _p1c, d2);
					_p1d = _mm512_mask_add_ps(_p1d, m3, _p1d, d3);
				}
				for (; k < nstatesMD32; k += 32)
				{
					const uint32_t m32 = load_mask32(hrow, k >> 3);
					const __mmask16 m0 = (__mmask16)m32;
					const __mmask16 m1 = (__mmask16)(m32 >> 16);
					const __m512 a0 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k]), _aa, _ab);
					const __m512 a1 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k + 16]), _aa, _ab);
					const __m512 b0 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k]), _ba, _bb);
					const __m512 b1 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k + 16]), _ba, _bb);
					const __m512 d0 = _mm512_mul_ps(a0, b0);
					const __m512 d1 = _mm512_mul_ps(a1, b1);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, d0);
					_p0b = _mm512_mask_add_ps(_p0b, (__mmask16)(~m1), _p0b, d1);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, d0);
					_p1b = _mm512_mask_add_ps(_p1b, m1, _p1b, d1);
				}
				for (; k < nstatesMD16; k += 16)
				{
					const __mmask16 m0 = load_mask16(hrow, k >> 3);
					const __m512 a0 = _mm512_fmadd_ps(_mm512_load_ps(&alpha_src[k]), _aa, _ab);
					const __m512 b0 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k]), _ba, _bb);
					const __m512 d0 = _mm512_mul_ps(a0, b0);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, d0);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, d0);
				}
				if (k) {
					prob_hid[0] = horizontal_add_512(_mm512_add_ps(_mm512_add_ps(_p0a, _p0b), _mm512_add_ps(_p0c, _p0d)));
					prob_hid[1] = horizontal_add_512(_mm512_add_ps(_mm512_add_ps(_p1a, _p1b), _mm512_add_ps(_p1c, _p1d)));
				}
#endif
				if (k < nstatesMD8) {
					const __m256 _aa8 = _mm256_set1_ps(alpha_a);
					const __m256 _ab8 = _mm256_set1_ps(alpha_b);
					const __m256 _ba8 = _mm256_set1_ps(beta_a);
					const __m256 _bb8 = _mm256_set1_ps(beta_b);
					__m256 _prob0 = _mm256_setzero_ps(), _prob1 = _mm256_setzero_ps();
					for (; k < nstatesMD8; k += 8)
					{
						const __m256i _mask_curr = _mm256_sllv_epi32(_mm256_set1_epi32((unsigned int)hrow[k >> 3]), _vshift_count);
						const __m256 _mask0 = _mm256_blendv_ps(_one, _zero, _mm256_castsi256_ps(_mask_curr));
						const __m256 _mask1 = _mm256_blendv_ps(_zero, _one, _mm256_castsi256_ps(_mask_curr));
						const __m256 _a = _mm256_fmadd_ps(_mm256_load_ps(&alpha_src[k]), _aa8, _ab8);
						const __m256 _b = _mm256_fmadd_ps(_mm256_load_ps(&beta_ptr[k]), _ba8, _bb8);
						const __m256 _dotprod = _mm256_mul_ps(_a, _b);
						_prob0 = _mm256_add_ps(_prob0, _mm256_mul_ps(_dotprod, _mask0));
						_prob1 = _mm256_add_ps(_prob1, _mm256_mul_ps(_dotprod, _mask1));
					}
					prob_hid[0] += horizontal_add(_prob0);
					prob_hid[1] += horizontal_add(_prob1);
				}
				for (unsigned int offset = nstatesMD8; offset < nstates; ++offset)
				{
					const float av = alpha_a * alpha_src[offset] + alpha_b;
					const float bv = beta_a * beta_ptr[offset] + beta_b;
					prob_hid[C->Hvar.getLsb(l, offset)] += av * bv;
				}
			}

			prob_obs[0] = (prob_hid[0]*C->ee_imp + prob_hid[1]*C->ed_imp);
			prob_obs[1] = (prob_hid[0]*C->ed_imp + prob_hid[1]*C->ee_imp);
			if (!flat[site])
			{
				prob_obs[0] *= HL[2*site+0];
				prob_obs[1] *= HL[2*site+1];
			}
		}
		else
		{
			// Non-flat site: alpha_src is already exact (alpha_a == 1, alpha_b == 0)
			const float * __restrict__ alpha_l = alpha_src;
			std::array<float,2> emit = {Emissions[2*site+0], Emissions[2*site+1]};

			if (l == (n_poly - 1))
			{
				const float fact1 = inv_nstates;
				unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
				const __m512 _next0 = _mm512_set1_ps(emit[0] * fact1);
				const __m512 _next1 = _mm512_set1_ps(emit[1] * fact1);
				__m512 _p0a = _mm512_setzero_ps(), _p0b = _mm512_setzero_ps();
				__m512 _p1a = _mm512_setzero_ps(), _p1b = _mm512_setzero_ps();
				__m512 _sa = _mm512_setzero_ps(), _sb = _mm512_setzero_ps();
				for (; k < nstatesMD32; k += 32)
				{
					const uint32_t m32 = load_mask32(hrow, k >> 3);
					const __mmask16 m0 = (__mmask16)m32;
					const __mmask16 m1 = (__mmask16)(m32 >> 16);
					const __m512 a0 = _mm512_load_ps(&alpha_l[k]);
					const __m512 a1 = _mm512_load_ps(&alpha_l[k + 16]);
					const __m512 bn0 = _mm512_mask_mov_ps(_next0, m0, _next1);
					const __m512 bn1 = _mm512_mask_mov_ps(_next0, m1, _next1);
					_mm512_store_ps(&beta_ptr[k], bn0);
					_mm512_store_ps(&beta_ptr[k + 16], bn1);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, a0);
					_p0b = _mm512_mask_add_ps(_p0b, (__mmask16)(~m1), _p0b, a1);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, a0);
					_p1b = _mm512_mask_add_ps(_p1b, m1, _p1b, a1);
					_sa = _mm512_add_ps(_sa, bn0);
					_sb = _mm512_add_ps(_sb, bn1);
				}
				for (; k < nstatesMD16; k += 16)
				{
					const __mmask16 m0 = load_mask16(hrow, k >> 3);
					const __m512 a0 = _mm512_load_ps(&alpha_l[k]);
					const __m512 bn0 = _mm512_mask_mov_ps(_next0, m0, _next1);
					_mm512_store_ps(&beta_ptr[k], bn0);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, a0);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, a0);
					_sa = _mm512_add_ps(_sa, bn0);
				}
				if (k) {
					prob_hid[0] = horizontal_add_512(_mm512_add_ps(_p0a, _p0b));
					prob_hid[1] = horizontal_add_512(_mm512_add_ps(_p1a, _p1b));
					betaSum = horizontal_add_512(_mm512_add_ps(_sa, _sb));
				}
#endif
				if (k < nstatesMD8) {
					const __m256 _emit0 = _mm256_set1_ps(emit[0]);
					const __m256 _emit1 = _mm256_set1_ps(emit[1]);
					const __m256 _fact1 = _mm256_set1_ps(fact1);
					__m256 _prob0 = _mm256_setzero_ps(), _prob1 = _mm256_setzero_ps(), _sum = _mm256_setzero_ps();
					for (; k < nstatesMD8; k += 8)
					{
						const __m256i _mask_curr = _mm256_sllv_epi32(_mm256_set1_epi32((unsigned int)hrow[k >> 3]), _vshift_count);
						const __m256 _emiss = _mm256_blendv_ps(_emit0, _emit1, _mm256_castsi256_ps(_mask_curr));
						const __m256 _mask0 = _mm256_blendv_ps(_one, _zero, _mm256_castsi256_ps(_mask_curr));
						const __m256 _mask1 = _mm256_blendv_ps(_zero, _one, _mm256_castsi256_ps(_mask_curr));
						const __m256 _alphas = _mm256_load_ps(&alpha_l[k]);
						const __m256 _prob_next = _mm256_mul_ps(_emiss, _fact1);
						_prob0 = _mm256_add_ps(_prob0, _mm256_mul_ps(_alphas, _mask0));
						_prob1 = _mm256_add_ps(_prob1, _mm256_mul_ps(_alphas, _mask1));
						_sum = _mm256_add_ps(_sum, _prob_next);
						_mm256_store_ps(&beta_ptr[k], _prob_next);
					}
					prob_hid[0] += horizontal_add(_prob0);
					prob_hid[1] += horizontal_add(_prob1);
					betaSum += horizontal_add(_sum);
				}
				for (unsigned int offset = nstatesMD8; offset < nstates; ++offset)
				{
					const unsigned char bit = C->Hvar.getLsb(l, offset);
					prob_hid[bit] += alpha_l[offset];
					beta_ptr[offset] = emit[bit] * fact1;
					betaSum += beta_ptr[offset];
				}
			}
			else
			{
				const float base_fact1 = C->t[l] * inv_nstates;
				const float base_fact2 = C->nt[l] / betaSumNext;
				const float fact2 = base_fact2 * beta_a;
				const float fact1 = base_fact2 * beta_b + base_fact1;
				unsigned int k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
				const __m512 _fact1_512 = _mm512_set1_ps(fact1);
				const __m512 _fact2_512 = _mm512_set1_ps(fact2);
				const __m512 _emit0_512 = _mm512_set1_ps(emit[0]);
				const __m512 _emit1_512 = _mm512_set1_ps(emit[1]);
				__m512 _p0a = _mm512_setzero_ps(), _p0b = _mm512_setzero_ps();
				__m512 _p1a = _mm512_setzero_ps(), _p1b = _mm512_setzero_ps();
				__m512 _sa = _mm512_setzero_ps(), _sb = _mm512_setzero_ps();
				for (; k < nstatesMD32; k += 32)
				{
					const uint32_t m32 = load_mask32(hrow, k >> 3);
					const __mmask16 m0 = (__mmask16)m32;
					const __mmask16 m1 = (__mmask16)(m32 >> 16);
					const __m512 e0 = _mm512_mask_mov_ps(_emit0_512, m0, _emit1_512);
					const __m512 e1 = _mm512_mask_mov_ps(_emit0_512, m1, _emit1_512);
					const __m512 b0 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k]), _fact2_512, _fact1_512);
					const __m512 b1 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k + 16]), _fact2_512, _fact1_512);
					const __m512 d0 = _mm512_mul_ps(_mm512_load_ps(&alpha_l[k]), b0);
					const __m512 d1 = _mm512_mul_ps(_mm512_load_ps(&alpha_l[k + 16]), b1);
					const __m512 bn0 = _mm512_mul_ps(b0, e0);
					const __m512 bn1 = _mm512_mul_ps(b1, e1);
					_mm512_store_ps(&beta_ptr[k], bn0);
					_mm512_store_ps(&beta_ptr[k + 16], bn1);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, d0);
					_p0b = _mm512_mask_add_ps(_p0b, (__mmask16)(~m1), _p0b, d1);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, d0);
					_p1b = _mm512_mask_add_ps(_p1b, m1, _p1b, d1);
					_sa = _mm512_add_ps(_sa, bn0);
					_sb = _mm512_add_ps(_sb, bn1);
				}
				for (; k < nstatesMD16; k += 16)
				{
					const __mmask16 m0 = load_mask16(hrow, k >> 3);
					const __m512 e0 = _mm512_mask_mov_ps(_emit0_512, m0, _emit1_512);
					const __m512 b0 = _mm512_fmadd_ps(_mm512_load_ps(&beta_ptr[k]), _fact2_512, _fact1_512);
					const __m512 d0 = _mm512_mul_ps(_mm512_load_ps(&alpha_l[k]), b0);
					const __m512 bn0 = _mm512_mul_ps(b0, e0);
					_mm512_store_ps(&beta_ptr[k], bn0);
					_p0a = _mm512_mask_add_ps(_p0a, (__mmask16)(~m0), _p0a, d0);
					_p1a = _mm512_mask_add_ps(_p1a, m0, _p1a, d0);
					_sa = _mm512_add_ps(_sa, bn0);
				}
				if (k) {
					prob_hid[0] = horizontal_add_512(_mm512_add_ps(_p0a, _p0b));
					prob_hid[1] = horizontal_add_512(_mm512_add_ps(_p1a, _p1b));
					betaSum = horizontal_add_512(_mm512_add_ps(_sa, _sb));
				}
#endif
				if (k < nstatesMD8) {
					const __m256 _emit0 = _mm256_set1_ps(emit[0]);
					const __m256 _emit1 = _mm256_set1_ps(emit[1]);
					const __m256 _fact1 = _mm256_set1_ps(fact1);
					const __m256 _fact2 = _mm256_set1_ps(fact2);
					__m256 _prob0 = _mm256_setzero_ps(), _prob1 = _mm256_setzero_ps(), _sum = _mm256_setzero_ps();
					for (; k < nstatesMD8; k += 8)
					{
						const __m256i _mask_curr = _mm256_sllv_epi32(_mm256_set1_epi32((unsigned int)hrow[k >> 3]), _vshift_count);
						const __m256 _emiss = _mm256_blendv_ps(_emit0, _emit1, _mm256_castsi256_ps(_mask_curr));
						const __m256 _mask0 = _mm256_blendv_ps(_one, _zero, _mm256_castsi256_ps(_mask_curr));
						const __m256 _mask1 = _mm256_blendv_ps(_zero, _one, _mm256_castsi256_ps(_mask_curr));
						const __m256 _prob_curr = _mm256_fmadd_ps(_mm256_load_ps(&beta_ptr[k]), _fact2, _fact1);
						const __m256 _dotprod = _mm256_mul_ps(_mm256_load_ps(&alpha_l[k]), _prob_curr);
						const __m256 _prob_next = _mm256_mul_ps(_prob_curr, _emiss);
						_prob0 = _mm256_add_ps(_prob0, _mm256_mul_ps(_dotprod, _mask0));
						_prob1 = _mm256_add_ps(_prob1, _mm256_mul_ps(_dotprod, _mask1));
						_sum = _mm256_add_ps(_sum, _prob_next);
						_mm256_store_ps(&beta_ptr[k], _prob_next);
					}
					prob_hid[0] += horizontal_add(_prob0);
					prob_hid[1] += horizontal_add(_prob1);
					betaSum += horizontal_add(_sum);
				}
				for (unsigned int offset = nstatesMD8; offset < nstates; ++offset)
				{
					const unsigned char bit = C->Hvar.getLsb(l, offset);
					const float bv = beta_ptr[offset] * fact2 + fact1;
					prob_hid[bit] += alpha_l[offset] * bv;
					beta_ptr[offset] = bv * emit[bit];
					betaSum += beta_ptr[offset];
				}
			}
			beta_a = 1.0f;
			beta_b = 0.0f;
			beta_raw_sum = betaSum;
			cached_X = nullptr;

			prob_hid[0] /= emit[0];
			prob_hid[1] /= emit[1];
			prob_obs[0] = (prob_hid[0]*C->ee_imp + prob_hid[1]*C->ed_imp) * HL[2*site+0];
			prob_obs[1] = (prob_hid[0]*C->ed_imp + prob_hid[1]*C->ee_imp) * HL[2*site+1];
		}
		HP[2*site+0] = prob_obs[0] / (prob_obs[0] + prob_obs[1]);
		HP[2*site+1] = prob_obs[1] / (prob_obs[0] + prob_obs[1]);
		betaSumNext = betaSum;
	}
	// Monomorphic sites
	for (int l = 0 ; l < (int)C->monomorphic_sites.size() ; l ++)
	{
		const unsigned int site = C->monomorphic_sites[l];
		prob_obs[C->major_alleles[site]] = C->ee_imp;
		prob_obs[!C->major_alleles[site]] = C->ed_imp;
		if (!flat[site])
		{
			prob_obs[0] *= HL[2*site+0];
			prob_obs[1] *= HL[2*site+1];
		}
		HP[2*site+0] = prob_obs[0] / (prob_obs[0] + prob_obs[1]);
		HP[2*site+1] = prob_obs[1] / (prob_obs[0] + prob_obs[1]);
	}
}
