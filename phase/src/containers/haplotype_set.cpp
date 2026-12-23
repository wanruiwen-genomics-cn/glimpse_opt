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

#include <math.h>
#include <containers/haplotype_set.h>
#include <atomic>
#include <thread>
#include <cstring>
#include <immintrin.h>

static inline void copy_bytes_fast(void * __restrict__ dst, const void * __restrict__ src, size_t nbytes) {
	unsigned char * __restrict__ d = (unsigned char *)dst;
	const unsigned char * __restrict__ s = (const unsigned char *)src;
#if defined(__AVX512F__)
	if (nbytes <= 64) {
		const __m256i v0 = _mm256_loadu_si256((const __m256i *)s);
		const __m256i v1 = _mm256_loadu_si256((const __m256i *)(s + nbytes - 32));
		_mm256_storeu_si256((__m256i *)d, v0);
		_mm256_storeu_si256((__m256i *)(d + nbytes - 32), v1);
		return;
	}
	if (nbytes <= 128) {
		const __m512i v0 = _mm512_loadu_si512((const __m512i *)s);
		const __m512i v1 = _mm512_loadu_si512((const __m512i *)(s + nbytes - 64));
		_mm512_storeu_si512((__m512i *)d, v0);
		_mm512_storeu_si512((__m512i *)(d + nbytes - 64), v1);
		return;
	}
	if (nbytes <= 2048) {
		size_t off = 0;
		for (; off + 128 <= nbytes; off += 128) {
			const __m512i v0 = _mm512_loadu_si512((const __m512i *)(s + off));
			const __m512i v1 = _mm512_loadu_si512((const __m512i *)(s + off + 64));
			_mm512_storeu_si512((__m512i *)(d + off), v0);
			_mm512_storeu_si512((__m512i *)(d + off + 64), v1);
		}
		if (off + 64 <= nbytes) {
			_mm512_storeu_si512((__m512i *)(d + off), _mm512_loadu_si512((const __m512i *)(s + off)));
		}
		_mm512_storeu_si512((__m512i *)(d + nbytes - 64), _mm512_loadu_si512((const __m512i *)(s + nbytes - 64)));
		return;
	}
#endif
	std::memcpy(d, s, nbytes);
}

static inline void copy_u16_exact(uint16_t * __restrict__ dst, const uint16_t * __restrict__ src, int n) {
	if (n <= 1) {
		if (n == 1) dst[0] = src[0];
	} else if (n <= 4) {
		uint32_t v0, v1;
		std::memcpy(&v0, src, 4); std::memcpy(&v1, src + n - 2, 4);
		std::memcpy(dst, &v0, 4); std::memcpy(dst + n - 2, &v1, 4);
	} else if (n <= 8) {
		uint64_t v0, v1;
		std::memcpy(&v0, src, 8); std::memcpy(&v1, src + n - 4, 8);
		std::memcpy(dst, &v0, 8); std::memcpy(dst + n - 4, &v1, 8);
	} else if (n <= 16) {
		__m128i v0 = _mm_loadu_si128((const __m128i *)src);
		__m128i v1 = _mm_loadu_si128((const __m128i *)(src + n - 8));
		_mm_storeu_si128((__m128i *)dst, v0);
		_mm_storeu_si128((__m128i *)(dst + n - 8), v1);
	} else {
		copy_bytes_fast(dst, src, (size_t)n * sizeof(uint16_t));
	}
}

static inline void copy_u32_exact(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src, int n) {
	if (n <= 1) {
		if (n == 1) dst[0] = src[0];
	} else if (n <= 2) {
		uint64_t v; std::memcpy(&v, src, 8); std::memcpy(dst, &v, 8);
	} else if (n <= 4) {
		uint64_t v0, v1;
		std::memcpy(&v0, src, 8); std::memcpy(&v1, src + n - 2, 8);
		std::memcpy(dst, &v0, 8); std::memcpy(dst + n - 2, &v1, 8);
	} else if (n <= 8) {
		__m128i v0 = _mm_loadu_si128((const __m128i *)src);
		__m128i v1 = _mm_loadu_si128((const __m128i *)(src + n - 4));
		_mm_storeu_si128((__m128i *)dst, v0);
		_mm_storeu_si128((__m128i *)(dst + n - 4), v1);
	} else {
		copy_bytes_fast(dst, src, (size_t)n * sizeof(uint32_t));
	}
}

static inline void copy_pbwt_exact(uint16_t * __restrict__ dst, const uint16_t * __restrict__ src, int n) {
	copy_u16_exact(dst, src, n);
}
static inline void copy_pbwt_exact(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src, int n) {
	copy_u32_exact(dst, src, n);
}
#include "boost/serialization/serialization.hpp"
#include <boost/archive/tmpdir.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include <boost/serialization/base_object.hpp>
#include <boost/serialization/vector.hpp>
#include <objects/genotype.h>


haplotype_set::haplotype_set()
{
	n_tot_sites = 0;
	n_rar_sites = 0;
	n_com_sites = 0;

	n_tot_haps = 0;
	n_tar_haps = 0;
	n_ref_haps = 0;
	n_tar_samples = 0;

	Kinit=1000;
	K=1000;
	Kpbwt=2000;
	nstored=0;
	pbwt_depth = 0;
	pbwt_modulo_cm = 0.0f;
	max_ploidy = 2;
	fploidy=2;
	counter_sel_gf=0;
	counter_gf=0;
	counter_rare_restarts=0;
}

haplotype_set::~haplotype_set()
{
	n_tot_sites = 0;
	n_rar_sites = 0;
	n_com_sites = 0;

	n_tot_haps = 0;
	n_tar_haps = 0;
	n_ref_haps = 0;

	pbwt_depth = 0;
	pbwt_modulo_cm = 0;
}

void haplotype_set::allocate()
{
	n_tot_haps = n_ref_haps + n_tar_haps;

	HvarRef.allocate(n_com_sites, n_ref_haps);
	ShapRef = std::vector < std::vector < int > > (n_ref_haps);
	SvarRef = std::vector < std::vector < int > > (n_tot_sites);

	HvarTar.allocate(n_com_sites, n_tar_haps);
	ShapTar = std::vector < std::vector < int > > (n_tar_haps);
	SvarTar = std::vector < std::vector < int > > (n_tot_sites);
	SindTarGL = std::vector < std::vector < int > > (n_tar_samples);

	list_states = std::vector<std::vector<int>>(n_tar_haps);
}

void haplotype_set::allocate_hap_only()
{
	n_tot_haps = n_ref_haps + n_tar_haps;

	SvarRef = std::vector < std::vector < int > > (n_tot_sites);
	HvarTar.allocate(n_com_sites, n_tar_haps);
	ShapTar = std::vector < std::vector < int > > (n_tar_haps);
	SvarTar = std::vector < std::vector < int > > (n_tot_sites);
	SindTarGL = std::vector < std::vector < int > > (n_tar_samples);

	list_states = std::vector<std::vector<int>>(n_tar_haps);
}

void haplotype_set::initRareTar(const genotype_set & G, const variant_map& M) {
	if (Kinit==0)
	{
		vrb.bullet("No init rare Tar (Kinit=0)");
		return;
	}

	tac.clock();
	stats1D statC_rare;

	std::array<float,3> tmp;
	float sum;
	for (int i = 0 ; i < G.n_ind ; i ++)
	{
		const int ploidy = G.vecG[i]->ploidy;
		const int ploidyP1 = ploidy +1;
		const uint8_t gl_mode = G.vecG[i]->gl_mode;
		const unsigned char * __restrict__ gls = G.vecG[i]->GL.data();
		const unsigned char * __restrict__ gl_esc = G.vecG[i]->GL_esc.data();
		const GLCodec * codec = G.vecG[i]->gl_codec;
		std::vector<bool>& flat = G.vecG[i]->flat;

		//Clear rare alleles
		SindTarGL[i].clear();

		int counter_tot =0;
		size_t gptr = 0, eptr = 0;
		for (int v = 0, vc = 0  ; v < n_tot_sites ; v ++)
		{
			if (flat[v]) continue;

			const unsigned char * g;
			if (gl_mode == 2) {
				const uint8_t c = gls[gptr++];
				g = (c < 255u) ? codec->tbl[c] : (gl_esc + eptr);
				if (c == 255u) eptr += 3;
			} else if (gl_mode == 1) {
				g = gls + gptr;
				gptr += ploidyP1;
			} else {
				g = gls + (size_t)ploidyP1 * v;
			}

			const int maj_gt = 2*major_alleles[v];
			if (!flag_common[v] && !M.vec_pos[v]->LQ)
			{
				if (ploidy == 1)
				{
					const int maj_a = (int)major_alleles[v];
					const int min_a = 1 - maj_a;
					if (g[min_a] <= g[maj_a])
					{
						counter_tot++;
						const float af = M.vec_pos[v]->calt * 1.0f / n_ref_haps;
						const float post0 = unphred[g[0]] * (1.0f - af);
						const float post1 = unphred[g[1]] * af;
						if ((maj_a == 0) ? (post1 > post0) : (post0 > post1)) SindTarGL[i].push_back(v);
					}
				}
				else if (g[1] <= g[maj_gt] || g[2-maj_gt] <= g[maj_gt])
				{
					counter_tot++;
					//let's perform calling
					tmp[0]=unphred[g[0]];
					tmp[1]=unphred[g[1]];
					tmp[2]=unphred[g[2]];

					sum = tmp[0] + tmp[1] + tmp[2];
					tmp[0] /= sum;
					tmp[1] /= sum;
					tmp[2] /= sum;
					const float af = M.vec_pos[v]->calt *1.0 / n_ref_haps;

					tmp[0] *= (1.0f-af)*(1.0f-af);
					tmp[1] *= 2.0f*af*(1.0f-af);
					tmp[2] *= (af * af);

					sum = tmp[0] + tmp[1] + tmp[2];
					tmp[0] /= sum;
					tmp[1] /= sum;
					tmp[2] /= sum;

					if ((tmp[1] + tmp[2-maj_gt] > tmp[maj_gt])) SindTarGL[i].push_back(v);
				}
			}
		}
		statC_rare.push(SindTarGL[i].size());
	}
	vrb.bullet("Init rare Tar [#non-ref gls: " + stb.str(statC_rare.mean()) + "] (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void haplotype_set::initRareTarParallel(const genotype_set & G, const variant_map& M,
		const std::function<void(const std::function<void(int)>&)> & run_par, int nthreads) {
	if (Kinit == 0) {
		vrb.bullet("No init rare Tar (Kinit=0)");
		return;
	}
	if (nthreads <= 1 || G.n_ind < 64) {
		initRareTar(G, M);
		return;
	}
	tac.clock();

	// Precompute rare HQ site prior constants once (avoids n_ind * n_tot_sites redundant checks & float math)
	struct RareSiteInfo {
		int v;
		int maj_gt;
		float af, om;
		float p0, p1, p2;
	};
	std::vector<RareSiteInfo> rare_sites;
	rare_sites.reserve(n_rar_sites);
	const float inv_nref = 1.0f / (float)n_ref_haps;
	for (int v = 0; v < (int)n_tot_sites; ++v) {
		if (!flag_common[v] && !M.vec_pos[v]->LQ) {
			const float af = (float)(M.vec_pos[v]->calt * 1.0 / n_ref_haps);
			const float om = 1.0f - af;
			rare_sites.push_back({v, 2 * (int)major_alleles[v], af, om, om * om, 2.0f * af * om, af * af});
		}
	}
	(void)inv_nref;
	const int n_rare = (int)rare_sites.size();
	const RareSiteInfo * __restrict__ rs = rare_sites.data();
	const int n_ind = G.n_ind;
	std::vector<double> local_sum(nthreads, 0.0);

	run_par([&](int tid) {
		const int i_beg = (int)((long long)tid * n_ind / nthreads);
		const int i_end = (int)((long long)(tid + 1) * n_ind / nthreads);
		double sum_sz = 0.0;
		for (int i = i_beg; i < i_end; ++i) {
			const genotype * gi = G.vecG[i];
			const int ploidy = gi->ploidy;
			const int ploidyP1 = ploidy + 1;
			const uint8_t gl_mode = gi->gl_mode;
			const unsigned char * __restrict__ gls = gi->GL.data();
			const unsigned char * __restrict__ gl_esc = gi->GL_esc.data();
			const GLCodec * codec = gi->gl_codec;
			const std::vector<bool> & flat = gi->flat;
			auto & out = SindTarGL[i];
			out.clear();
			int cur_l = 0;
			size_t gptr = 0, eptr = 0;
			for (int r = 0; r < n_rare; ++r) {
				const int v = rs[r].v;
				if (flat[v]) continue;
				const unsigned char * g;
				if (gl_mode == 2) {
					for (; cur_l < v; ++cur_l) {
						if (!flat[cur_l] && gls[gptr++] == 255u) eptr += 3;
					}
					const uint8_t c = gls[gptr++];
					g = (c < 255u) ? codec->tbl[c] : (gl_esc + eptr);
					if (c == 255u) eptr += 3;
					cur_l = v + 1;
				} else if (gl_mode == 1) {
					for (; cur_l < v; ++cur_l) {
						if (!flat[cur_l]) gptr += ploidyP1;
					}
					g = gls + gptr;
					gptr += ploidyP1;
					cur_l = v + 1;
				} else {
					g = gls + (size_t)ploidyP1 * v;
				}
				const int maj_gt = rs[r].maj_gt;
				if (ploidy == 1) {
					const int maj_a = maj_gt >> 1;
					const int min_a = 1 - maj_a;
					if (g[min_a] <= g[maj_a]) {
						const float post0 = unphred[g[0]] * rs[r].om;
						const float post1 = unphred[g[1]] * rs[r].af;
						if ((maj_a == 0) ? (post1 > post0) : (post0 > post1)) out.push_back(v);
					}
				} else if (g[1] <= g[maj_gt] || g[2 - maj_gt] <= g[maj_gt]) {
					float t0 = unphred[g[0]];
					float t1 = unphred[g[1]];
					float t2 = unphred[g[2]];
					float s = t0 + t1 + t2;
					t0 /= s; t1 /= s; t2 /= s;
					t0 *= rs[r].p0;
					t1 *= rs[r].p1;
					t2 *= rs[r].p2;
					s = t0 + t1 + t2;
					t0 /= s; t1 /= s; t2 /= s;
					const float tmp[3] = {t0, t1, t2};
					if (tmp[1] + tmp[2 - maj_gt] > tmp[maj_gt]) out.push_back(v);
				}
			}
			sum_sz += (double)out.size();
		}
		local_sum[tid] = sum_sz;
	});

	double tot_sz = 0.0;
	for (int t = 0; t < nthreads; ++t) tot_sz += local_sum[t];
	const double mean_sz = (n_ind > 0) ? (tot_sz / n_ind) : 0.0;
	vrb.bullet("Init rare Tar [#non-ref gls: " + stb.str(mean_sz) + "] (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void haplotype_set::updateHaplotypes(const genotype_set & G) {
	tac.clock();

	for (int i = 0 ; i < G.n_ind ; i ++)
	{
		const int ploidy = G.vecG[i]->ploidy;
		const int hapid = tar_ind2hapid[i]; //+ n_ref_haps;

		//Clear rare alleles
		ShapTar[hapid+0].clear();
		if (ploidy > 1)  ShapTar[hapid+1].clear();

		for (int v = 0, vc = 0  ; v < n_tot_sites ; v ++)
		{
			if (flag_common[v])
			{
				HvarTar.set(vc, hapid+0, G.vecG[i]->H0[v]);
				if (ploidy > 1) HvarTar.set(vc, hapid+1, G.vecG[i]->H1[v]);
				vc++;
			}
			else
			{
				if (G.vecG[i]->H0[v] != major_alleles[v]) ShapTar[hapid+0].push_back(v);
				if (ploidy > 1 && G.vecG[i]->H1[v] != major_alleles[v]) ShapTar[hapid+1].push_back(v);
			}
		}
	}
	vrb.bullet("HAP update Tar (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s) ");
}

void haplotype_set::updateHaplotypesParallel(const genotype_set & G, const std::function<void(const std::function<void(int)>&)> & run_par, int nthreads) {
	if (nthreads <= 1 || G.n_ind < 8) {
		updateHaplotypes(G);
		return;
	}
	tac.clock();
	const int n_ind = G.n_ind;
	const int n_com = (int)n_com_sites;
	const int n_tot = (int)n_tot_sites;
	const bool all_diploid = (fploidy == 2);

	run_par([&](int tid) {
		// Part A: HvarTar partitioned by common-site rows (zero false sharing, whole-byte writes)
		const int vc_beg = (int)((long long)tid * n_com / nthreads);
		const int vc_end = (int)((long long)(tid + 1) * n_com / nthreads);
		for (int vc = vc_beg; vc < vc_end; ++vc) {
			const int v = common2tot[vc];
			unsigned char * __restrict__ row = HvarTar.rowBytes(vc);
			if (all_diploid) {
				int i = 0, byte_idx = 0;
				for (; i + 4 <= n_ind; i += 4, ++byte_idx) {
					const genotype * g0 = G.vecG[i + 0];
					const genotype * g1 = G.vecG[i + 1];
					const genotype * g2 = G.vecG[i + 2];
					const genotype * g3 = G.vecG[i + 3];
					row[byte_idx] = (unsigned char)(
						((unsigned char)g0->H0[v] << 7) | ((unsigned char)g0->H1[v] << 6) |
						((unsigned char)g1->H0[v] << 5) | ((unsigned char)g1->H1[v] << 4) |
						((unsigned char)g2->H0[v] << 3) | ((unsigned char)g2->H1[v] << 2) |
						((unsigned char)g3->H0[v] << 1) | ((unsigned char)g3->H1[v] << 0));
				}
				if (i < n_ind) {
					unsigned char b = 0;
					int shift = 7;
					for (; i < n_ind; ++i) {
						b |= (unsigned char)((unsigned char)G.vecG[i]->H0[v] << shift--);
						b |= (unsigned char)((unsigned char)G.vecG[i]->H1[v] << shift--);
					}
					row[byte_idx] = b;
				}
			} else {
				unsigned char b = 0;
				int shift = 7, byte_idx = 0;
				for (int i = 0; i < n_ind; ++i) {
					const genotype * g = G.vecG[i];
					b |= (unsigned char)((unsigned char)g->H0[v] << shift);
					if (--shift < 0) { row[byte_idx++] = b; b = 0; shift = 7; }
					if (g->ploidy > 1) {
						b |= (unsigned char)((unsigned char)g->H1[v] << shift);
						if (--shift < 0) { row[byte_idx++] = b; b = 0; shift = 7; }
					}
				}
				if (shift != 7) row[byte_idx] = b;
			}
		}

		// Part B: ShapTar partitioned by individual (disjoint vectors, zero contention)
		const int i_beg = (int)((long long)tid * n_ind / nthreads);
		const int i_end = (int)((long long)(tid + 1) * n_ind / nthreads);
		for (int i = i_beg; i < i_end; ++i) {
			const genotype * g = G.vecG[i];
			const int ploidy = g->ploidy;
			const int hapid = tar_ind2hapid[i];
			auto & s0 = ShapTar[hapid + 0];
			s0.clear();
			if (ploidy > 1) {
				auto & s1 = ShapTar[hapid + 1];
				s1.clear();
				for (int v = 0; v < n_tot; ++v) {
					if (!flag_common[v]) {
						const bool maj = major_alleles[v];
						if (g->H0[v] != maj) s0.push_back(v);
						if (g->H1[v] != maj) s1.push_back(v);
					}
				}
			} else {
				for (int v = 0; v < n_tot; ++v) {
					if (!flag_common[v]) {
						if (g->H0[v] != major_alleles[v]) s0.push_back(v);
					}
				}
			}
		}
	});
	vrb.bullet("HAP update Tar (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s) ");
}

void haplotype_set::transposeRareRef() {
	tac.clock();

	//Clear previous
	for (int l = 0 ; l < n_tot_sites ; l ++) SvarRef[l].clear();

	//Populate
	for (int h = 0 ; h < n_ref_haps ; h ++)
		for (int r = 0 ; r < ShapRef[h].size() ; r ++)
			SvarRef[ShapRef[h][r]].push_back(h);

	vrb.bullet("RARE transpose Ref (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void haplotype_set::transposeRareTar() {
	tac.clock();

	//Clear previous
	for (int l = 0 ; l < n_tot_sites ; l ++) SvarTar[l].clear();

	//Populate
	for (int h = 0 ; h < n_tar_haps ; h ++)
		for (int r = 0 ; r < ShapTar[h].size() ; r ++)
			SvarTar[ShapTar[h][r]].push_back(h);

	vrb.bullet("RARE transpose Tar (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void haplotype_set::allocatePBWT(const int _pbwt_depth, const float _pbwt_modulo_cm, const variant_map & M, const genotype_set & G, const int _Kinit,const int _Kpbwt)
{
	tac.clock();

	Kinit=_Kinit;
	Kpbwt=_Kpbwt;
	pbwt_depth = _pbwt_depth;
	pbwt_modulo_cm = _pbwt_modulo_cm;

	if (Kpbwt==0 || Kpbwt >= n_ref_haps)
	{
		vrb.bullet("No PBWT allocated (Kpbwt=0 or Kpbwt >= n_ref_haps)");
		return;
	}
	if (n_com_sites_hq == 0)
		vrb.error("The imputation region has no high-quality common variants (SNPs with MAF >= the sparse MAF that do not share a position with the previous record) for the sparse PBWT selection to use. Use a larger region.");

	use_pbwt16 = (n_ref_haps <= 65535);
	if (use_pbwt16) {
		pbwt_array_A16.resize(n_ref_haps);
		pbwt_array_B16.resize(n_ref_haps);
	}
	pbwt_array_A = std::vector < int > (n_ref_haps);
	pbwt_array_B = std::vector < int > (n_ref_haps);
	//n_ref_haps/64 + 1 words cover every position and also pbwt_rank(n_ref_haps)
	pbwt_col_bits = std::vector < uint64_t > (n_ref_haps / 64 + 1);
	pbwt_col_prefix = std::vector < int > (n_ref_haps / 64 + 1);
	pbwt_index = std::vector < int > (n_tar_haps, 0);
	f_k = std::vector<int>(n_tar_haps, 0);
	g_k = std::vector<int>(n_tar_haps, n_ref_haps);

	pbwt_small_A.reserve(n_ref_haps);
	pbwt_small_B.reserve(n_ref_haps);
	pbwt_small_V.reserve(n_ref_haps);
	pbwt_small_index = std::vector<int>(n_tar_haps);
	f_k_small = std::vector<int>(n_tar_haps);
	g_k_small = std::vector<int>(n_tar_haps);
	last_reset = std::vector<int>(n_tar_haps,0);
	last_rare = std::vector<int>(n_tar_haps,0);
	tar_hap = std::vector<unsigned char>(n_tar_haps);

	tar_hapid2ind = std::vector<int> (n_tar_haps);
	int idx_tar_hap=0;
	for(int i = 0 ; i < n_tar_samples ; ++i)
	{
		for (int j =0; j<tar_ploidy[i]; ++j)
		{
			tar_hapid2ind[idx_tar_hap]=i;
			//cond_haps_per_hap[idx_tar_hap]=Kinit/tar_ploidy[i];
			++idx_tar_hap;
		}
	}
	std::iota(pbwt_array_A.begin(),pbwt_array_A.end(),0);
	pack3init();

	if (Ypacked.size() ==0) build_sparsePBWT(M);

	cm_pos = std::vector<float>(n_tot_sites);
	for (int i=0; i<n_tot_sites; ++i)
		cm_pos[i] = std::max(0.0f,(float)M.vec_pos[i]->cm);

	float length = cm_pos.back() - cm_pos[0];
	if ((length / pbwt_modulo_cm) * 2 * pbwt_depth < Kpbwt)
	{
		while ((length / pbwt_modulo_cm) * 2 * pbwt_depth < Kpbwt && pbwt_modulo_cm>0.02) pbwt_modulo_cm/=2;
		vrb.warning("Small imputation region in cM detected (for Kpbwt parameter): changing PBWT modulo parameter to: " + std::to_string(pbwt_modulo_cm) + " cM");
	}

	pbwt_grp.clear();
	pbwt_stored = std::vector<bool>(n_com_sites_hq,false);
	for (int l_hq = 0,l_all = 0, src = 0, tar = 0; l_all < n_com_sites ; l_all ++)
	{
		const int k = common2tot[l_all];
		if (M.vec_pos[k]->LQ) continue;
		const int tmp = (int)round(cm_pos[k] / pbwt_modulo_cm);
		if (src != tmp)
		{
			src = tmp;
			if (l_hq > 0) pbwt_grp.push_back(l_hq);
		}
		++l_hq;
	}
	if  (pbwt_grp.empty() || pbwt_grp.back() < n_com_sites_hq) pbwt_grp.push_back(n_com_sites_hq);
	nstored = pbwt_grp.size();

	K=pbwt_depth;
	if (use_pbwt16) {
		pbwt_states.clear();
		pbwt_states16.assign(n_tar_samples, std::vector<std::vector<uint16_t>>());
		for (int i = 0; i < n_tar_samples; ++i) {
			pbwt_states16[i].resize(K);
			for (int j = 0; j < K; ++j)
				pbwt_states16[i][j].reserve(tar_ploidy[i]*nstored*2);
		}
	} else {
		pbwt_states16.clear();
		pbwt_states.assign(n_tar_samples, std::vector<std::vector<int>>());
		for (int i = 0; i < n_tar_samples; ++i) {
			pbwt_states[i].resize(K);
			for (int j = 0; j < K; ++j)
				pbwt_states[i][j].reserve(tar_ploidy[i]*nstored*2);
		}
	}
	vrb.bullet("Size PBWT (" + stb.str(Ypacked.size()/(1024*1024)) + " Mb) / pbwt-depth=" +  std::to_string(K) + " / n_stored=" + std::to_string(nstored));
}

void haplotype_set::matchHapsFromCompressedPBWTSmall(const variant_map & M, const bool main_iteration)
{
	if (Kpbwt==0 || Kpbwt >= n_ref_haps)
	{
		vrb.bullet("No PBWT selection (Kpbwt=0 or Kpbwt >= n_ref_haps)");
		return;
	}

	tac.clock();
	const unsigned char* pY = &Ypacked[0];

	std::fill(last_reset.begin(),last_reset.end(),0);
	std::fill(last_rare.begin(),last_rare.end(),0);
	if (use_pbwt16) {
		std::iota(pbwt_array_A16.begin(), pbwt_array_A16.end(), (uint16_t)0);
	} else {
		std::iota(pbwt_array_A.begin(),pbwt_array_A.end(),0);
	}
	stats1D nrare;

	std::fill(pbwt_stored.begin(), pbwt_stored.end(), false);
	for (int idx = 0, loffset=0; idx < pbwt_grp.size(); ++idx)
	{
		const int state = rng.getInt(loffset,pbwt_grp[idx]-1);
		pbwt_stored[state] = true;
		loffset=pbwt_grp[idx];
	}

	for (int e = 0 ; e < n_tar_haps ; e ++)
	{
		f_k[e] = 0;
		g_k[e] = n_ref_haps;
		pbwt_index[e] = rng.getInt(0,n_ref_haps-1);
	}
	if (use_pbwt16) {
		for (int e = 0 ; e < n_tar_samples ; e ++)
			for (int j = 0; j<K; ++j) pbwt_states16[e][j].clear();
	} else {
		for (int e = 0 ; e < n_tar_samples ; e ++)
			for (int j = 0; j<K; ++j) pbwt_states[e][j].clear();
	}

	int ref_rac_l_com=0, prev_ref_rac_l_com=0;
	int ref_rac_l_rare=0, prev_ref_rac_l_rare=0;

	length_sel_mod.clear();
	length_sel_gf.clear();
	length_sel_gf_rare.clear();
	counter_gf=0;
	counter_sel_gf=0;
	counter_rare_restarts=0;
	int l_hq=0;
	int last_k=-1; int l_all=0;
	if (use_pbwt16) {
		for (int k = 0 ; k < n_tot_sites ; k ++)
		{
			if (M.vec_pos[k]->LQ)
			{
				l_all+=flag_common[k];
				continue;
			}

			if (flag_common[k])
			{
				if (A_small_idx[l_hq].size() > 0 && !(last_k>=0 && flag_common[last_k])) init_common16(k,l_hq, prev_ref_rac_l_com);
				ref_rac_l_com = M.vec_pos[k]->cref;
				read_full_pbwt_av16(pY, ref_rac_l_com);
				select_common_pd_fg16(k, l_hq, l_all, ref_rac_l_com,prev_ref_rac_l_com);
				prev_ref_rac_l_com=ref_rac_l_com;
				++l_all; ++l_hq;
			}
			else
			{
				if (last_k<0 || flag_common[last_k]) init_rare16(M,k,l_hq);
				ref_rac_l_rare = major_alleles[k] ? M.vec_pos[k]->cref : A_small_idx[l_hq].size()-M.vec_pos[k]->calt;
				read_small_pbwt_av(pY, ref_rac_l_rare,rareTarHaps.size());
				select_rare_pd_fg(k, ref_rac_l_rare);
				prev_ref_rac_l_rare=ref_rac_l_rare;
			}
			last_k = k;
		}
	} else {
	for (int k = 0 ; k < n_tot_sites ; k ++)
	{
		if (M.vec_pos[k]->LQ)
		{
			l_all+=flag_common[k];
			continue;
		}

		if (flag_common[k])
		{
			if (A_small_idx[l_hq].size() > 0 && !(last_k>=0 && flag_common[last_k])) init_common(k,l_hq, prev_ref_rac_l_com);
			ref_rac_l_com = M.vec_pos[k]->cref;
			read_full_pbwt_av(pY, ref_rac_l_com);
			select_common_pd_fg(k, l_hq, l_all, ref_rac_l_com,prev_ref_rac_l_com);
			prev_ref_rac_l_com=ref_rac_l_com;
			++l_all; ++l_hq;
		}
		else
		{
			if (last_k<0 || flag_common[last_k]) init_rare(M,k,l_hq);
			ref_rac_l_rare = major_alleles[k] ? M.vec_pos[k]->cref : A_small_idx[l_hq].size()-M.vec_pos[k]->calt;
			read_small_pbwt_av(pY, ref_rac_l_rare,rareTarHaps.size());
			select_rare_pd_fg(k, ref_rac_l_rare);
			prev_ref_rac_l_rare=ref_rac_l_rare;
		}
		last_k = k;
	}
	}

	vrb.bullet("sparsePBWT selection (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
	//vrb.bullet("Nrare: " + to_string(nrare.mean()) + " / Rare restarts: " + to_string(counter_rare_restarts/(1.0*n_tar_samples)));
	//vrb.bullet(to_string(length_sel_mod.mean()) + " cM / count_sel_gf: " + to_string(counter_sel_gf/(1.0*n_tar_samples)) + " / " + to_string(length_sel_gf.mean()) + " cM / count_sel_gf_rare: " + to_string(length_sel_gf_rare.mean()));
}

template <typename PbwtIdxT>
void haplotype_set::matchHapsFromCompressedPBWTSmallParallelImpl(const variant_map & M, const bool main_iteration, const std::function<void(const std::function<void(int)>&)> & run_par, int nthreads)
{
	tac.clock();
	// Perform all RNG calls identically on main thread before parallel haplotype slicing (100% bit-exact)
	std::fill(pbwt_stored.begin(), pbwt_stored.end(), false);
	for (int idx = 0, loffset = 0; idx < (int)pbwt_grp.size(); ++idx)
	{
		const int state = rng.getInt(loffset, pbwt_grp[idx] - 1);
		pbwt_stored[state] = true;
		loffset = pbwt_grp[idx];
	}
	for (int e = 0; e < (int)n_tar_haps; ++e)
		pbwt_index[e] = rng.getInt(0, n_ref_haps - 1);

	const int n_ref = (int)n_ref_haps;
	const int n_tot = (int)n_tot_sites;
	const int n_col_words = n_ref / 64 + 1;
	const int K_local = K;
	const float half_mod = pbwt_modulo_cm / 2.0f;
	const float fifth_mod = pbwt_modulo_cm / 5.0f;
	const unsigned char * const Ybase = Ypacked.data();

	// For huge UKB-scale reference panels (Nrh > 65535), scale P by n_tar_haps relative to n_ref
	// so large cohorts saturate all cores while small cohorts avoid redundant Ypacked decode bandwidth.
	int P;
	if constexpr (sizeof(PbwtIdxT) == 2) {
		P = std::min(nthreads, std::max(1, (int)n_tar_samples / 8));
	} else {
		const int haps_per_worker = std::max(16, n_ref / 512);
		P = std::min(nthreads, std::max(1, (int)n_tar_haps / haps_per_worker));
		P = std::min(P, std::max(1, (int)n_tar_samples));
	}

	size_t max_ns = 0;
	for (const auto & v : A_small_idx)
		if (v.size() > max_ns) max_ns = v.size();

	run_par([&](int tid) {
		if (tid >= P) return;
		const int s_beg = (int)((long long)tid * n_tar_samples / P);
		const int s_end = (int)((long long)(tid + 1) * n_tar_samples / P);
		if (s_beg >= s_end) return;
		const int h_beg = tar_ind2hapid[s_beg];
		const int h_end = (s_end < (int)n_tar_samples) ? tar_ind2hapid[s_end] : (int)n_tar_haps;
		const int n_lh = h_end - h_beg;

		if constexpr (sizeof(PbwtIdxT) == 2) {
			for (int s = s_beg; s < s_end; ++s)
				for (int j = 0; j < K_local; ++j)
					pbwt_states16[s][j].clear();
		} else {
			for (int s = s_beg; s < s_end; ++s)
				for (int j = 0; j < K_local; ++j)
					pbwt_states[s][j].clear();
		}

		// Per-worker PBWT state (uint16_t for <=65535 haps, uint32_t for UKB-scale >65535 haps)
		std::vector<PbwtIdxT> A_arr(n_ref), B_arr(n_ref);
		std::iota(A_arr.begin(), A_arr.end(), (PbwtIdxT)0);
		std::vector<uint64_t> col_bits(n_col_words, 0);
		std::vector<int> col_prefix(n_col_words, 0);
		std::vector<int> sm_A, sm_B, sm_V, r_haps;
		sm_A.reserve(max_ns); sm_B.reserve(max_ns); sm_V.reserve(max_ns + 1);

		std::vector<int> l_idx(n_lh), l_fk(n_lh, 0), l_gk(n_lh, n_ref);
		std::vector<int> l_last_reset(n_lh, 0), l_last_rare(n_lh, 0);
		std::vector<int> l_sm_idx(n_lh, 0), l_fk_sm(n_lh, 0), l_gk_sm(n_lh, 0);
		std::vector<unsigned char> l_thap(n_lh, 0);
		for (int i = 0; i < n_lh; ++i) l_idx[i] = pbwt_index[h_beg + i];

		auto rank_fn = [&](const int x) -> int {
			const int w = x >> 6;
			return col_prefix[w] + __builtin_popcountll(col_bits[w] & ((1ULL << (x & 63)) - 1));
		};
		auto count_lt = [](const int * __restrict__ sm, const int ns, const int val) -> int {
			if (ns <= 8) {
				int c = 0;
				while (c < ns && sm[c] < val) ++c;
				return c;
			}
			return (int)(std::lower_bound(sm, sm + ns, val) - sm);
		};
		auto selK = [&](const int li, const int ref_rac_l, const std::vector<PbwtIdxT> & arr, const unsigned char a) {
			const int sample = tar_hapid2ind[h_beg + li];
			const int p_idx = l_idx[li];
			int nh_up = 0, nh_down = 0;
			const int d_up = p_idx - l_fk[li];
			const int d_down = l_gk[li] - p_idx;
			if (d_up < K_local && d_down < K_local) { nh_up = d_up; nh_down = d_down; }
			else if (d_up >= K_local && d_down >= K_local) { nh_up = K_local; nh_down = K_local; }
			else if (d_up < K_local) nh_down += K_local - d_up;
			else nh_up += K_local - d_down;
			const int max_hh = std::max(nh_up, nh_down);
			if constexpr (sizeof(PbwtIdxT) == 2) {
				auto & st = pbwt_states16[sample];
				for (int o = 0, od = 0, ou = 0; o < max_hh; ++o) {
					if (od < nh_down) {
						const int idx = p_idx + od;
						if (idx < n_ref && ((idx >= ref_rac_l) == a)) { st[o].push_back((uint16_t)arr[idx]); ++od; }
					}
					if (ou < nh_up) {
						const int idx = p_idx - (ou + 1);
						if (idx >= 0 && ((idx >= ref_rac_l) == a)) { st[o].push_back((uint16_t)arr[idx]); ++ou; }
					}
				}
			} else {
				auto & st = pbwt_states[sample];
				for (int o = 0, od = 0, ou = 0; o < max_hh; ++o) {
					if (od < nh_down) {
						const int idx = p_idx + od;
						if (idx < n_ref && ((idx >= ref_rac_l) == a)) { st[o].push_back((int)arr[idx]); ++od; }
					}
					if (ou < nh_up) {
						const int idx = p_idx - (ou + 1);
						if (idx >= 0 && ((idx >= ref_rac_l) == a)) { st[o].push_back((int)arr[idx]); ++ou; }
					}
				}
			}
		};

		const unsigned char * pY = Ybase;
		int ref_rac_l_com = 0, prev_ref_rac_l_com = 0;
		int l_hq = 0, last_k = -1, l_all = 0;

		for (int k = 0; k < n_tot; ++k) {
			if (M.vec_pos[k]->LQ) {
				l_all += flag_common[k];
				continue;
			}
			if (flag_common[k]) {
				// init_common
				if (!A_small_idx[l_hq].empty() && !(last_k >= 0 && flag_common[last_k])) {
					const auto & sm_vec = A_small_idx[l_hq];
					const int ns = (int)sm_vec.size();
					const int * __restrict__ sm = sm_vec.data();
					const int prev_c2t = common2tot[l_hq - 1];
					const float prev_cm = cm_pos[prev_c2t];
					int j = 0;
					const int nr = (int)r_haps.size();
					for (int li = 0; li < n_lh; ++li) {
						int f_dash, g_dash, idx;
						if (j < nr && li == r_haps[j]) {
							idx = n_ref - ns + l_sm_idx[li];
							f_dash = (l_last_reset[li] >= l_last_rare[li]) ? 0 : (n_ref - ns + l_fk_sm[li]);
							g_dash = n_ref - ns + l_gk_sm[li];
							if (g_dash <= f_dash) {
								selK(li, prev_ref_rac_l_com, A_arr, l_thap[li]);
								f_dash = 0; g_dash = n_ref; l_last_reset[li] = k - 1;
							}
							++j;
						} else {
							idx = l_idx[li] - count_lt(sm, ns, l_idx[li]);
							f_dash = l_fk[li] - count_lt(sm, ns, l_fk[li]);
							g_dash = l_gk[li] - count_lt(sm, ns, l_gk[li]);
							if (g_dash <= f_dash) {
								if (prev_cm - cm_pos[l_last_reset[li]] > fifth_mod)
									selK(li, prev_ref_rac_l_com, A_arr, l_thap[li]);
								f_dash = 0; g_dash = n_ref - ns; l_last_reset[li] = prev_c2t;
							}
						}
						l_idx[li] = idx; l_fk[li] = f_dash; l_gk[li] = g_dash;
					}
					const PbwtIdxT * __restrict__ srcA = A_arr.data();
					PbwtIdxT * __restrict__ dstB = B_arr.data();
					int n_kept = sm[0];
					if (n_kept > 0) copy_pbwt_exact(dstB, srcA, n_kept);
					for (int i = 0; i < ns; ++i) {
						const int gap_start = sm[i] + 1;
						const int gap_end = (i + 1 < ns) ? sm[i + 1] : n_ref;
						const int len = gap_end - gap_start;
						if (len > 0) copy_pbwt_exact(dstB + n_kept, srcA + gap_start, len);
						n_kept += len;
					}
					for (int i = 0; i < ns; ++i) dstB[n_kept + i] = (PbwtIdxT)sm_A[i];
					B_arr.swap(A_arr);
				}

				// read_full_pbwt_av
				ref_rac_l_com = M.vec_pos[k]->cref;
				{
					int u = 0, v = ref_rac_l_com, m = 0;
					const PbwtIdxT * __restrict__ A = A_arr.data();
					PbwtIdxT * __restrict__ B = B_arr.data();
					uint64_t * __restrict__ bits = col_bits.data();
					int * __restrict__ pref = col_prefix.data();
					std::memset(bits, 0, (size_t)n_col_words * sizeof(uint64_t));
					pref[0] = 0;
					while (m < n_ref) {
						unsigned char z = *pY++;
						const int n = p3decode[z & 0x7f];
						const int mm = m + n;
						const int base_v = v - ref_rac_l_com;
						if (z & 0x80) {
							copy_pbwt_exact(B + v, A + m, n);
							v += n;
							for (int w = (m >> 6) + 1; (w << 6) <= mm; ++w) pref[w] = base_v + ((w << 6) - m);
							const int w0 = m >> 6, w1 = (mm - 1) >> 6;
							const uint64_t mask0 = ~0ULL << (m & 63), mask1 = ~0ULL >> (63 - ((mm - 1) & 63));
							if (w0 == w1) bits[w0] |= mask0 & mask1;
							else {
								bits[w0] |= mask0;
								for (int w = w0 + 1; w < w1; ++w) bits[w] = ~0ULL;
								bits[w1] |= mask1;
							}
						} else {
							copy_pbwt_exact(B + u, A + m, n);
							u += n;
							for (int w = (m >> 6) + 1; (w << 6) <= mm; ++w) pref[w] = base_v;
						}
						m = mm;
					}
					B_arr.swap(A_arr);
				}

				// select_common_pd_fg for [h_beg, h_end)
				{
					const bool stored = pbwt_stored[l_hq];
					const unsigned char * __restrict__ hrow = HvarTar.rowBytes(l_all);
					const float cm_prev = (k > 0) ? cm_pos[k - 1] : 0.0f;
					for (int li = 0; li < n_lh; ++li) {
						const int htr = h_beg + li;
						bool reset = false;
						const unsigned char prev_hap = l_thap[li];
						const unsigned char th = (hrow[htr >> 3] >> (7 - (htr & 7))) & 1;
						l_thap[li] = th;

						const int v_idx = rank_fn(l_idx[li]);
						const int v_f = rank_fn(l_fk[li]);
						const int v_g = rank_fn(l_gk[li]);
						int idx = th ? (ref_rac_l_com + v_idx) : (l_idx[li] - v_idx);
						int f_dash = th ? (ref_rac_l_com + v_f) : (l_fk[li] - v_f);
						int g_dash = th ? (ref_rac_l_com + v_g) : (l_gk[li] - v_g);

						if (g_dash <= f_dash) {
							if (stored || cm_prev - cm_pos[l_last_reset[li]] > half_mod)
								selK(li, prev_ref_rac_l_com, B_arr, prev_hap);
							f_dash = th ? ref_rac_l_com : 0;
							g_dash = th ? n_ref : ref_rac_l_com;
							l_last_reset[li] = k;
							reset = true;
						}
						l_idx[li] = idx;
						l_fk[li] = f_dash;
						l_gk[li] = g_dash;
						if (!reset && stored) {
							selK(li, ref_rac_l_com, A_arr, th);
							l_fk[li] = th ? ref_rac_l_com : 0;
							l_gk[li] = th ? n_ref : ref_rac_l_com;
							l_last_reset[li] = k;
						}
					}
				}
				prev_ref_rac_l_com = ref_rac_l_com;
				++l_all; ++l_hq;
			} else {
				// init_rare
				if (last_k < 0 || flag_common[last_k]) {
					const auto & sm_vec = A_small_idx[l_hq];
					const int ns = (int)sm_vec.size();
					const int * __restrict__ sm = sm_vec.data();
					sm_A.resize(ns);
					for (int i = 0; i < ns; ++i) sm_A[i] = (int)A_arr[sm[i]];
					sm_B.resize(ns);
					sm_V.resize(ns + 1);
					r_haps.clear();
					if (ns > 0) {
						for (int kk = k; kk < n_tot; ++kk) {
							if (M.vec_pos[kk]->LQ) continue;
							if (flag_common[kk]) break;
							const auto & sv = SvarTar[kk];
							if (sv.empty()) continue;
							auto it = std::lower_bound(sv.begin(), sv.end(), h_beg);
							for (; it != sv.end() && *it < h_end; ++it)
								r_haps.push_back(*it - h_beg);
						}
						std::sort(r_haps.begin(), r_haps.end());
						r_haps.erase(std::unique(r_haps.begin(), r_haps.end()), r_haps.end());
						for (int li : r_haps) {
							int f_dash = count_lt(sm, ns, l_fk[li]);
							int g_dash = count_lt(sm, ns, l_gk[li]);
							if (g_dash <= f_dash) { f_dash = 0; g_dash = ns; l_last_reset[li] = k; }
							l_sm_idx[li] = count_lt(sm, ns, l_idx[li]);
							l_fk_sm[li] = f_dash;
							l_gk_sm[li] = g_dash;
						}
					}
				}
				// read_small_pbwt_av
				const int ref_rac_l_rare = major_alleles[k] ? (int)M.vec_pos[k]->cref : ((int)A_small_idx[l_hq].size() - (int)M.vec_pos[k]->calt);
				const bool update_v = !r_haps.empty();
				{
					const int size_a = (int)sm_A.size();
					int u = 0, v = ref_rac_l_rare, m = 0;
					int * occ[2] = {&u, &v};
					const int * __restrict__ A = sm_A.data();
					int * __restrict__ B = sm_B.data();
					sm_V[0] = 0;
					while (m < size_a) {
						unsigned char z = *pY++;
						const int n = p3decode[z & 0x7f];
						z >>= 7;
						const int mm = m + n;
						int & dst_off = *occ[z];
						copy_u32_exact((uint32_t*)(B + dst_off), (const uint32_t*)(A + m), n);
						if (update_v) {
							if (z) std::iota(sm_V.begin() + m + 1, sm_V.begin() + mm + 1, v - ref_rac_l_rare + 1);
							else std::fill(sm_V.begin() + m + 1, sm_V.begin() + mm + 1, v - ref_rac_l_rare);
						}
						m = mm;
						dst_off += n;
					}
					sm_B.swap(sm_A);
				}
				// select_rare_pd_fg for local r_haps
				if (update_v) {
					const int n_haps_small = (int)sm_A.size();
					const int n_tar_rare = (int)r_haps.size();
					int id_rare = 0;
					const auto & sv = SvarTar[k];
					auto it = std::lower_bound(sv.begin(), sv.end(), h_beg);
					for (; it != sv.end() && *it < h_end; ++it) {
						const int li = *it - h_beg;
						l_last_rare[li] = k;
						const int sidx = ref_rac_l_rare + sm_V[l_sm_idx[li]];
						int f_dash = ref_rac_l_rare + sm_V[l_fk_sm[li]];
						int g_dash = ref_rac_l_rare + sm_V[l_gk_sm[li]];
						if (g_dash <= f_dash) { f_dash = ref_rac_l_rare; g_dash = n_haps_small; l_last_reset[li] = k; }
						l_sm_idx[li] = sidx; l_fk_sm[li] = f_dash; l_gk_sm[li] = g_dash;
						while (id_rare < n_tar_rare && r_haps[id_rare] < li) {
							const int li2 = r_haps[id_rare];
							const int sidx2 = l_sm_idx[li2] - sm_V[l_sm_idx[li2]];
							int fd2 = l_fk_sm[li2] - sm_V[l_fk_sm[li2]];
							int gd2 = l_gk_sm[li2] - sm_V[l_gk_sm[li2]];
							if (gd2 <= fd2) { fd2 = 0; gd2 = ref_rac_l_rare; l_last_reset[li2] = k; }
							l_sm_idx[li2] = sidx2; l_fk_sm[li2] = fd2; l_gk_sm[li2] = gd2;
							++id_rare;
						}
						++id_rare;
					}
					while (id_rare < n_tar_rare) {
						const int li2 = r_haps[id_rare];
						const int sidx2 = l_sm_idx[li2] - sm_V[l_sm_idx[li2]];
						int fd2 = l_fk_sm[li2] - sm_V[l_fk_sm[li2]];
						int gd2 = l_gk_sm[li2] - sm_V[l_gk_sm[li2]];
						if (gd2 <= fd2) { fd2 = 0; gd2 = ref_rac_l_rare; l_last_reset[li2] = k; }
						l_sm_idx[li2] = sidx2; l_fk_sm[li2] = fd2; l_gk_sm[li2] = gd2;
						++id_rare;
					}
				}
			}
			last_k = k;
		}
	});

	vrb.bullet("sparsePBWT selection (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void haplotype_set::matchHapsFromCompressedPBWTSmallParallel(const variant_map & M, const bool main_iteration, const std::function<void(const std::function<void(int)>&)> & run_par, int nthreads)
{
	if (Kpbwt == 0 || Kpbwt >= (int)n_ref_haps)
	{
		vrb.bullet("No PBWT selection (Kpbwt=0 or Kpbwt >= n_ref_haps)");
		return;
	}
	if (nthreads <= 1 || n_tar_samples < 8)
	{
		matchHapsFromCompressedPBWTSmall(M, main_iteration);
		return;
	}
	if (use_pbwt16)
		matchHapsFromCompressedPBWTSmallParallelImpl<uint16_t>(M, main_iteration, run_par, nthreads);
	else
		matchHapsFromCompressedPBWTSmallParallelImpl<uint32_t>(M, main_iteration, run_par, nthreads);
}

void haplotype_set::read_full_pbwt_av16(const unsigned char*& pY, const int ref_rac_l)
{
	int u = 0;
	int v = ref_rac_l;
	int m = 0;
	const int size_a = n_ref_haps;
	const uint16_t * __restrict__ A = pbwt_array_A16.data();
	uint16_t * __restrict__ B = pbwt_array_B16.data();
	uint64_t* __restrict__ bits = pbwt_col_bits.data();
	int* __restrict__ prefix = pbwt_col_prefix.data();
	std::memset(bits, 0, pbwt_col_bits.size() * sizeof(uint64_t));
	prefix[0] = 0;
	while (m < size_a)
	{
		const unsigned char z = *pY++;
		const int n = p3decode[z & 0x7f];
		const int mm = m + n;
		const int base_v = v - ref_rac_l;
		if (z & 0x80)
		{
			copy_u16_exact(B + v, A + m, n);
			v += n;
			for (int w = (m >> 6) + 1; (w << 6) <= mm; ++w) prefix[w] = base_v + ((w << 6) - m);
			const int w0 = m >> 6, w1 = (mm - 1) >> 6;
			const uint64_t mask0 = ~0ULL << (m & 63), mask1 = ~0ULL >> (63 - ((mm - 1) & 63));
			if (w0 == w1) bits[w0] |= mask0 & mask1;
			else
			{
				bits[w0] |= mask0;
				for (int w = w0 + 1; w < w1; ++w) bits[w] = ~0ULL;
				bits[w1] |= mask1;
			}
		}
		else
		{
			copy_u16_exact(B + u, A + m, n);
			u += n;
			for (int w = (m >> 6) + 1; (w << 6) <= mm; ++w) prefix[w] = base_v;
		}
		m = mm;
	}
	pbwt_array_B16.swap(pbwt_array_A16);
}

void haplotype_set::select_common_pd_fg16(const int k, const int l_hq, const int l_all, const int ref_rac_l, const int prev_ref_rac_l)
{
	for (int htr = 0 ; htr < n_tar_haps ; htr ++)
	{
		bool reset = false;
		int f_dash, g_dash, idx;
		const unsigned char prev_hap = tar_hap[htr];
		tar_hap[htr] = HvarTar.get(l_all,htr);

		const int v_idx = pbwt_rank(pbwt_index[htr]);
		const int v_f = pbwt_rank(f_k[htr]);
		const int v_g = pbwt_rank(g_k[htr]);
		idx = tar_hap[htr] * (ref_rac_l + v_idx) + (1-tar_hap[htr]) * (pbwt_index[htr] - v_idx);
		f_dash = tar_hap[htr] * (ref_rac_l + v_f) + (1-tar_hap[htr]) * (f_k[htr] - v_f);
		g_dash = tar_hap[htr] * (ref_rac_l + v_g) + (1-tar_hap[htr]) * (g_k[htr] - v_g);

		if (g_dash <= f_dash)
		{
			++counter_gf;
			if (pbwt_stored[l_hq] || cm_pos[k-1] - cm_pos[last_reset[htr]] > pbwt_modulo_cm/2.0f)
			{
				counter_sel_gf++;
				selectK16(htr, k-1, prev_ref_rac_l, pbwt_array_B16, K, prev_hap);
				length_sel_gf.push(cm_pos[k-1] - cm_pos[last_reset[htr]]);
			}
			f_dash = tar_hap[htr] * ref_rac_l;
			g_dash = tar_hap[htr] * n_ref_haps + (1-tar_hap[htr])*ref_rac_l;
			last_reset[htr] = k;
			reset=true;
		}

		pbwt_index[htr] = idx;
		f_k[htr] = f_dash;
		g_k[htr] = g_dash;

		if (!reset && pbwt_stored[l_hq])
		{
			selectK16(htr, k, ref_rac_l, pbwt_array_A16, K, tar_hap[htr]);
			length_sel_mod.push(cm_pos[k] - cm_pos[last_reset[htr]]);
			f_k[htr] = tar_hap[htr] * ref_rac_l;
			g_k[htr] = tar_hap[htr] * n_ref_haps + (1-tar_hap[htr])*ref_rac_l;
			last_reset[htr] = k;
		}
	}
}

void haplotype_set::init_common16(const int k, const int l, const int prev_ref_rac_l_com)
{
	if (A_small_idx[l].size() <= 0) return;

	int j=0;
	for (int htr=0; htr<n_tar_haps; ++htr)
	{
		int f_dash, g_dash, idx;
		if (j<rareTarHaps.size() && htr==rareTarHaps[j])
		{
			idx = n_ref_haps - A_small_idx[l].size() + pbwt_small_index[rareTarHaps[j]];
			f_dash = last_reset[htr] >= last_rare[htr] ? 0 : n_ref_haps - A_small_idx[l].size() + f_k_small[rareTarHaps[j]];
			g_dash = n_ref_haps - A_small_idx[l].size() + g_k_small[rareTarHaps[j]];

			if(g_dash <= f_dash)
			{
				counter_sel_gf++;
				selectK16(htr, common2tot[l-1], prev_ref_rac_l_com, pbwt_array_A16, K, tar_hap[htr]);
				length_sel_gf.push(cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]]);

				f_dash = 0;
				g_dash = n_ref_haps;
				last_reset[htr] = k-1;
			}
			++j;
		}
		else
		{
			auto lower0 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), f_k[htr]);
			auto lower1 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), g_k[htr]);
			auto lower2 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), pbwt_index[htr]);

			idx = pbwt_index[htr] - std::distance(A_small_idx[l].begin(), lower2);
			f_dash = f_k[htr] - std::distance(A_small_idx[l].begin(), lower0);
			g_dash = g_k[htr] - std::distance(A_small_idx[l].begin(), lower1);

			if(g_dash <= f_dash)
			{
				counter_sel_gf++;
				if (cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]] > pbwt_modulo_cm/5.0f)
				{
					counter_sel_gf++;
					selectK16(htr, common2tot[l-1], prev_ref_rac_l_com, pbwt_array_A16, K, tar_hap[htr]);
					length_sel_gf.push(cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]]);
				}
				f_dash = 0;
				g_dash = n_ref_haps - A_small_idx[l].size();
				last_reset[htr] = common2tot[l-1];
			}
		}

		pbwt_index[htr] = idx;
		f_k[htr] = f_dash;
		g_k[htr] = g_dash;
	}
	const std::vector<int>& small_idx = A_small_idx[l];
	const int n_small = small_idx.size();
	uint16_t* A = pbwt_array_A16.data();
	int n_kept = small_idx[0];
	for (int i = 0; i < n_small; ++i)
	{
		const int gap_start = small_idx[i] + 1;
		const int gap_end = (i + 1 < n_small) ? small_idx[i + 1] : n_ref_haps;
		const int len = gap_end - gap_start;
		if (len > 0) std::memmove(A + n_kept, A + gap_start, (size_t)len * sizeof(uint16_t));
		n_kept += len;
	}
	for (int i = 0; i < n_small; ++i) A[n_kept + i] = (uint16_t)pbwt_small_A[i];
}

void haplotype_set::init_rare16(const variant_map & M, const int k, const int l)
{
	const int A_small_idx_size=A_small_idx[l].size();

	pbwt_small_A.resize(A_small_idx_size);
	for (int i=0;i<A_small_idx_size;++i)
		pbwt_small_A[i] = pbwt_array_A16[A_small_idx[l][i]];

	pbwt_small_B.resize(A_small_idx_size);
	pbwt_small_V.resize(A_small_idx_size+1);
	rareTarHaps.clear();

	if (A_small_idx_size <= 0) return;

	for (int kk=k; kk < n_tot_sites; ++kk)
	{
		if (M.vec_pos[kk]->LQ) continue;
		if (flag_common[kk]) break;
		rareTarHaps.insert(rareTarHaps.end(), SvarTar[kk].begin(), SvarTar[kk].end());
	}

	sort(rareTarHaps.begin(), rareTarHaps.end());
	rareTarHaps.erase(unique(rareTarHaps.begin(), rareTarHaps.end()), rareTarHaps.end());

	for (int id_rare=0; id_rare<rareTarHaps.size(); ++id_rare)
	{
		const int htr = rareTarHaps[id_rare];
		int f_dash, g_dash;

		auto lower0 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), f_k[htr]);
		auto lower1 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), g_k[htr]);
		auto lower2 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), pbwt_index[htr]);

		f_dash = std::distance(A_small_idx[l].begin(), lower0);
		g_dash = std::distance(A_small_idx[l].begin(), lower1);

		if (g_dash <= f_dash)
		{
			f_dash = 0;
			g_dash = A_small_idx[l].size();
			last_reset[htr] = k;
		}
		pbwt_small_index[htr] = std::distance(A_small_idx[l].begin(), lower2);
		f_k_small[htr] = f_dash;
		g_k_small[htr] = g_dash;
	}
}

void haplotype_set::selectK16(const int htr, const int k, const int ref_rac_l, const std::vector < uint16_t >& pbwt_array, const int k0, const unsigned char a)
{
	const int sample = tar_hapid2ind[htr];
	const int pbwt_idx = pbwt_index[htr];
	int nh_up = 0;
	int nh_down = 0;
	int d_up = pbwt_index[htr]-f_k[htr];
	int d_down = g_k[htr]-pbwt_index[htr];

	const int k1 = (k0<=0) ? K : k0;

	if (d_up < k1 && d_down < k1)
	{
		nh_up=d_up;
		nh_down=d_down;
	}
	else if (d_up >= k1 && d_down >= k1)
	{
		nh_up=k1;
		nh_down=k1;
	}
	else if (d_up < k1)	nh_down += k1-d_up;
	else if (d_down < k1) nh_up += k1-d_down;

	const int max_hh = std::max(nh_up,nh_down);
	for (int o = 0, od=0,ou=0; o<max_hh; ++o)
	{
		if (od < nh_down)
		{
			const int idx = pbwt_idx+od;
			if (idx < n_ref_haps && ((idx >= ref_rac_l) == a))
			{
				pbwt_states16[sample][o].push_back(pbwt_array[idx]);
				++od;
			}
		}
		if (ou < nh_up)
		{
			const int idx = pbwt_idx-(ou+1);
			if (idx >= 0 && ((idx >= ref_rac_l) == a))
			{
				pbwt_states16[sample][o].push_back(pbwt_array[idx]);
				++ou;
			}
		}
	}
}

void haplotype_set::read_full_pbwt_av(const unsigned char*& pY, const int ref_rac_l)
{
	unsigned char z;
	int u = 0;
	int v = ref_rac_l;
	int m = 0;
	int n;
	int mm;
	const int size_a = n_ref_haps;
	const std::array<int*,2> occ = {&u,&v};
	const int * __restrict__ A = pbwt_array_A.data();
	int * __restrict__ B = pbwt_array_B.data();
	uint64_t* __restrict__ bits = pbwt_col_bits.data();
	int* __restrict__ prefix = pbwt_col_prefix.data();
	std::memset(bits, 0, pbwt_col_bits.size() * sizeof(uint64_t));
	prefix[0] = 0;
	while (m < size_a)
	{
		z = *pY++; //read the encoded symbol
		n = p3decode[z & 0x7f] ; //get how many chars are encoded
		mm = m+n; //get limit of this block
		z >>= 7; //get the symbol itself
		int & dst_off = *occ[z];
		copy_u32_exact((uint32_t*)(B + dst_off), (const uint32_t*)(A + m), n);
		//ALT count before each word boundary within (m, mm], then the run's bits [m, mm)
		const int base_v = v - ref_rac_l;
		for (int w = (m >> 6) + 1; (w << 6) <= mm; ++w) prefix[w] = base_v + z * ((w << 6) - m);
		if (z)
		{
			const int w0 = m >> 6, w1 = (mm - 1) >> 6;
			const uint64_t mask0 = ~0ULL << (m & 63), mask1 = ~0ULL >> (63 - ((mm - 1) & 63));
			if (w0 == w1) bits[w0] |= mask0 & mask1;
			else
			{
				bits[w0] |= mask0;
				for (int w = w0 + 1; w < w1; ++w) bits[w] = ~0ULL;
				bits[w1] |= mask1;
			}
		}
		m = mm; //update position in PPA for next loop
		dst_off += n; //update FM
	}
	pbwt_array_B.swap(pbwt_array_A); //switch A and B
}

void haplotype_set::read_small_pbwt_av(const unsigned char*& pY, const int ref_rac_l, const bool update_v)
{
	unsigned char z;
	int u = 0;
	int v = ref_rac_l;
	int m = 0;
	int n;
	int mm;
	const int size_a = pbwt_small_A.size();
	const std::array<int*,2> occ = {&u,&v};
	const int * __restrict__ A = pbwt_small_A.data();
	int * __restrict__ B = pbwt_small_B.data();
	pbwt_small_V[0] = 0;
	while (m < size_a)
	{
		z = *pY++; //read the encoded symbol
		n = p3decode[z & 0x7f] ; //get how many chars are encoded
		z >>= 7; //get the symbol itself
		mm = m+n; //get limit of this block
		int & dst_off = *occ[z];
		copy_u32_exact((uint32_t*)(B + dst_off), (const uint32_t*)(A + m), n);
		if (update_v) z ? std::iota(pbwt_small_V.begin()+m+1, pbwt_small_V.begin()+mm+1, v-ref_rac_l+1) : std::fill(pbwt_small_V.begin()+m+1, pbwt_small_V.begin()+mm+1, v-ref_rac_l);
		m = mm; //update position in PPA for next loop
		dst_off += n; //update FM
	}
	pbwt_small_B.swap(pbwt_small_A); //switch A and B
}
void haplotype_set::select_common_pd_fg(const int k, const int l_hq, const int l_all, const int ref_rac_l, const int prev_ref_rac_l)
{
	for (int htr = 0 ; htr < n_tar_haps ; htr ++)
	{
		bool reset = false;
		int f_dash, g_dash, idx;
		const unsigned char prev_hap = tar_hap[htr];
		tar_hap[htr] = HvarTar.get(l_all,htr);

		const int v_idx = pbwt_rank(pbwt_index[htr]);
		const int v_f = pbwt_rank(f_k[htr]);
		const int v_g = pbwt_rank(g_k[htr]);
		idx = tar_hap[htr] * (ref_rac_l + v_idx) + (1-tar_hap[htr]) * (pbwt_index[htr] - v_idx);
		f_dash = tar_hap[htr] * (ref_rac_l + v_f) + (1-tar_hap[htr]) * (f_k[htr] - v_f);
		g_dash = tar_hap[htr] * (ref_rac_l + v_g) + (1-tar_hap[htr]) * (g_k[htr] - v_g);

		if (g_dash <= f_dash)
		{
			++counter_gf;
			if (pbwt_stored[l_hq] || cm_pos[k-1] - cm_pos[last_reset[htr]] > pbwt_modulo_cm/2.0f) //only long matches
			{
				counter_sel_gf++;
				selectK(htr, k-1, prev_ref_rac_l, pbwt_array_B, K, prev_hap);
				length_sel_gf.push(cm_pos[k-1] - cm_pos[last_reset[htr]]);
			}
			f_dash = tar_hap[htr] * ref_rac_l;
			g_dash = tar_hap[htr] * n_ref_haps + (1-tar_hap[htr])*ref_rac_l;
			//f_dash=0;
			//g_dash=n_ref_haps;
			last_reset[htr] = k;
			reset=true;
		}

		pbwt_index[htr] = idx;
		f_k[htr] = f_dash;
		g_k[htr] = g_dash;

		if (!reset && pbwt_stored[l_hq])
		{
			selectK(htr, k, ref_rac_l, pbwt_array_A, K, tar_hap[htr]);
			length_sel_mod.push(cm_pos[k] - cm_pos[last_reset[htr]]);
//			f_k[htr]=0;
//			g_k[htr]=n_ref_haps;
			f_k[htr] = tar_hap[htr] * ref_rac_l;
			g_k[htr] = tar_hap[htr] * n_ref_haps + (1-tar_hap[htr])*ref_rac_l;
			last_reset[htr] = k;
		}
	}
}

void haplotype_set::select_rare_pd_fg(const int k, const int ref_rac_l)
{
	if (rareTarHaps.size()==0) return;

	const int n_haps_small = pbwt_small_A.size();
	const int n_tar_rare = rareTarHaps.size();

	int id_rare=0;
	int id_minor=0;
	for (int j=0; j<SvarTar[k].size(); ++j)
	{
		const int htr = SvarTar[k][j];
		last_rare[htr] = k;
		const int small_idx = ref_rac_l + pbwt_small_V[pbwt_small_index[htr]];
		int f_dash = (ref_rac_l + pbwt_small_V[f_k_small[htr]]);
		int g_dash = (ref_rac_l + pbwt_small_V[g_k_small[htr]]);
		if (g_dash <= f_dash)
		{
			f_dash = ref_rac_l;
			g_dash = n_haps_small;
			last_reset[htr] = k;
			++counter_rare_restarts;
		}
		pbwt_small_index[htr] = small_idx;
		f_k_small[htr] = f_dash;
		g_k_small[htr] = g_dash;

		while(rareTarHaps[id_rare]<htr)
		{
			const int htr2 = rareTarHaps[id_rare];
			const int small_idx2 = pbwt_small_index[htr2] - pbwt_small_V[pbwt_small_index[htr2]];
			int f_dash2 = (f_k_small[htr2] - pbwt_small_V[f_k_small[htr2]]);
			int g_dash2 = (g_k_small[htr2] - pbwt_small_V[g_k_small[htr2]]);

			if (g_dash2 <= f_dash2)
			{
				f_dash2 = 0;
				g_dash2 = ref_rac_l;
				last_reset[htr2] = k;
				++counter_rare_restarts;
			}
			pbwt_small_index[htr2] = small_idx2;
			f_k_small[htr2] = f_dash2;
			g_k_small[htr2] = g_dash2;
			++id_rare;
		}
		++id_rare;
	}

	while (id_rare<n_tar_rare)
	{
		const int htr2 = rareTarHaps[id_rare];
		const int small_idx2 = pbwt_small_index[htr2] - pbwt_small_V[pbwt_small_index[htr2]];
		int f_dash2 = (f_k_small[htr2] - pbwt_small_V[f_k_small[htr2]]);
		int g_dash2 = (g_k_small[htr2] - pbwt_small_V[g_k_small[htr2]]);

		if (g_dash2 <= f_dash2)
		{
			f_dash2 = 0;
			g_dash2 = ref_rac_l;
			last_reset[htr2] = k;
			++counter_rare_restarts;
		}
		pbwt_small_index[htr2] = small_idx2;
		f_k_small[htr2] = f_dash2;
		g_k_small[htr2] = g_dash2;
		++id_rare;
	}
}

void haplotype_set::init_common(const int k, const int l, const int prev_ref_rac_l_com)
{
	if (A_small_idx[l].size() <= 0) return;

	int j=0;
	for (int htr=0; htr<n_tar_haps; ++htr)
	{
		int f_dash, g_dash, idx;
		if (j<rareTarHaps.size() && htr==rareTarHaps[j]) //rare2common //TODO check this
		{
			idx = n_ref_haps - A_small_idx[l].size() + pbwt_small_index[rareTarHaps[j]];
			f_dash = last_reset[htr] >= last_rare[htr] ? 0 : n_ref_haps - A_small_idx[l].size() + f_k_small[rareTarHaps[j]];
			g_dash = n_ref_haps - A_small_idx[l].size() + g_k_small[rareTarHaps[j]];

			if(g_dash <= f_dash)
			{
				counter_sel_gf++;
				selectK(htr, common2tot[l-1], prev_ref_rac_l_com, pbwt_array_A, K, tar_hap[htr]);
				length_sel_gf.push(cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]]);

				f_dash = 0;
				g_dash = n_ref_haps;
				last_reset[htr] = k-1;
			}
			++j;
		}
		else //common2common
		{
			auto lower0 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), f_k[htr]);
			auto lower1 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), g_k[htr]);
			auto lower2 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), pbwt_index[htr]);

			idx = pbwt_index[htr] - std::distance(A_small_idx[l].begin(), lower2);
			f_dash = f_k[htr] - std::distance(A_small_idx[l].begin(), lower0);
			g_dash = g_k[htr] - std::distance(A_small_idx[l].begin(), lower1);

			if(g_dash <= f_dash) //TODO check this
			{
				counter_sel_gf++;
				if (cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]] > pbwt_modulo_cm/5.0f) //only long matches, e.g. 0.02cM
				{
					counter_sel_gf++;
					selectK(htr, common2tot[l-1], prev_ref_rac_l_com, pbwt_array_A, K, tar_hap[htr]);
					length_sel_gf.push(cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]]);
				}
				/*
				selectK(htr, common2tot[l-1], prev_ref_rac_l_com, pbwt_array_A, pbwt_depth/4, tar_hap[htr]);
				length_sel_gf.push(cm_pos[common2tot[l-1]] - cm_pos[last_reset[htr]]);
				*/
				f_dash = 0;
				g_dash = n_ref_haps - A_small_idx[l].size();
				last_reset[htr] = common2tot[l-1];
			}
		}

		pbwt_index[htr] = idx;
		f_k[htr] = f_dash;
		g_k[htr] = g_dash;
	}
	//Remove the rare block's haplotypes from the full PBWT order, keeping the others in order,
	//then append the block's haplotypes in their post-block order. small_idx is strictly
	//increasing, so this slides each run between consecutive removed positions down in one
	//block copy (dst < src, so a forward copy is safe) rather than testing every position.
	const std::vector<int>& small_idx = A_small_idx[l];
	const int n_small = small_idx.size();
	int* A = pbwt_array_A.data();
	int n_kept = small_idx[0];
	for (int i = 0; i < n_small; ++i)
	{
		const int gap_start = small_idx[i] + 1;
		const int gap_end = (i + 1 < n_small) ? small_idx[i + 1] : n_ref_haps;
		std::copy(A + gap_start, A + gap_end, A + n_kept);
		n_kept += gap_end - gap_start;
	}
	std::copy(pbwt_small_A.begin(), pbwt_small_A.end(), A + n_kept);
}

void haplotype_set::init_rare(const variant_map & M, const int k, const int l)
{
	const int A_small_idx_size=A_small_idx[l].size();

	pbwt_small_A.resize(A_small_idx_size);
	for (int i=0;i<A_small_idx_size;++i)
		pbwt_small_A[i] = pbwt_array_A[A_small_idx[l][i]];

	pbwt_small_B.resize(A_small_idx_size);
	pbwt_small_V.resize(A_small_idx_size+1);
	rareTarHaps.clear();

	if (A_small_idx_size <= 0) return;

	//Can be precomputed
	for (int kk=k; kk < n_tot_sites; ++kk)
	{
		if (M.vec_pos[kk]->LQ) continue;
		if (flag_common[kk]) break;
		rareTarHaps.insert(rareTarHaps.end(), SvarTar[kk].begin(), SvarTar[kk].end());
	}

	sort(rareTarHaps.begin(), rareTarHaps.end());
	rareTarHaps.erase(unique(rareTarHaps.begin(), rareTarHaps.end()), rareTarHaps.end());

	for (int id_rare=0; id_rare<rareTarHaps.size(); ++id_rare)
	{
		const int htr = rareTarHaps[id_rare];
		int f_dash, g_dash;

		auto lower0 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), f_k[htr]);
		auto lower1 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), g_k[htr]);
		auto lower2 = std::lower_bound(A_small_idx[l].begin(), A_small_idx[l].end(), pbwt_index[htr]);

		f_dash = std::distance(A_small_idx[l].begin(), lower0);
		g_dash = std::distance(A_small_idx[l].begin(), lower1);

		if (g_dash <= f_dash)
		{
			//SEL [init rare]
			f_dash = 0;
			g_dash = A_small_idx[l].size();
			last_reset[htr] = k;
		}
		pbwt_small_index[htr] = std::distance(A_small_idx[l].begin(), lower2);
		f_k_small[htr] = f_dash;
		g_k_small[htr] = g_dash;
	}
}

void haplotype_set::selectK(const int htr, const int k, const int ref_rac_l, const std::vector < int >& pbwt_array, const int k0, const unsigned char a)
{
	const int sample = tar_hapid2ind[htr];
	const int pbwt_idx = pbwt_index[htr];
	int nh_up = 0;
	int nh_down = 0;
	int d_up = pbwt_index[htr]-f_k[htr];
	int d_down = g_k[htr]-pbwt_index[htr];

	const int k1 = (k0<=0) ? K : k0;

	if (d_up < k1 && d_down < k1)
	{
		nh_up=d_up;
		nh_down=d_down;
	}
	else if (d_up >= k1 && d_down >= k1)
	{
		nh_up=k1;
		nh_down=k1;
	}
	else if (d_up < k1)	nh_down += k1-d_up;
	else if (d_down < k1) nh_up += k1-d_down;

	const int max_hh = std::max(nh_up,nh_down);
	for (int o = 0, od=0,ou=0; o<max_hh; ++o)
	{
		if (od < nh_down)
		{
			const int idx = pbwt_idx+od;
			if (idx < n_ref_haps && ((idx >= ref_rac_l) == a))
			{
				pbwt_states[sample][o].push_back(pbwt_array[idx]);
				++od;
			}
		}
		if (ou < nh_up)
		{
			const int idx = pbwt_idx-(ou+1);
			if (idx >= 0 && ((idx >= ref_rac_l) == a))
			{
				pbwt_states[sample][o].push_back(pbwt_array[idx]);
				++ou;
			}
		}
	}
}

void haplotype_set::selectKrare(const int htr, const int k, const int ref_rac_l, const std::vector < int >& pbwt_array, const int k0, const unsigned char a)
{
	const int sample = tar_hapid2ind[htr];
	const int pbwt_idx = pbwt_small_index[htr];
	int nh_up = 0;
	int nh_down = 0;
	int d_up = pbwt_small_index[htr]-f_k_small[htr];
	int d_down = g_k_small[htr]-pbwt_small_index[htr];
	const int n_rare_haps = pbwt_array.size();

	const int k1 = (k0<=0) ? K : k0;

	if (d_up < k1 && d_down < k1)
	{
		nh_up=d_up;
		nh_down=d_down;
	}
	else if (d_up >= k1 && d_down >= k1)
	{
		nh_up=k1;
		nh_down=k1;
	}
	else if (d_up < k1)	nh_down += k1-d_up;
	else if (d_down < k1) nh_up += k1-d_down;

	const int max_hh = std::max(nh_up,nh_down);
	for (int o = 0, od=0,ou=0; o<max_hh; ++o)
	{
		if (od < nh_down)
		{
			const int idx = pbwt_idx+od;
			if (idx < n_ref_haps && ((idx >= ref_rac_l) == a))
			{
				if (use_pbwt16) pbwt_states16[sample][o].push_back((uint16_t)pbwt_array[idx]);
				else pbwt_states[sample][o].push_back(pbwt_array[idx]);
			}
			++od;
		}
		if (ou < nh_up)
		{
			const int idx = pbwt_idx-(ou+1);
			if (idx >= 0 && ((idx >= ref_rac_l) == a))
			{
				if (use_pbwt16) pbwt_states16[sample][o].push_back((uint16_t)pbwt_array[idx]);
				else pbwt_states[sample][o].push_back(pbwt_array[idx]);
			}
			++ou;
		}
	}
}

void haplotype_set::performSelection_RARE_INIT_GL(const variant_map & M)
{
	if (Kinit==0)
	{
		vrb.bullet("No init selection (Kinit=0)");
		return;
	}

	std::vector<int> ref_range_iota(n_ref_haps);
	std::iota(ref_range_iota.begin(),ref_range_iota.end(),0);
	const int k_init=Kinit;
	const int k_init8=static_cast <int> (std::floor(k_init*0.8f));
	std::vector<int> sampled;
	sampled.reserve(k_init);
	std::vector < std::pair < int, int > > tmp_idxHaps_mac;
	tmp_idxHaps_mac.reserve(k_init*2);

	// Wave 6: flat storage + O(1) timestamped dedup (eliminates n_tar_samples * Kinit std::set RB-tree nodes)
	init_states_flat.clear();
	init_states_flat.reserve((size_t)n_tar_samples * (size_t)std::min((int)n_ref_haps, k_init));
	init_states_off.resize((size_t)n_tar_samples + 1);
	std::vector<uint32_t> seen(n_ref_haps, 0);
	uint32_t stamp = 0;
	std::vector<int> cur;
	cur.reserve(k_init);

	for (int ind=0; ind < n_tar_samples; ++ind)
	{
		if (++stamp == 0) { std::fill(seen.begin(), seen.end(), 0); stamp = 1; }
		cur.clear();
		init_states_off[ind] = init_states_flat.size();

		if (SindTarGL[ind].size() > 0)
		{
			if ((int)SindTarGL[ind].size() > k_init8)
			{
				tmp_idxHaps_mac.clear();
				for (size_t r0 = 0; r0 < SindTarGL[ind].size(); ++r0)
					tmp_idxHaps_mac.push_back(std::pair < int, int > (M.vec_pos[SindTarGL[ind][r0]]->getMAC(), SindTarGL[ind][r0]));
				std::sort(tmp_idxHaps_mac.begin(), tmp_idxHaps_mac.end());

				for (size_t r0 = 0 ; r0 < SindTarGL[ind].size() && (int)cur.size() < k_init8 ; r0 ++)
				{
					const int idx_rare_variant = tmp_idxHaps_mac[r0].second;
					sampled.clear();
					std::sample(ref_range_iota.begin(), ref_range_iota.begin() + SvarRef[idx_rare_variant].size(), std::back_inserter(sampled), 5, rng.randomEngine);
					for (size_t i=0; i<sampled.size() && (int)cur.size() < k_init8; ++i) {
						const int h = SvarRef[idx_rare_variant][sampled[i]];
						if (seen[h] != stamp) { seen[h] = stamp; cur.push_back(h); }
					}
				}
			}
			else
			{
				const int size_max = std::max((int) std::floor(k_init8*1.0 / SindTarGL[ind].size()), 1);
				for (size_t r0 = 0 ; r0 < SindTarGL[ind].size() ; r0 ++)
				{
					sampled.clear();
					const int idx_rare_variant = SindTarGL[ind][r0];
					std::sample(SvarRef[idx_rare_variant].begin(), SvarRef[idx_rare_variant].end(),std::back_inserter(sampled), size_max, rng.randomEngine);
					for (size_t j=0; j<sampled.size() && (int)cur.size() < k_init8; ++j) {
						const int h = sampled[j];
						if (seen[h] != stamp) { seen[h] = stamp; cur.push_back(h); }
					}
				}
			}
		}
		if ((int)cur.size() < k_init)
		{
			sampled.clear();
			std::sample(ref_range_iota.begin(), ref_range_iota.end(),std::back_inserter(sampled), k_init, rng.randomEngine);
			for (size_t j=0; j<sampled.size() && (int)cur.size() < k_init; ++j) {
				const int h = sampled[j];
				if (seen[h] != stamp) { seen[h] = stamp; cur.push_back(h); }
			}
		}
		std::sort(cur.begin(), cur.end());
		init_states_flat.insert(init_states_flat.end(), cur.begin(), cur.end());
	}
	init_states_off[n_tar_samples] = init_states_flat.size();
	SindTarGL.clear();
	SindTarGL.shrink_to_fit();
}

void haplotype_set::read_list_states(const std::string file_list)
{
	input_file fd(file_list);
	if (fd.fail())  vrb.error("Impossible to open file: " + file_list);

	std::string line;
	int val;
	int hap = 0;
	while (hap < n_tar_haps && getline(fd, line))
	{
		std::stringstream s(line);
		while ((s >> val))
		{
			if (val <0 && val >= n_ref_haps) vrb.error("State given for haplotype " + std::to_string(hap) + " has an impossible value: " + std::to_string(val));
			list_states[hap].push_back (val);
		}
		if (list_states[hap].size() ==0) vrb.error("List of states for haplotype " + std::to_string(hap) + " is empty.");
		++hap;
	}
	if (hap < n_tar_haps) vrb.error("Only " + std::to_string(hap) + " haplotypes have a list of states. Check the number of rows of your file.");

	vrb.bullet("List of states read for all haplotypes.");
}
