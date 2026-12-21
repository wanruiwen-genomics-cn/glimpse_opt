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

#include <containers/ref_haplotype_set.h>
#include <math.h>
#include <cstring>
#include <thread>
#include <immintrin.h>

ref_haplotype_set::ref_haplotype_set() : n_tot_sites(0),n_rar_sites(0),n_com_sites(0),n_com_sites_hq(0),n_ref_haps(0),sparse_maf(0.001f),HvarRefT_stride(0)
{
}

ref_haplotype_set::~ref_haplotype_set()
{
	n_tot_sites = 0;
	n_rar_sites = 0;
	n_com_sites = 0;
	n_ref_haps = 0;
}

void ref_haplotype_set::allocate()
{
	HvarRef.allocate(n_com_sites, n_ref_haps);
	ShapRef = std::vector < std::vector < int > > (n_ref_haps);
}

void ref_haplotype_set::build_sparsePBWT(const variant_map & M)
{
	tac.clock();

	if (SvarRef.empty())
	{
		SvarRef= std::vector<std::vector<int>>(n_tot_sites);
		for (int h = 0 ; h < n_ref_haps ; h ++)
			for (int r = 0 ; r < ShapRef[h].size() ; r ++)
				SvarRef[ShapRef[h][r]].push_back(h);
	}

	std::vector<uint8_t> ref_small_hap(n_ref_haps, 0);
	std::vector<int> map_big_small(n_ref_haps,-1);
	std::vector<int> pbwt_ref_idx(n_ref_haps);
	std::vector<std::pair<int,int>> tmp_pairs;

	pbwt_array_A=std::vector<int>(n_ref_haps);
	pbwt_array_B=std::vector<int>(n_ref_haps);

	std::iota(pbwt_array_A.begin(),pbwt_array_A.end(),0);
	std::iota(pbwt_ref_idx.begin(),pbwt_ref_idx.end(),0);
	bool pbwt_ref_idx_dirty = false;

	Ypacked.reserve(std::rintf(sqrtf(n_ref_haps))*n_tot_sites*2);//we allocate more..
	pack3init();
	A_small_idx = std::vector<std::vector <int>>(n_com_sites_hq+1);

	int l_hq=0;
	int last_k=-1; int l_all=0;
	for (int k = 0 ; k < n_tot_sites ; k ++)
	{
		if (M.vec_pos[k]->LQ)
		{
			l_all+=flag_common[k];
			continue;
		}

		if (flag_common[k])
		{
			if (pbwt_small_A.size() > 0 && !(last_k>=0 && flag_common[last_k])) {
				build_init_common(l_hq);
				pbwt_ref_idx_dirty = true;
			}
			const int ref_rac_l = M.vec_pos[k]->cref;
			update_full_pbwt_ay(ref_rac_l, l_all);
			pbwt_ref_idx_dirty = true;
			++l_hq;++l_all;
		}
		else
		{
			if (last_k<0 || flag_common[last_k]) init_small_rare(M,k,l_hq,pbwt_ref_idx,pbwt_ref_idx_dirty,ref_small_hap, map_big_small, tmp_pairs);
			const uint8_t maj = (uint8_t)major_alleles[k];
			const uint8_t min_a = (uint8_t)(!maj);
			std::fill(ref_small_hap.begin(), ref_small_hap.end(), maj);
			const auto & sv = SvarRef[k];
			const int * __restrict__ mbs = map_big_small.data();
			uint8_t * __restrict__ rsh = ref_small_hap.data();
			for (size_t j = 0; j < sv.size(); ++j) rsh[mbs[sv[j]]] = min_a;
			int ref_rac_l = maj ? n_ref_haps-M.vec_pos[k]->calt : (int)pbwt_small_A.size()-M.vec_pos[k]->calt;
			update_small_pbwt_ay(ref_rac_l, ref_small_hap);
		}
		last_k = k;
	}
	Ypacked.shrink_to_fit();
	vrb.bullet("Size sparsePBWT (" + stb.str(Ypacked.size()/(1024*1024)) + " Mb)");
	vrb.bullet("sparsePBWT built and compressed (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void ref_haplotype_set::update_full_pbwt_ay(const int ref_rac_l, const int l)
{
	int u = 0;
	int v = ref_rac_l;
	int m = 0;
	int * occ[2] = {&u, &v};
	const int n_ref = (int)n_ref_haps;
	const int * __restrict__ A = pbwt_array_A.data();
	int * __restrict__ B = pbwt_array_B.data();
	const unsigned char * __restrict__ row = HvarRef.rowBytes(l);

	while (m < n_ref)
	{
		const int h0 = A[m];
		const unsigned char z = (row[h0 >> 3] >> (7 - (h0 & 7))) & 1u;
		const int m0 = m;
		while (++m < n_ref) {
			const int hm = A[m];
			if (((row[hm >> 3] >> (7 - (hm & 7))) & 1u) != z) break;
		}
		const int run = m - m0;
		int & dst = *occ[z];
		if (run == 1) B[dst] = A[m0];
		else if (run <= 8) { for (int i = 0; i < run; ++i) B[dst + i] = A[m0 + i]; }
		else std::memcpy(B + dst, A + m0, (size_t)run * sizeof(int));
		pack3Add(z, run, Ypacked);
		dst += run;
	}
	pbwt_array_B.swap(pbwt_array_A);
}

void ref_haplotype_set::update_small_pbwt_ay(const int ref_rac_l, const std::vector<uint8_t> & rare_small_haps)
{
	int u = 0;
	int v = ref_rac_l;
	int m = 0;
	int * occ[2] = {&u, &v};
	const int size_a = (int)pbwt_small_A.size();
	const int * __restrict__ A = pbwt_small_A.data();
	int * __restrict__ B = pbwt_small_B.data();
	const uint8_t * __restrict__ rsh = rare_small_haps.data();

	while (m < size_a)
	{
		const unsigned char z = rsh[A[m]];
		const int m0 = m;
		while (++m < size_a && rsh[A[m]] == z);
		const int run = m - m0;
		int & dst = *occ[z];
		if (run == 1) B[dst] = A[m0];
		else if (run <= 8) { for (int i = 0; i < run; ++i) B[dst + i] = A[m0 + i]; }
		else std::memcpy(B + dst, A + m0, (size_t)run * sizeof(int));
		pack3Add(z, run, Ypacked);
		dst += run;
	}
	pbwt_small_B.swap(pbwt_small_A);
}

void ref_haplotype_set::build_init_common(const int l)
{
	const std::vector<int>& small_idx = A_small_idx[l];
	const int ns = (int)small_idx.size();
	const int n_ref = (int)n_ref_haps;
	const int * __restrict__ A = pbwt_array_A.data();
	int * __restrict__ B = pbwt_array_B.data();

	// Direct gap copy skipping sorted small_idx positions (zero vector<bool> allocation)
	int n_zeros = 0;
	int prev = 0;
	for (int i = 0; i < ns; ++i) {
		const int s = small_idx[i];
		const int len = s - prev;
		if (len > 0) {
			std::memcpy(B + n_zeros, A + prev, (size_t)len * sizeof(int));
			n_zeros += len;
		}
		prev = s + 1;
	}
	if (prev < n_ref) {
		const int len = n_ref - prev;
		std::memcpy(B + n_zeros, A + prev, (size_t)len * sizeof(int));
		n_zeros += len;
	}

	const int * __restrict__ smA = pbwt_small_A.data();
	const int n_sm = (int)pbwt_small_A.size();
	for (int htr = 0; htr < n_sm; ++htr)
		B[n_zeros++] = A[small_idx[smA[htr]]];

	pbwt_array_B.swap(pbwt_array_A);
}

void ref_haplotype_set::init_small_rare(const variant_map & M, const int k, const int l, std::vector<int>& pbwt_ref_idx, bool & pbwt_ref_idx_dirty, std::vector<uint8_t>& ref_small_hap, std::vector<int>& map_big_small, std::vector<std::pair<int,int>>& tmp_pairs)
{
	// Lazy inverse permutation: only scatter pbwt_ref_idx when entering a rare block
	if (pbwt_ref_idx_dirty) {
		const int n_ref = (int)n_ref_haps;
		const int * __restrict__ A = pbwt_array_A.data();
		int * __restrict__ ridx = pbwt_ref_idx.data();
		for (int h = 0; h < n_ref; ++h) ridx[A[h]] = h;
		pbwt_ref_idx_dirty = false;
	}

	std::vector<int> rare_ref_haps;
	if (l > 0) {
		for (int idx : A_small_idx[l - 1]) map_big_small[idx] = -1;
	}

	for (int kk = k; kk < (int)n_tot_sites; ++kk)
	{
		if (M.vec_pos[kk]->LQ) continue;
		if (flag_common[kk]) break;
		rare_ref_haps.insert(rare_ref_haps.end(), SvarRef[kk].begin(), SvarRef[kk].end());
	}
	std::sort(rare_ref_haps.begin(), rare_ref_haps.end());
	rare_ref_haps.erase(std::unique(rare_ref_haps.begin(), rare_ref_haps.end()), rare_ref_haps.end());

	// Flat vector + sort replaces std::map RB-tree allocations
	tmp_pairs.clear();
	tmp_pairs.reserve(rare_ref_haps.size());
	for (int h : rare_ref_haps) tmp_pairs.emplace_back(pbwt_ref_idx[h], h);
	std::sort(tmp_pairs.begin(), tmp_pairs.end());

	const size_t n_sm = tmp_pairs.size();
	A_small_idx[l].resize(n_sm);
	for (size_t kk2 = 0; kk2 < n_sm; ++kk2)
	{
		map_big_small[tmp_pairs[kk2].second] = (int)kk2;
		A_small_idx[l][kk2] = tmp_pairs[kk2].first;
	}
	pbwt_small_A.resize(n_sm);
	std::iota(pbwt_small_A.begin(), pbwt_small_A.end(), 0);
	pbwt_small_B.resize(n_sm);
	ref_small_hap.resize(n_sm);
}

void ref_haplotype_set::build_HvarRefT(int nthreads)
{
	if (!HvarRef.bytes || n_com_sites == 0 || n_ref_haps == 0) return;
	const size_t n_com = (size_t)n_com_sites;
	const size_t n_ref = (size_t)n_ref_haps;
	const size_t n_com_bytes = (n_com + 7) >> 3;
	// Pad each haplotype row to a 64-byte multiple so compactSelection can issue full 64-byte vector loads safely
	HvarRefT_stride = ((n_com_bytes + 63) / 64) * 64;
	if (HvarRefT_stride == 0) HvarRefT_stride = 64;
	HvarRefT.assign(n_ref * HvarRefT_stride, 0);

	const size_t n_hap_bytes = (n_ref + 7) >> 3;
	const size_t ref_row_bytes = (size_t)(HvarRef.n_cols >> 3);
	const unsigned char * const src_base = HvarRef.bytes;
	uint8_t * const dst_base = HvarRefT.data();
	const size_t stride = HvarRefT_stride;

	const int P = std::max(1, std::min(nthreads, std::min(32, (int)std::max((size_t)1, n_hap_bytes / 64))));
	auto worker = [&](int tid) {
		const size_t hb_beg = (size_t)tid * n_hap_bytes / (size_t)P;
		const size_t hb_end = (size_t)(tid + 1) * n_hap_bytes / (size_t)P;
		for (size_t hb = hb_beg; hb < hb_end; ++hb) {
			const size_t h0 = hb << 3;
			const size_t h_lim = std::min((size_t)8, n_ref - h0);
			for (size_t sb = 0; sb < n_com_bytes; ++sb) {
				const size_t s0 = sb << 3;
				const size_t s_lim = std::min((size_t)8, n_com - s0);
				// Pack 8 site bytes (MSB-first in HvarRef) into lower 8 bytes of __m128i (lane 7 = site s0+0, ..., lane 0 = site s0+7)
				uint8_t blk[16] = {0};
				for (size_t r = 0; r < s_lim; ++r) {
					blk[7 - r] = src_base[(s0 + r) * ref_row_bytes + hb];
				}
				__m128i v = _mm_loadu_si128((const __m128i *)blk);
				for (size_t c = 0; c < h_lim; ++c) {
					const uint8_t out_b = (uint8_t)(_mm_movemask_epi8(v) & 0xFF);
					dst_base[(h0 + c) * stride + sb] = out_b;
					v = _mm_add_epi8(v, v);
				}
			}
		}
	};

	if (P > 1) {
		std::vector<std::thread> ths;
		ths.reserve(P - 1);
		for (int t = 1; t < P; ++t) ths.emplace_back(worker, t);
		worker(0);
		for (auto & th : ths) th.join();
	} else {
		worker(0);
	}

	// Free site-major HvarRef immediately so total RAM stays identical
	std::free(HvarRef.bytes);
	HvarRef.bytes = nullptr;
	HvarRef.n_bytes = 0;
}
