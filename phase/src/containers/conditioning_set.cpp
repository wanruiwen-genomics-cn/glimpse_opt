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

#include <containers/conditioning_set.h>
#include <algorithm>
#include <cstring>
#include <immintrin.h>

conditioning_set::conditioning_set(const variant_map & _mapG, const haplotype_set & _H, const unsigned int _n_ref_haps, const unsigned int _n_eff_haps, const int _kinit, const int _kpbwt, const float _err_imp, const float _err_phs, const bool use_list):
		mapG(_mapG), H(_H), n_ref_haps(_n_ref_haps),
		n_eff_haps(_n_eff_haps),
		n_com_sites(H.common2tot.size()),
		n_tot_sites(mapG.size()),
		nrho(use_list ? (-0.04 * n_eff_haps) / std::max(n_ref_haps,n_eff_haps) : (-0.04 * n_eff_haps) / n_ref_haps),
		one_l(1.0 - 1e-7),
		ed_phs(_err_phs),
		ee_phs(1.0 -_err_phs),
		ed_imp(_err_imp),
		ee_imp(1.0 - _err_imp),
		Kinit(_kinit), Kpbwt(_kpbwt),
		seen_stamp(0),
		sub_stamp(0),
		cached_full_panel_n(0),
		transitions_valid(false)
{
	var_type = std::vector < unsigned char > (n_tot_sites);
	major_alleles = H.major_alleles;

	idxHaps_ref.clear();

	n_states = 0;
	rare_head.assign(n_tot_sites, -1);
	seen_hap.assign(H.n_ref_haps, 0);

	//Build flags of HQ or LQ sites
	lq_flag = std::vector < bool > (n_tot_sites, true);
	for (int l = 0 ; l < mapG.vec_pos.size() ; l ++) lq_flag[l] = mapG.vec_pos[l]->LQ;
}

conditioning_set::~conditioning_set() {
	n_eff_haps=0;
	n_tot_sites=0;
	var_type.clear();
	idxHaps_ref.clear();
	polymorphic_sites.clear();
	monomorphic_sites.clear();
	major_alleles.clear();
	n_states=0;
	t.clear();
	nt.clear();
}

void conditioning_set::select(const int ind, const int iter, fast_local_rng * lrng) {
	compactSelection(ind, iter, lrng);
	updateTransitions();
}

void conditioning_set::compactSelection(const int ind, const int iter, fast_local_rng * lrng)
{
	bool use_list = true;
	const int hapid=H.tar_ind2hapid[ind];
	const int ploidyM1 = H.tar_ploidy[ind]-1;
	idxHaps_ref.clear();

	auto next_stamp = [&]() -> uint32_t {
		if (seen_hap.size() < H.n_ref_haps) seen_hap.assign(H.n_ref_haps, 0);
		if (++seen_stamp == 0) {
			std::fill(seen_hap.begin(), seen_hap.end(), 0);
			seen_stamp = 1;
		}
		return seen_stamp;
	};

	if (iter==STAGE_INIT && Kinit > 0)
	{
		if (H.init_states_off.size() > (size_t)(ind + 1)) {
			// Single-threaded precomputed flat init_states (bit-exact with upstream 1T)
			const size_t beg = H.init_states_off[ind];
			const size_t end = H.init_states_off[ind + 1];
			idxHaps_ref.assign(H.init_states_flat.begin() + beg, H.init_states_flat.begin() + end);
		} else {
			// Wave 6: on-the-fly O(Kinit) zero-RAM init selection (eliminates n_tar_samples * Kinit std::set nodes)
			const int n_ref = (int)H.n_ref_haps;
			const int k_init = std::min(Kinit, n_ref);
			const int k_init8 = static_cast<int>(std::floor(Kinit * 0.8f));
			const uint32_t stamp = next_stamp();
			uint32_t * __restrict__ seen = seen_hap.data();

			auto bound_rand = [&](uint32_t bound) -> uint32_t {
				if (lrng) {
					return (uint32_t)((((uint64_t)(uint32_t)(lrng->next_u64() >> 32)) * (uint64_t)bound) >> 32);
				}
				return (uint32_t)rng.getInt(0, (int)bound - 1);
			};
			auto sample_from_vec = [&](const std::vector<int> & src, int count, int cap) {
				const int sz = (int)src.size();
				if (sz <= 0 || count <= 0 || (int)idxHaps_ref.size() >= cap) return;
				if (count >= sz) {
					for (int i = 0; i < sz && (int)idxHaps_ref.size() < cap; ++i) {
						const unsigned int h = (unsigned int)src[i];
						if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back(h); }
					}
					return;
				}
				if ((int)sub_seen.size() < sz) sub_seen.assign(sz, 0);
				if (++sub_stamp == 0) { std::fill(sub_seen.begin(), sub_seen.end(), 0); sub_stamp = 1; }
				const uint32_t s_stamp = sub_stamp;
				uint32_t * __restrict__ sseen = sub_seen.data();
				// Robert Floyd's O(count) exact uniform sampling without replacement from [0, sz)
				for (int j = sz - count; j < sz; ++j) {
					const int t = (int)bound_rand((uint32_t)(j + 1));
					const int pick = (sseen[t] == s_stamp) ? j : t;
					sseen[pick] = s_stamp;
					const unsigned int h = (unsigned int)src[pick];
					if (seen[h] != stamp) {
						seen[h] = stamp;
						idxHaps_ref.push_back(h);
						if ((int)idxHaps_ref.size() >= cap) break;
					}
				}
			};

			if ((size_t)ind < H.SindTarGL.size() && !H.SindTarGL[ind].empty()) {
				const auto & rvars = H.SindTarGL[ind];
				if ((int)rvars.size() > k_init8) {
					init_tmp_mac.clear();
					init_tmp_mac.reserve(rvars.size());
					for (size_t r0 = 0; r0 < rvars.size(); ++r0)
						init_tmp_mac.emplace_back(mapG.vec_pos[rvars[r0]]->getMAC(), rvars[r0]);
					std::sort(init_tmp_mac.begin(), init_tmp_mac.end());
					for (size_t r0 = 0; r0 < init_tmp_mac.size() && (int)idxHaps_ref.size() < k_init8; ++r0) {
						sample_from_vec(H.SvarRef[init_tmp_mac[r0].second], 5, k_init8);
					}
				} else {
					const int size_max = std::max((int)std::floor(k_init8 * 1.0 / rvars.size()), 1);
					for (size_t r0 = 0; r0 < rvars.size() && (int)idxHaps_ref.size() < k_init8; ++r0) {
						sample_from_vec(H.SvarRef[rvars[r0]], size_max, k_init8);
					}
				}
			}

			if ((int)idxHaps_ref.size() < k_init) {
				if (k_init >= n_ref) {
					for (int h = 0; h < n_ref; ++h) {
						if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back((unsigned int)h); }
					}
				} else if (k_init * 2 <= n_ref) {
					while ((int)idxHaps_ref.size() < k_init) {
						const unsigned int h = bound_rand((uint32_t)n_ref);
						if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back(h); }
					}
				} else {
					const int need = k_init - (int)idxHaps_ref.size();
					init_tmp_rem.clear();
					init_tmp_rem.reserve((size_t)(n_ref - (int)idxHaps_ref.size()));
					for (int h = 0; h < n_ref; ++h)
						if (seen[h] != stamp) init_tmp_rem.push_back((unsigned int)h);
					const int rem_n = (int)init_tmp_rem.size();
					for (int i = 0; i < need && i < rem_n; ++i) {
						const int j = i + (int)bound_rand((uint32_t)(rem_n - i));
						std::swap(init_tmp_rem[i], init_tmp_rem[j]);
						idxHaps_ref.push_back(init_tmp_rem[i]);
					}
				}
			}
			std::sort(idxHaps_ref.begin(), idxHaps_ref.end());
		}
	}
	else if (iter==STAGE_RESTRICT && Kpbwt > 0)
	{
		const size_t k_pbwt = (size_t)std::max(Kpbwt/10,350);
		const uint32_t stamp = next_stamp();
		uint32_t * __restrict__ seen = seen_hap.data();
		if (!H.pbwt_states16.empty()) {
			const auto & pbs = H.pbwt_states16[ind];
			for (int i=0; i<(int)pbs.size() && (idxHaps_ref.size() < k_pbwt || i<=1); ++i) {
				const auto & vec = pbs[i];
				for (int j=(int)vec.size()-1; j>=0; --j) {
					const unsigned int h = (unsigned int)vec[j];
					if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back(h); }
				}
			}
		} else {
			for (int i=0; i<(int)H.pbwt_states[ind].size() && (idxHaps_ref.size() < k_pbwt || i<=1); ++i) {
				const auto & vec = H.pbwt_states[ind][i];
				for (int j=(int)vec.size()-1; j>=0; --j) {
					const unsigned int h = (unsigned int)vec[j];
					if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back(h); }
				}
			}
		}
		std::sort(idxHaps_ref.begin(), idxHaps_ref.end());
	}
	else if (Kpbwt > 0 && Kpbwt < (int)H.n_ref_haps)
	{
		const size_t k_lim = (size_t)Kpbwt;
		const uint32_t stamp = next_stamp();
		uint32_t * __restrict__ seen = seen_hap.data();
		if (!H.pbwt_states16.empty()) {
			const auto & pbs = H.pbwt_states16[ind];
			for (int i=0; i<(int)pbs.size() && idxHaps_ref.size() < k_lim; ++i) {
				const auto & vec = pbs[i];
				for (int j=(int)vec.size()-1; j>=0 && idxHaps_ref.size() < k_lim; --j) {
					const unsigned int h = (unsigned int)vec[j];
					if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back(h); }
				}
			}
		} else {
			for (int i=0; i<(int)H.pbwt_states[ind].size() && idxHaps_ref.size() < k_lim; ++i) {
				const auto & vec = H.pbwt_states[ind][i];
				for (int j=(int)vec.size()-1; j>=0 && idxHaps_ref.size() < k_lim; --j) {
					const unsigned int h = (unsigned int)vec[j];
					if (seen[h] != stamp) { seen[h] = stamp; idxHaps_ref.push_back(h); }
				}
			}
		}
		std::sort(idxHaps_ref.begin(), idxHaps_ref.end());
	}
	else if (Kpbwt >= (int)H.n_ref_haps)
	{
		use_list = false;
		//Cache hit: the full-panel selection produces the same derived state every
		//time, so reuse the result of the previous build (see header for details).
		if (cached_full_panel_n == H.n_ref_haps) return;
		idxHaps_ref.resize(H.n_ref_haps);
		std::iota(idxHaps_ref.begin(), idxHaps_ref.end(), 0);
	}
	//Kpbwt == 0 easy: just go here..
	if (use_list && (H.list_states[hapid].size() > 0 || H.list_states[hapid+ploidyM1].size() > 0))
	{
		std::copy(H.list_states[hapid].begin(), H.list_states[hapid].end(), std::back_inserter(idxHaps_ref));
		if (ploidyM1) std::copy(H.list_states[hapid+1].begin(), H.list_states[hapid+1].end(), std::back_inserter(idxHaps_ref));
		std::sort(idxHaps_ref.begin(), idxHaps_ref.end());
		idxHaps_ref.erase(std::unique(idxHaps_ref.begin(), idxHaps_ref.end()), idxHaps_ref.end());
	}

	//Check #states
	n_states = idxHaps_ref.size();
	if (n_states == 0) vrb.error("States for individual " + std::to_string(ind) + " are zero. Error during selection.");

	//Update rare-site linked lists (P5/P10: flat arena, zero 111k vector::clear())
	rare_nodes.clear();
	int * __restrict__ rhead = rare_head.data();
	const unsigned int * __restrict__ states = idxHaps_ref.data();
	for (unsigned int k = 0 ; k < n_states ; ++k) {
		const auto & shap = H.ShapRef[states[k]];
		const size_t n_r = shap.size();
		const int * __restrict__ sp = shap.data();
		for (size_t r = 0 ; r < n_r ; ++r) {
			const int site = sp[r];
			const int node_idx = (int)rare_nodes.size();
			rare_nodes.push_back({k, rhead[site]});
			rhead[site] = node_idx;
		}
	}

	//Update var_type
	monomorphic_sites.clear();
	polymorphic_sites.clear();
	common_lrel.clear();
	rare_rel_sites.clear();
	unsigned char * __restrict__ vtype = var_type.data();
	unsigned int lrel_cur = 0;
	for (unsigned int l = 0 ; l < n_tot_sites ; ++l) {
		if (H.flag_common[l]) {
			vtype[l] = TYPE_COMMON;
			polymorphic_sites.push_back(l);
			common_lrel.push_back(lrel_cur++);
		} else if (rhead[l] != -1) {
			vtype[l] = TYPE_RARE;
			polymorphic_sites.push_back(l);
			rare_rel_sites.emplace_back(l, lrel_cur++);
		} else {
			vtype[l] = TYPE_MONO;
			monomorphic_sites.push_back(l);
		}
	}

	//Build bitmatrix Hvar
	Hvar.reallocate(polymorphic_sites.size(), n_states);

	// Wave 9.5: Adaptive common-site Hvar extraction:
	// - Large UKB-scale ref panels (HvarRefT non-empty): haplotype-major 64B loads + AVX-512 _mm512_movepi8_mask
	//   with outer cb (512-site band) loop so Hvar writes stay L2-resident even on 4 Mb chunks.
	// - Smaller dense-selection ref panels (Nrh <= 32768): site-major LSB-first HvarRef + BMI2 _pext_u64.
	if (!H.HvarRefT.empty() && !common_lrel.empty()) {
		const uint8_t * __restrict__ refT = H.HvarRefT.data();
		const size_t refT_stride = H.HvarRefT_stride;
		const unsigned int n_com = (unsigned int)common_lrel.size();
		const size_t n_com_bytes = (size_t)((n_com + 7u) >> 3);
		const unsigned int * __restrict__ clrel = common_lrel.data();
		unsigned char * __restrict__ hvar_base = Hvar.bytes;
		const size_t hvar_stride = (size_t)(Hvar.n_cols >> 3);

		alignas(64) uint8_t tile[64][64];
		alignas(64) uint8_t col8[8][64];

		for (size_t cb = 0; cb < n_com_bytes; cb += 64u) {
			const size_t nb = std::min((size_t)64u, n_com_bytes - cb);
			for (unsigned int k0 = 0; k0 < n_states; k0 += 64u) {
				const unsigned int cnt = std::min(64u, n_states - k0);
				const size_t byte_off = (size_t)(k0 >> 3);
				const size_t out_bytes = (size_t)((cnt + 7u) >> 3);

				for (unsigned int j = 0; j < cnt; ++j) {
					std::memcpy(tile[j], refT + (size_t)states[k0 + j] * refT_stride + cb, 64u);
				}
				if (cnt < 64u) {
					std::memset(tile[cnt], 0, (size_t)(64u - cnt) * 64u);
				}

				for (size_t b = 0; b < nb; b += 8u) {
					const size_t bn = std::min((size_t)8u, nb - b);
					for (unsigned int j = 0; j < 64u; ++j) {
						uint64_t q;
						std::memcpy(&q, &tile[j][b], 8);
						col8[0][j] = (uint8_t)(q);
						col8[1][j] = (uint8_t)(q >> 8);
						col8[2][j] = (uint8_t)(q >> 16);
						col8[3][j] = (uint8_t)(q >> 24);
						col8[4][j] = (uint8_t)(q >> 32);
						col8[5][j] = (uint8_t)(q >> 40);
						col8[6][j] = (uint8_t)(q >> 48);
						col8[7][j] = (uint8_t)(q >> 56);
					}
					for (size_t bi = 0; bi < bn; ++bi) {
						const unsigned int s_base = (unsigned int)((cb + b + bi) << 3);
						const unsigned int s_end = std::min(s_base + 8u, n_com);
#if defined(__AVX512F__) && defined(__AVX512BW__)
						__m512i v = _mm512_load_si512((const void *)col8[bi]);
						for (unsigned int s = s_base; s < s_end; ++s) {
							const uint64_t w64 = (uint64_t)_mm512_movepi8_mask(v);
							std::memcpy(hvar_base + (size_t)clrel[s] * hvar_stride + byte_off, &w64, out_bytes);
							v = _mm512_add_epi8(v, v);
						}
#else
						for (unsigned int s = s_base; s < s_end; ++s) {
							const unsigned int sh = 7u - (s - s_base);
							uint64_t w64 = 0ULL;
							for (unsigned int j = 0; j < 64u; ++j)
								w64 |= (uint64_t)((col8[bi][j] >> sh) & 1u) << j;
							std::memcpy(hvar_base + (size_t)clrel[s] * hvar_stride + byte_off, &w64, out_bytes);
						}
#endif
					}
				}
			}
		}
	} else if (H.HvarRef.bytes && !common_lrel.empty()) {
		bool strictly_sorted = true;
		for (unsigned int k = 1; k < n_states; ++k) {
			if (states[k] <= states[k - 1]) { strictly_sorted = false; break; }
		}
		const unsigned int n_com = (unsigned int)common_lrel.size();
		const unsigned int * __restrict__ clrel = common_lrel.data();
		if (strictly_sorted) {
			const unsigned long ref_row_bytes = H.HvarRef.n_cols >> 3;
			const unsigned int n_full_qwords = (unsigned int)(ref_row_bytes >> 3);
			const unsigned int tail_bytes = (unsigned int)(ref_row_bytes & 7UL);
			pext_chunks.clear();
			unsigned int k = 0;
			while (k < n_states) {
				const unsigned int w = states[k] >> 6;
				uint64_t mask = 0ULL;
				unsigned int cnt = 0;
				while (k < n_states && (states[k] >> 6) == w) {
					mask |= (1ULL << (states[k] & 63u));
					++cnt;
					++k;
				}
				pext_chunks.push_back({w, mask, cnt});
			}
			const size_t n_chunks = pext_chunks.size();
			const bool has_tail_chunk = (n_chunks > 0 && pext_chunks.back().word_idx == n_full_qwords);
			const size_t n_full_chunks = has_tail_chunk ? (n_chunks - 1) : n_chunks;
			const pext_chunk_t * __restrict__ chunks = pext_chunks.data();

			for (unsigned int lcom = 0; lcom < n_com; ++lcom) {
				const unsigned char * __restrict__ ref_row = H.HvarRef.rowBytes(lcom);
				unsigned char * __restrict__ out_ptr = Hvar.rowBytes(clrel[lcom]);
				uint64_t acc = 0ULL;
				unsigned int acc_bits = 0;
				for (size_t c = 0; c < n_full_chunks; ++c) {
					uint64_t raw;
					std::memcpy(&raw, ref_row + ((size_t)chunks[c].word_idx << 3), 8);
					const uint64_t ext = _pext_u64(raw, chunks[c].mask);
					const unsigned int sum = acc_bits + chunks[c].cnt;
					acc |= (ext << acc_bits);
					if (sum >= 64u) {
						std::memcpy(out_ptr, &acc, 8);
						out_ptr += 8;
						acc = (ext >> 1) >> (63u - acc_bits);
						acc_bits = sum - 64u;
					} else {
						acc_bits = sum;
					}
				}
				if (has_tail_chunk) {
					uint64_t raw = 0ULL;
					std::memcpy(&raw, ref_row + ((size_t)n_full_qwords << 3), tail_bytes);
					const uint64_t ext = _pext_u64(raw, chunks[n_full_chunks].mask);
					const unsigned int sum = acc_bits + chunks[n_full_chunks].cnt;
					acc |= (ext << acc_bits);
					if (sum >= 64u) {
						std::memcpy(out_ptr, &acc, 8);
						out_ptr += 8;
						acc = (ext >> 1) >> (63u - acc_bits);
						acc_bits = sum - 64u;
					} else {
						acc_bits = sum;
					}
				}
				while (acc_bits >= 8u) {
					*out_ptr++ = (unsigned char)(acc & 0xFFu);
					acc >>= 8;
					acc_bits -= 8u;
				}
				if (acc_bits > 0u) {
					const unsigned char keep_mask = (unsigned char)(~((1u << acc_bits) - 1u));
					*out_ptr = (unsigned char)((*out_ptr & keep_mask) | (unsigned char)(acc & ((1u << acc_bits) - 1u)));
				}
			}
		} else {
			const unsigned int n_states_full = (n_states / 8) * 8;
			for (unsigned int lcom = 0; lcom < n_com; ++lcom) {
				const unsigned char * ref_row = H.HvarRef.rowBytes(lcom);
				const unsigned int lrel = clrel[lcom];
				unsigned char * hvar_row = Hvar.rowBytes(lrel);
				auto ref_bit = [ref_row](const unsigned int col) { return (unsigned char)((ref_row[col >> 3] >> (col & 7u)) & 1); };
				for (unsigned int k = 0; k < n_states_full; k += 8) {
					hvar_row[k >> 3] =
						(ref_bit(states[k+0]) << 0) | (ref_bit(states[k+1]) << 1) |
						(ref_bit(states[k+2]) << 2) | (ref_bit(states[k+3]) << 3) |
						(ref_bit(states[k+4]) << 4) | (ref_bit(states[k+5]) << 5) |
						(ref_bit(states[k+6]) << 6) | (ref_bit(states[k+7]) << 7);
				}
				for (unsigned int k = n_states_full; k < n_states; ++k)
					Hvar.setLsb(lrel, k, H.HvarRef.getLsb(lcom, states[k]));
			}
		}
	}

	// Fill active rare-site rows directly from rare_rel_sites
	const rare_node_t * __restrict__ rnodes = rare_nodes.data();
	for (const auto & pr : rare_rel_sites) {
		const unsigned int labs = pr.first;
		const unsigned int lrel = pr.second;
		const bool maj = major_alleles[labs];
		Hvar.set(lrel, maj);
		const unsigned char minor_bit = (unsigned char)(!maj);
		for (int e = rhead[labs]; e != -1; e = rnodes[e].next)
			Hvar.setLsb(lrel, rnodes[e].k, minor_bit);
		rhead[labs] = -1;
	}

	//We just rebuilt polymorphic_sites, so any previously computed t/nt are stale.
	//Mark the full-panel cache as valid only if we actually took that path.
	transitions_valid = false;
	cached_full_panel_n = use_list ? 0 : H.n_ref_haps;
}

void conditioning_set::updateTransitions()
{
	if (polymorphic_sites.size() == 0) return;
	if (transitions_valid) return;
	t.resize(polymorphic_sites.size() - 1);
	nt.resize(polymorphic_sites.size() - 1);
	for (int l = 1 ; l < polymorphic_sites.size() ; l ++)
	{
		t[l-1] = std::clamp(-expm1(nrho * (mapG.vec_pos[polymorphic_sites[l]]->cm - mapG.vec_pos[polymorphic_sites[l-1]]->cm)), 1e-7, one_l);
		nt[l-1] = 1.0f-t[l-1];
	}
	transitions_valid = true;
}
