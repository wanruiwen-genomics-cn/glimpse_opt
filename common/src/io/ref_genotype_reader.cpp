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


#include <io/ref_genotype_reader.h>
#include <htslib/bgzf.h>
#include <htslib/tbx.h>
#include <cstring>
#include <cctype>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#if defined(__AVX2__) || defined(__BMI2__)
#include <immintrin.h>
#endif

#ifdef __XSI__
#include "c_api.h"
#endif

namespace {

inline bool parse_nonneg_int(const char * p, const char * end, int & out) {
	if (p >= end || *p < '0' || *p > '9') return false;
	long long v = 0;
	while (p < end && *p >= '0' && *p <= '9') {
		v = v * 10 + (*p - '0');
		if (v > 2147483647LL) return false;
		++p;
	}
	if (p != end) return false;
	out = (int)v;
	return true;
}

inline bool extract_ac_an_fast(const char * info, const char * info_end, int & out_ac, int & out_an) {
	bool has_ac = false, has_an = false;
	const char * p = info;
	while (p < info_end) {
		const char * tok = p;
		const char * semi = (const char *)std::memchr(p, ';', (size_t)(info_end - p));
		const char * tok_end = semi ? semi : info_end;
		const size_t len = (size_t)(tok_end - tok);
		if (len >= 4 && tok[0] == 'A' && tok[2] == '=') {
			if (!has_ac && tok[1] == 'C') {
				if (!parse_nonneg_int(tok + 3, tok_end, out_ac)) return false;
				has_ac = true;
				if (has_an) return true;
			} else if (!has_an && tok[1] == 'N') {
				if (!parse_nonneg_int(tok + 3, tok_end, out_an)) return false;
				has_an = true;
				if (has_ac) return true;
			}
		}
		p = semi ? (semi + 1) : info_end;
	}
	return has_ac && has_an;
}

inline unsigned char toupper_ascii(char c) {
	return (c >= 'a' && c <= 'z') ? (unsigned char)(c - 32) : (unsigned char)c;
}

// Exact replica of htslib bcf_get_variant_types() for a biallelic (ref, alt) record.
inline int8_t compute_variant_type_biallelic(const char * ref, size_t rlen, const char * alt, size_t alen) {
	constexpr int ORIG_VAR_TYPES = VCF_SNP | VCF_MNP | VCF_INDEL | VCF_OTHER | VCF_BND | VCF_OVERLAP;
	if (alen == 1 && alt[0] == '*') return (int8_t)(VCF_OVERLAP & ORIG_VAR_TYPES);
	if (rlen == 1 && alen == 1) {
		if (alt[0] == '.' || ref[0] == alt[0]) return (int8_t)VCF_REF;
		if (alt[0] == 'X') return (int8_t)VCF_REF;
		return (int8_t)VCF_SNP;
	}
	if (alen > 0 && alt[0] == '<') {
		if (alen >= 3 && alt[1] == 'X' && alt[2] == '>') return (int8_t)VCF_REF;
		if (alen >= 3 && alt[1] == '*' && alt[2] == '>') return (int8_t)VCF_REF;
		if (alen == 9 && std::memcmp(alt + 1, "NON_REF>", 8) == 0) return (int8_t)VCF_REF;
		return (int8_t)VCF_OTHER;
	}
	if (alen > 0 && (alt[0] == ']' || alt[0] == '[')) return (int8_t)VCF_BND;

	size_t ri = 0, ai = 0;
	while (ri < rlen && ai < alen && toupper_ascii(ref[ri]) == toupper_ascii(alt[ai])) { ++ri; ++ai; }
	if (ai < alen && ri == rlen) {
		if (alt[alen - 1] == ']' || alt[alen - 1] == '[') return (int8_t)VCF_BND;
		return (int8_t)(VCF_INDEL & ORIG_VAR_TYPES);
	} else if (ri < rlen && ai == alen) {
		return (int8_t)(VCF_INDEL & ORIG_VAR_TYPES);
	} else if (ri == rlen && ai == alen) {
		return (int8_t)VCF_REF;
	}
	size_t re = rlen - 1, ae = alen - 1;
	if (alt[ae] == ']' || alt[ae] == '[') return (int8_t)VCF_BND;
	while (re > ri && ae > ai && toupper_ascii(ref[re]) == toupper_ascii(alt[ae])) { --re; --ae; }
	if (ae == ai) {
		if (re == ri) return (int8_t)VCF_SNP;
		if (toupper_ascii(ref[re]) == toupper_ascii(alt[ae])) return (int8_t)(VCF_INDEL & ORIG_VAR_TYPES);
		return (int8_t)VCF_OTHER;
	} else if (re == ri) {
		if (toupper_ascii(ref[re]) == toupper_ascii(alt[ae])) return (int8_t)(VCF_INDEL & ORIG_VAR_TYPES);
		return (int8_t)VCF_OTHER;
	}
	return (int8_t)(((re - ri) == (ae - ai)) ? VCF_MNP : VCF_OTHER);
}

static constexpr uint8_t REV4[16] = {
	0x0, 0x8, 0x4, 0xC, 0x2, 0xA, 0x6, 0xE,
	0x1, 0x9, 0x5, 0xD, 0x3, 0xB, 0x7, 0xF
};

inline void parse_one_sample_gt(const char * tok, const char * tok_end, int ploidy, bool & a0, bool & a1) {
	// Parse first allele (before '|', '/', ':', or end)
	const char * p = tok;
	a0 = (p < tok_end && p[0] == '1' && (p + 1 == tok_end || p[1] == '|' || p[1] == '/' || p[1] == ':'));
	if (ploidy == 2) {
		while (p < tok_end && *p != '|' && *p != '/' && *p != ':') ++p;
		if (p < tok_end && (*p == '|' || *p == '/')) {
			++p;
			a1 = (p < tok_end && p[0] == '1' && (p + 1 == tok_end || p[1] == ':' || p[1] == '\t'));
		} else {
			a1 = false;
		}
	} else {
		a1 = false;
	}
}

} // namespace

std::map<std::string, int> mapPloidy = {
		{"1",1},
		{"2",2}
};

ref_genotype_reader::ref_genotype_reader(
		ref_haplotype_set & _H,
		variant_map & _V,
		const std::string _region,
		const float _sparse_maf,
		const bool _keep_mono) :
				H(_H), V(_V), region(_region),
				sparse_maf(_sparse_maf), n_ref_samples(0), keep_mono(_keep_mono)
{
	H.sparse_maf = _sparse_maf;
}

ref_genotype_reader::~ref_genotype_reader()
{
}

void ref_genotype_reader::set_ploidy_ref(const int ngt_ref, const int* gt_arr_ref, const int ngt_arr_ref)
{
	int max_ploidy_ref = 0;
	int n_ref_haploid = 0;

	if (gt_arr_ref == nullptr || ngt_ref==0) vrb.error("Error setting ploidy while reading the first record.");

	max_ploidy_ref = ngt_ref/n_ref_samples;
	if (max_ploidy_ref < 1 || max_ploidy_ref > 2 || ngt_ref%n_ref_samples != 0) vrb.error("Max ploidy of the reference panel cannot be set to neither 1 or 2.");

	ploidy_ref_samples = std::vector<int> (n_ref_samples,2);

	if (max_ploidy_ref == 1)
	{
		n_ref_haploid=n_ref_samples;
		for(int i = 0 ; i < n_ref_samples ; ++i) ploidy_ref_samples[i] = 1;
	}
	else
	{
		for(int i = 0 ; i < n_ref_samples ; ++i)
		{
			if (gt_arr_ref[max_ploidy_ref*i+1] == bcf_int32_vector_end)
			{
				ploidy_ref_samples[i]=1;
				++n_ref_haploid;
			}
		}
	}
	H.n_ref_haps = n_ref_haploid + 2*(n_ref_samples-n_ref_haploid);

	//Allocate some parts of haplotype set
	H.allocate();

	//Verbose
	vrb.bullet("VCF/BCF scanning [Nr=" + stb.str(n_ref_samples) + " (Nrh=" + stb.str(n_ref_haploid) + " - Nrd=" + stb.str(n_ref_samples-n_ref_haploid) + ")" + "]");
	vrb.bullet("VCF/BCF scanning [Reg=" + V.input_gregion + " / L=" + stb.str(H.n_tot_sites) + "] [" + stb.str(tac.rel_time()*1.0/1000, 2) + "s]");
	vrb.wait("  * Reference panel parsing");
	tac.clock();
}


void ref_genotype_reader::initReader(bcf_srs_t *sr, const std::string fref, int nthreads)
{
	sr->require_index = 1;
	if (bcf_sr_set_regions(sr, region.c_str(), 0) == -1) vrb.error("Impossible to jump to region [" + region + "] in [" + fref + "]");
	if (bcf_sr_set_targets(sr, region.c_str(), 0, 0) == -1) vrb.error("Impossible to set target region [" + region + "] in [" + fref + "]");

	if (nthreads>1) bcf_sr_set_threads(sr, nthreads);

	//Opening files
	if(!(bcf_sr_add_reader (sr, fref.c_str())))
	{
		//we do not build an index here, as the target and reference panel could be accessed in parallel
		if (sr->errnum != idx_load_failed) vrb.error("Failed to open file: " + fref + "");
		else vrb.error("Failed to load index of the file: " + fref + "");
	}
}

bool ref_genotype_reader::readRefPanelFastBGZF(const std::string & fref, int nthreads)
{
#ifdef __XSI__
	return false;
#endif
	// Probe file format, header, and tabix index (only ~1 ms).
	htsFile * probe = hts_open(fref.c_str(), "r");
	if (!probe) return false;
	const htsFormat * fmt = hts_get_format(probe);
	if (!fmt || fmt->format != vcf || fmt->compression != bgzf) {
		hts_close(probe);
		return false;
	}
	tbx_t * tbx = tbx_index_load(fref.c_str());
	if (!tbx) {
		hts_close(probe);
		return false;
	}
	bcf_hdr_t * hdr = bcf_hdr_read(probe);
	if (!hdr) {
		tbx_destroy(tbx);
		hts_close(probe);
		return false;
	}
	n_ref_samples = bcf_hdr_nsamples(hdr);
	if (n_ref_samples == 0) {
		bcf_hdr_destroy(hdr);
		tbx_destroy(tbx);
		hts_close(probe);
		vrb.error("The reference panel [" + fref + "] has no samples (is it a sites-only file?). GLIMPSE2_split_reference needs the phased haplotypes of the reference panel.");
	}

	hts_pos_t reg_beg = 0, reg_end = HTS_POS_MAX;
	const char * colon = hts_parse_reg64(region.c_str(), &reg_beg, &reg_end);
	std::string target_chr = colon ? region.substr(0, (size_t)(colon - region.c_str())) : region;
	hts_itr_t * itr = tbx_itr_querys(tbx, region.c_str());
	if (!itr) {
		bcf_hdr_destroy(hdr);
		tbx_destroy(tbx);
		hts_close(probe);
		return false;
	}

	vrb.wait("  * VCF/BCF scanning");
	tac.clock();

	BGZF * bgzf = bgzf_open(fref.c_str(), "r");
	if (!bgzf) {
		tbx_itr_destroy(itr);
		bcf_hdr_destroy(hdr);
		tbx_destroy(tbx);
		hts_close(probe);
		return false;
	}
	if (nthreads > 1) bgzf_mt(bgzf, nthreads, 256);
	if (itr->n_off > 0) {
		if (bgzf_seek(bgzf, itr->off[0].u, SEEK_SET) < 0) {
			bgzf_close(bgzf);
			tbx_itr_destroy(itr);
			bcf_hdr_destroy(hdr);
			tbx_destroy(tbx);
			hts_close(probe);
			vrb.error("Impossible to jump to region [" + region + "] in [" + fref + "]");
		}
	}

	H.n_tot_sites = 0;
	H.n_com_sites = 0;
	H.n_rar_sites = 0;
	H.n_com_sites_hq = 0;

	bool warning_out = false;
	bool ploidy_inited = false;
	bool all_diploid = false;
	int n_ref_haploid = 0;
	size_t row_bytes = 0;
	hts_pos_t prev_pos = -1;

	std::vector<unsigned char> hvar_buf;
	const size_t READ_CHUNK = 2u << 20; // 2 MiB
	std::vector<char> buf(READ_CHUNK + (1u << 18));
	size_t carry = 0;
	bool seen_target_chr = false;
	bool stop_reading = false;
	const char * tchr = target_chr.data();
	const size_t tchr_len = target_chr.size();

	if (itr->n_off > 0) {
		while (!stop_reading) {
			if (buf.size() < carry + READ_CHUNK) buf.resize(carry + READ_CHUNK);
			ssize_t nread = bgzf_read(bgzf, buf.data() + carry, READ_CHUNK);
			if (nread < 0) {
				bgzf_close(bgzf);
				tbx_itr_destroy(itr);
				bcf_hdr_destroy(hdr);
				tbx_destroy(tbx);
				hts_close(probe);
				vrb.error("Error while reading the reference panel [" + fref + "]");
			}
			const size_t total = carry + (size_t)nread;
			if (total == 0) break;

			const char * cur = buf.data();
			const char * end = buf.data() + total;
			const bool at_eof = (nread == 0);

			while (cur < end) {
				const char * nl = (const char *)std::memchr(cur, '\n', (size_t)(end - cur));
				if (!nl) {
					if (!at_eof) break;
					nl = end;
				}
				const char * line = cur;
				const char * line_end = nl;
				if (line_end > line && line_end[-1] == '\r') --line_end;
				cur = (nl < end) ? (nl + 1) : end;

				if (line >= line_end || line[0] == '#') continue;

				// Col 0: CHROM
				const char * t0 = (const char *)std::memchr(line, '\t', (size_t)(line_end - line));
				if (!t0) continue;
				if ((size_t)(t0 - line) != tchr_len || std::memcmp(line, tchr, tchr_len) != 0) {
					if (seen_target_chr) { stop_reading = true; break; }
					continue;
				}
				seen_target_chr = true;

				// Col 1: POS (1-based)
				const char * p1 = t0 + 1;
				const char * t1 = (const char *)std::memchr(p1, '\t', (size_t)(line_end - p1));
				if (!t1) continue;
				hts_pos_t pos_1 = 0;
				for (const char * q = p1; q < t1; ++q) pos_1 = pos_1 * 10 + (*q - '0');
				const hts_pos_t pos_0 = pos_1 - 1;
				if (pos_0 >= reg_end) { stop_reading = true; break; }

				// Col 2: ID
				const char * p2 = t1 + 1;
				const char * t2 = (const char *)std::memchr(p2, '\t', (size_t)(line_end - p2));
				if (!t2) continue;

				// Col 3: REF
				const char * p3 = t2 + 1;
				const char * t3 = (const char *)std::memchr(p3, '\t', (size_t)(line_end - p3));
				if (!t3) continue;
				const size_t ref_len = (size_t)(t3 - p3);
				if (pos_0 + (hts_pos_t)ref_len <= reg_beg) continue;

				// Col 4: ALT -> must be biallelic (n_allele == 2)
				const char * p4 = t3 + 1;
				const char * t4 = (const char *)std::memchr(p4, '\t', (size_t)(line_end - p4));
				if (!t4) continue;
				const size_t alt_len = (size_t)(t4 - p4);
				if (alt_len == 0 || (alt_len == 1 && p4[0] == '.') || std::memchr(p4, ',', alt_len) != nullptr) continue;

				// Col 5: QUAL
				const char * p5 = t4 + 1;
				const char * t5 = (const char *)std::memchr(p5, '\t', (size_t)(line_end - p5));
				if (!t5) continue;

				// Col 6: FILTER
				const char * p6 = t5 + 1;
				const char * t6 = (const char *)std::memchr(p6, '\t', (size_t)(line_end - p6));
				if (!t6) continue;

				// Col 7: INFO -> AC & AN
				const char * p7 = t6 + 1;
				const char * t7 = (const char *)std::memchr(p7, '\t', (size_t)(line_end - p7));
				if (!t7) continue;

				int vAC = 0, vAN = 0;
				if (!extract_ac_an_fast(p7, t7, vAC, vAN)) {
					bgzf_close(bgzf);
					tbx_itr_destroy(itr);
					bcf_hdr_destroy(hdr);
					tbx_destroy(tbx);
					hts_close(probe);
					vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
				}
				const unsigned int info_calt = (unsigned int)vAC;
				const unsigned int info_cref = (unsigned int)(vAN - vAC);

				if (std::min(info_calt, info_cref) == 0 && !keep_mono) {
					if (!warning_out) {
						vrb.warning("Monomorphic site found [AC field] in reference panel at position: " + std::to_string(pos_1) + ". ALL monomorphic variants will be skipped. Please check your reference panel file. Use the --keep-monomorphic-ref-sites option to force GLIMPSE to use monomorphic sites in the reference panel. This warning is shown only once.");
						warning_out = true;
					}
					continue;
				}

				// Col 8: FORMAT (must start with GT)
				const char * p8 = t7 + 1;
				const char * t8 = (const char *)std::memchr(p8, '\t', (size_t)(line_end - p8));
				if (!t8) continue;
				const size_t fmt_len = (size_t)(t8 - p8);
				const bool fmt_only_gt = (fmt_len == 2 && p8[0] == 'G' && p8[1] == 'T');
				const bool fmt_starts_gt = fmt_only_gt || (fmt_len > 2 && p8[0] == 'G' && p8[1] == 'T' && p8[2] == ':');
				if (!fmt_starts_gt) {
					// Rare non-standard FORMAT order: fall back cleanly to htslib path
					bgzf_close(bgzf);
					tbx_itr_destroy(itr);
					bcf_hdr_destroy(hdr);
					tbx_destroy(tbx);
					hts_close(probe);
					// Reset any partial state before fallback
					V.vec_pos.clear();
					H.flag_common.clear();
					H.major_alleles.clear();
					H.common2tot.clear();
					H.ShapRef.clear();
					H.n_tot_sites = H.n_com_sites = H.n_rar_sites = H.n_com_sites_hq = H.n_ref_haps = 0;
					return false;
				}

				const char * gt_start = t8 + 1;

				// Detect sample ploidy on the very first accepted site
				if (!ploidy_inited) {
					ploidy_ref_samples.assign(n_ref_samples, 2);
					n_ref_haploid = 0;
					const char * gp = gt_start;
					for (int s = 0; s < n_ref_samples; ++s) {
						const char * gtab = (const char *)std::memchr(gp, '\t', (size_t)(line_end - gp));
						const char * gend = gtab ? gtab : line_end;
						const char * gcol = (const char *)std::memchr(gp, ':', (size_t)(gend - gp));
						const char * gsub = gcol ? gcol : gend;
						bool has_sep = false;
						for (const char * q = gp; q < gsub; ++q) {
							if (*q == '|' || *q == '/') { has_sep = true; break; }
						}
						if (!has_sep) {
							ploidy_ref_samples[s] = 1;
							++n_ref_haploid;
						}
						gp = gtab ? (gtab + 1) : line_end;
					}
					all_diploid = (n_ref_haploid == 0);
					H.n_ref_haps = (unsigned int)(n_ref_haploid + 2 * (n_ref_samples - n_ref_haploid));
					const unsigned int n_cols_padded = H.n_ref_haps + ((H.n_ref_haps % 8) ? (8 - (H.n_ref_haps % 8)) : 0);
					row_bytes = n_cols_padded >> 3;
					H.ShapRef.resize(H.n_ref_haps);
					ploidy_inited = true;
				}

				// Classify variant (exact float/double arithmetic matching scanGenotypesCommon)
				double MAF = std::min(info_cref * 1.0f / (info_cref + info_calt), info_calt * 1.0f / (info_cref + info_calt));
				const bool is_common = (MAF >= sparse_maf);
				const bool major = (info_calt > info_cref);
				const unsigned int i_site = H.n_tot_sites;

				H.flag_common.push_back(is_common);
				H.major_alleles.push_back(major);
				H.n_com_sites += is_common;
				H.n_rar_sites += !is_common;
				if (is_common) H.common2tot.push_back((int)i_site);
				H.n_tot_sites++;

				const int8_t line_type = compute_variant_type_biallelic(p3, ref_len, p4, alt_len);
				const bool is_hq = (line_type == VCF_SNP) && (pos_0 != prev_pos);
				H.n_com_sites_hq += (is_common && is_hq);

				V.push(new variant((int32_t)pos_1, std::string(p2, (size_t)(t2 - p2)), std::string(p3, ref_len), std::string(p4, alt_len), (uint8_t)line_type, (int32_t)V.size(), info_cref, info_calt, is_hq));
				prev_pos = pos_0;

				// Parse GT columns directly into HvarRef (common) or ShapRef (rare)
				unsigned int cref = 0, calt = 0;
				const char * p = gt_start;

				if (is_common) {
					const size_t row_off = hvar_buf.size();
					hvar_buf.resize(row_off + row_bytes, 0);
					unsigned char * __restrict__ row = hvar_buf.data() + row_off;

					if (all_diploid && fmt_only_gt) {
						int s = 0;
						int idx_hap = 0;
#if defined(__BMI2__)
						constexpr uint64_t BASE_00     = 0x09307c3009307c30ULL; // "0|0\t0|0\t"
						constexpr uint64_t ALLELE_MASK = 0x0001000100010001ULL;
						constexpr uint64_t CHECK_MASK  = ~ALLELE_MASK;
						// Fast loop: 4 diploid samples = 16 bytes = 8 haplotypes = 1 packed output byte
						while (s + 4 <= n_ref_samples && p + 16 <= line_end) {
							uint64_t w0, w1;
							std::memcpy(&w0, p, 8);
							std::memcpy(&w1, p + 8, 8);
							if (((w0 & CHECK_MASK) == BASE_00) && ((w1 & CHECK_MASK) == BASE_00)) {
								if (w0 == BASE_00 && w1 == BASE_00) {
									// Common case: all 8 alleles are 0 -> row byte already 0
									cref += 8;
								} else {
									const uint64_t e0 = _pext_u64(w0, ALLELE_MASK);
									const uint64_t e1 = _pext_u64(w1, ALLELE_MASK);
									const unsigned char b = (unsigned char)((REV4[e0] << 4) | REV4[e1]);
									row[idx_hap >> 3] = b;
									const unsigned int c1 = (unsigned int)__builtin_popcount((unsigned int)b);
									calt += c1;
									cref += 8u - c1;
								}
								p += 16;
								s += 4;
								idx_hap += 8;
								continue;
							}
							// Fallback for 1 non-standard sample, then resume aligned if possible
							const char * tab = (const char *)std::memchr(p, '\t', (size_t)(line_end - p));
							const char * tend = tab ? tab : line_end;
							bool a0, a1;
							parse_one_sample_gt(p, tend, 2, a0, a1);
							if (a0) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; } else ++cref;
							++idx_hap;
							if (a1) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; } else ++cref;
							++idx_hap;
							++s;
							p = tab ? (tab + 1) : line_end;
						}
#endif
						for (; s < n_ref_samples; ++s) {
							const char * tab = (const char *)std::memchr(p, '\t', (size_t)(line_end - p));
							const char * tend = tab ? tab : line_end;
							bool a0, a1;
							parse_one_sample_gt(p, tend, 2, a0, a1);
							if (a0) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; } else ++cref;
							++idx_hap;
							if (a1) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; } else ++cref;
							++idx_hap;
							p = tab ? (tab + 1) : line_end;
						}
					} else {
						int idx_hap = 0;
						for (int s = 0; s < n_ref_samples; ++s) {
							const char * tab = (const char *)std::memchr(p, '\t', (size_t)(line_end - p));
							const char * tend = tab ? tab : line_end;
							const int pl = ploidy_ref_samples[s];
							bool a0, a1;
							parse_one_sample_gt(p, tend, pl, a0, a1);
							if (a0) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; } else ++cref;
							++idx_hap;
							if (pl == 2) {
								if (a1) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; } else ++cref;
								++idx_hap;
							}
							p = tab ? (tab + 1) : line_end;
						}
					}
				} else {
					// Rare site: only record haplotypes carrying !major into H.ShapRef[idx_hap]
					if (all_diploid && fmt_only_gt) {
						int s = 0;
						int idx_hap = 0;
#if defined(__AVX2__)
						alignas(32) static const char MAJ0_32[32] = {
							'0','|','0','\t','0','|','0','\t','0','|','0','\t','0','|','0','\t',
							'0','|','0','\t','0','|','0','\t','0','|','0','\t','0','|','0','\t'
						};
						alignas(32) static const char MAJ1_32[32] = {
							'1','|','1','\t','1','|','1','\t','1','|','1','\t','1','|','1','\t',
							'1','|','1','\t','1','|','1','\t','1','|','1','\t','1','|','1','\t'
						};
						const __m256i v_maj = _mm256_load_si256((const __m256i *)(major ? MAJ1_32 : MAJ0_32));
						while (s + 8 <= n_ref_samples && p + 32 <= line_end) {
							const __m256i chunk = _mm256_loadu_si256((const __m256i *)p);
							if ((unsigned int)_mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, v_maj)) == 0xFFFFFFFFu) {
								p += 32;
								s += 8;
								idx_hap += 16;
								if (major) calt += 16; else cref += 16;
								continue;
							}
							// At least one minor allele or non-standard sample in these 8 samples: scan 8 samples scalarly
							const int s_lim = s + 8;
							for (; s < s_lim; ++s) {
								const char * tab = (const char *)std::memchr(p, '\t', (size_t)(line_end - p));
								const char * tend = tab ? tab : line_end;
								bool a0, a1;
								parse_one_sample_gt(p, tend, 2, a0, a1);
								if (a0 != major) H.ShapRef[idx_hap].push_back((int)i_site);
								if (a0) ++calt; else ++cref;
								++idx_hap;
								if (a1 != major) H.ShapRef[idx_hap].push_back((int)i_site);
								if (a1) ++calt; else ++cref;
								++idx_hap;
								p = tab ? (tab + 1) : line_end;
							}
						}
#endif
						for (; s < n_ref_samples; ++s) {
							const char * tab = (const char *)std::memchr(p, '\t', (size_t)(line_end - p));
							const char * tend = tab ? tab : line_end;
							bool a0, a1;
							parse_one_sample_gt(p, tend, 2, a0, a1);
							if (a0 != major) H.ShapRef[idx_hap].push_back((int)i_site);
							if (a0) ++calt; else ++cref;
							++idx_hap;
							if (a1 != major) H.ShapRef[idx_hap].push_back((int)i_site);
							if (a1) ++calt; else ++cref;
							++idx_hap;
							p = tab ? (tab + 1) : line_end;
						}
					} else {
						int idx_hap = 0;
						for (int s = 0; s < n_ref_samples; ++s) {
							const char * tab = (const char *)std::memchr(p, '\t', (size_t)(line_end - p));
							const char * tend = tab ? tab : line_end;
							const int pl = ploidy_ref_samples[s];
							bool a0, a1;
							parse_one_sample_gt(p, tend, pl, a0, a1);
							if (a0 != major) H.ShapRef[idx_hap].push_back((int)i_site);
							if (a0) ++calt; else ++cref;
							++idx_hap;
							if (pl == 2) {
								if (a1 != major) H.ShapRef[idx_hap].push_back((int)i_site);
								if (a1) ++calt; else ++cref;
								++idx_hap;
							}
							p = tab ? (tab + 1) : line_end;
						}
					}
				}

				if (cref != info_cref || calt != info_calt) {
					bgzf_close(bgzf);
					tbx_itr_destroy(itr);
					bcf_hdr_destroy(hdr);
					tbx_destroy(tbx);
					hts_close(probe);
					vrb.error("AC/AN INFO fields in VCF are inconsistent with GT field, update the values in the VCF");
				}
			}

			if (at_eof) break;
			carry = (size_t)(end - cur);
			if (carry > 0) std::memmove(buf.data(), cur, carry);
		}
	}

	bgzf_close(bgzf);
	tbx_itr_destroy(itr);
	bcf_hdr_destroy(hdr);
	tbx_destroy(tbx);
	hts_close(probe);

	if (H.n_tot_sites == 0) vrb.error("No variants to be imputed in files");

	// Finalize bitmatrix HvarRef with exact zero-padded rows/cols matching bitmatrix::allocate()
	H.HvarRef.allocate(H.n_com_sites, H.n_ref_haps);
	if (!hvar_buf.empty()) std::memcpy(H.HvarRef.bytes, hvar_buf.data(), hvar_buf.size());

	vrb.bullet("VCF/BCF scanning [L=" + stb.str(H.n_tot_sites) + " (Lrare= " + stb.str(H.n_rar_sites) + " (" + stb.str(((float)H.n_rar_sites/H.n_tot_sites)*100.0, 1) + "%) - Lcommon= " + stb.str(H.n_com_sites) + " - hq= " + stb.str(H.n_com_sites)  + " (" + stb.str(((float)H.n_com_sites/H.n_tot_sites)*100.0, 1) + "%))]");
	vrb.bullet("VCF/BCF scanning [Nr=" + stb.str(n_ref_samples) + " (Nrh=" + stb.str(n_ref_haploid) + " - Nrd=" + stb.str(n_ref_samples-n_ref_haploid) + ")" + "]");
	vrb.bullet("Reference panel parsing done (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
	return true;
}

bool ref_genotype_reader::readRefPanelFastBCF(const std::string & fref, int nthreads)
{
#ifdef __XSI__
	return false;
#endif
	// Probe for indexed BCF file
	htsFile * probe = hts_open(fref.c_str(), "r");
	if (!probe) return false;
	const htsFormat * fmt = hts_get_format(probe);
	const bool is_bcf = (fmt && fmt->format == bcf);
	hts_close(probe);
	if (!is_bcf) return false;

	vrb.wait("  * VCF/BCF scanning");
	tac.clock();

	bcf_srs_t * sr = bcf_sr_init();
	const int io_threads = (nthreads > 1) ? std::min(nthreads, 16) : 1;
	initReader(sr, fref, io_threads);
	sr->max_unpack = BCF_UN_INFO;

	const bcf_hdr_t * hdr = sr->readers[0].header;
	n_ref_samples = bcf_hdr_nsamples(hdr);
	if (n_ref_samples == 0) {
		bcf_sr_destroy(sr);
		vrb.error("The reference panel [" + fref + "] has no samples (is it a sites-only file?). GLIMPSE2_split_reference needs the phased haplotypes of the reference panel.");
	}

	H.n_tot_sites = 0;
	H.n_com_sites = 0;
	H.n_rar_sites = 0;
	H.n_com_sites_hq = 0;

	bool warning_out = false;
	bool ploidy_inited = false;
	bool all_diploid = false;
	int n_ref_haploid = 0;
	size_t row_bytes = 0;
	int prev_pos = -1;

	std::vector<unsigned char> hvar_buf;
	int * vAC = nullptr, * vAN = nullptr;
	int nAC = 0, nAN = 0;

	constexpr int BATCH = 32;
	const int P = (nthreads > 1 && n_ref_samples >= 64) ? std::min(nthreads, 16) : 1;

	// Persistent local worker pool for parallel GT decoding across records
	std::mutex pmtx;
	std::condition_variable pcv, pdone;
	std::function<void(int)> ptask;
	uint64_t pgen = 0;
	int pactive = 0;
	bool pstop = false;
	std::vector<std::thread> workers;
	if (P > 1) {
		workers.reserve(P - 1);
		for (int tid = 1; tid < P; ++tid) {
			workers.emplace_back([&, tid]() {
				uint64_t seen = 0;
				for (;;) {
					std::function<void(int)> fn;
					{
						std::unique_lock<std::mutex> lk(pmtx);
						pcv.wait(lk, [&]() { return pstop || pgen != seen; });
						if (pstop) return;
						seen = pgen;
						fn = ptask;
					}
					fn(tid);
					{
						std::lock_guard<std::mutex> lk(pmtx);
						if (--pactive == 0) pdone.notify_one();
					}
				}
			});
		}
	}
	auto run_local_par = [&](const std::function<void(int)> & fn) {
		if (P <= 1) { fn(0); return; }
		{
			std::lock_guard<std::mutex> lk(pmtx);
			ptask = fn;
			pactive = P - 1;
			++pgen;
			pcv.notify_all();
		}
		fn(0);
		{
			std::unique_lock<std::mutex> lk(pmtx);
			pdone.wait(lk, [&]() { return pactive == 0; });
		}
	};

	struct BatchItem {
		bcf1_t * rec = nullptr;
		unsigned int i_site = 0;
		bool is_common = false;
		bool major = false;
		size_t row_off = 0;
		unsigned int info_cref = 0;
		unsigned int info_calt = 0;
		std::vector<int> rare_haps;
	};
	std::vector<BatchItem> batch(BATCH);
	for (int b = 0; b < BATCH; ++b) batch[b].rec = bcf_init1();
	std::vector<int*> w_gt(P, nullptr);
	std::vector<int> w_mgt(P, 0);
	std::atomic<bool> ac_mismatch{false};
	int nb = 0;

	auto flush_batch = [&]() {
		if (nb == 0) return;
		std::atomic<int> next_b(0);
		run_local_par([&](int tid) {
			for (;;) {
				const int b = next_b.fetch_add(1, std::memory_order_relaxed);
				if (b >= nb) break;
				BatchItem & it = batch[b];
				it.rare_haps.clear();
				unsigned int cref = 0, calt = 0;

				bcf_unpack(it.rec, BCF_UN_FMT);
				const bcf_fmt_t * fmt_gt = bcf_get_fmt(hdr, it.rec, "GT");

				if (all_diploid && fmt_gt && fmt_gt->type == BCF_BT_INT8 && fmt_gt->n == 2 && it.rec->n_sample == n_ref_samples) {
					const int8_t * __restrict__ gp = (const int8_t *)fmt_gt->p;
					const int n_haps = n_ref_samples * 2;
					if (it.is_common) {
						unsigned char * __restrict__ row = hvar_buf.data() + it.row_off;
						int h = 0;
						for (; h + 8 <= n_haps; h += 8) {
							const unsigned int a0 = ((uint8_t)(gp[h + 0] - 4) <= 1u);
							const unsigned int a1 = ((uint8_t)(gp[h + 1] - 4) <= 1u);
							const unsigned int a2 = ((uint8_t)(gp[h + 2] - 4) <= 1u);
							const unsigned int a3 = ((uint8_t)(gp[h + 3] - 4) <= 1u);
							const unsigned int a4 = ((uint8_t)(gp[h + 4] - 4) <= 1u);
							const unsigned int a5 = ((uint8_t)(gp[h + 5] - 4) <= 1u);
							const unsigned int a6 = ((uint8_t)(gp[h + 6] - 4) <= 1u);
							const unsigned int a7 = ((uint8_t)(gp[h + 7] - 4) <= 1u);
							const unsigned char byte_val = (unsigned char)(
								(a0 << 7) | (a1 << 6) | (a2 << 5) | (a3 << 4) |
								(a4 << 3) | (a5 << 2) | (a6 << 1) | a7);
							row[h >> 3] = byte_val;
							const unsigned int c1 = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
							calt += c1;
							cref += 8u - c1;
						}
						for (; h < n_haps; ++h) {
							if ((uint8_t)(gp[h] - 4) <= 1u) {
								row[h >> 3] |= (unsigned char)(1u << (7 - (h & 7)));
								++calt;
							} else {
								++cref;
							}
						}
					} else {
						const bool maj = it.major;
						const uint64_t maj_pat = maj ? 0x0404040404040404ULL : 0x0202020202020202ULL;
						int h = 0;
						for (; h + 8 <= n_haps; h += 8) {
							uint64_t w;
							std::memcpy(&w, gp + h, 8);
							if ((w & 0xFEFEFEFEFEFEFEFEULL) == maj_pat) {
								if (maj) calt += 8; else cref += 8;
								continue;
							}
							for (int j = 0; j < 8; ++j) {
								const bool a = ((uint8_t)(gp[h + j] - 4) <= 1u);
								if (a != maj) it.rare_haps.push_back(h + j);
								if (a) ++calt; else ++cref;
							}
						}
						for (; h < n_haps; ++h) {
							const bool a = ((uint8_t)(gp[h] - 4) <= 1u);
							if (a != maj) it.rare_haps.push_back(h);
							if (a) ++calt; else ++cref;
						}
					}
				} else {
					const int ngt = bcf_get_genotypes(hdr, it.rec, &w_gt[tid], &w_mgt[tid]);
					const int line_max_ploidy = ngt / n_ref_samples;
					const int * gt_arr = w_gt[tid];
					int idx_hap = 0;
					if (it.is_common) {
						unsigned char * __restrict__ row = hvar_buf.data() + it.row_off;
						for (int s = 0; s < n_ref_samples; ++s) {
							const int * ptr = gt_arr + s * line_max_ploidy;
							for (int j = 0; j < ploidy_ref_samples[s]; ++j) {
								const bool a = (bcf_gt_allele(ptr[j]) == 1);
								if (a) { row[idx_hap >> 3] |= (unsigned char)(1u << (7 - (idx_hap & 7))); ++calt; }
								else ++cref;
								++idx_hap;
							}
						}
					} else {
						const bool maj = it.major;
						for (int s = 0; s < n_ref_samples; ++s) {
							const int * ptr = gt_arr + s * line_max_ploidy;
							for (int j = 0; j < ploidy_ref_samples[s]; ++j) {
								const bool a = (bcf_gt_allele(ptr[j]) == 1);
								if (a != maj) it.rare_haps.push_back(idx_hap);
								if (a) ++calt; else ++cref;
								++idx_hap;
							}
						}
					}
				}

				if (cref != it.info_cref || calt != it.info_calt) {
					ac_mismatch.store(true, std::memory_order_relaxed);
				}
			}
		});

		// Merge rare carriers into H.ShapRef in exact ascending site order
		for (int b = 0; b < nb; ++b) {
			if (!batch[b].is_common) {
				const int sidx = (int)batch[b].i_site;
				for (int h : batch[b].rare_haps) H.ShapRef[h].push_back(sidx);
			}
		}
		nb = 0;
	};

	while (bcf_sr_next_line(sr)) {
		bcf1_t * line_ref = bcf_sr_get_line(sr, 0);
		if (!line_ref || line_ref->n_allele != 2) continue;

		bcf_get_info_int32(hdr, line_ref, "AC", &vAC, &nAC);
		bcf_get_info_int32(hdr, line_ref, "AN", &vAN, &nAN);
		if (nAC != 1 || nAN != 1) {
			vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
		}
		const unsigned int info_calt = (unsigned int)vAC[0];
		const unsigned int info_cref = (unsigned int)(vAN[0] - vAC[0]);
		if (std::min(info_calt, info_cref) == 0 && !keep_mono) {
			if (!warning_out) {
				vrb.warning("Monomorphic site found [AC field] in reference panel at position: " + std::to_string(line_ref->pos + 1) + ". ALL monomorphic variants will be skipped. Please check your reference panel file. Use the --keep-monomorphic-ref-sites option to force GLIMPSE to use monomorphic sites in the reference panel. This warning is shown only once.");
				warning_out = true;
			}
			continue;
		}

		// Detect sample ploidy once on the first accepted record
		if (!ploidy_inited) {
			int * gt0 = nullptr, mgt0 = 0;
			const int ngt0 = bcf_get_genotypes(hdr, line_ref, &gt0, &mgt0);
			if (!gt0 || ngt0 == 0) vrb.error("Error setting ploidy while reading the first record.");
			const int max_pl = ngt0 / n_ref_samples;
			if (max_pl < 1 || max_pl > 2 || ngt0 % n_ref_samples != 0)
				vrb.error("Max ploidy of the reference panel cannot be set to neither 1 or 2.");
			ploidy_ref_samples.assign(n_ref_samples, 2);
			n_ref_haploid = 0;
			if (max_pl == 1) {
				n_ref_haploid = n_ref_samples;
				std::fill(ploidy_ref_samples.begin(), ploidy_ref_samples.end(), 1);
			} else {
				for (int i = 0; i < n_ref_samples; ++i) {
					if (gt0[max_pl * i + 1] == bcf_int32_vector_end) {
						ploidy_ref_samples[i] = 1;
						++n_ref_haploid;
					}
				}
			}
			free(gt0);
			all_diploid = (n_ref_haploid == 0);
			H.n_ref_haps = (unsigned int)(n_ref_haploid + 2 * (n_ref_samples - n_ref_haploid));
			const unsigned int n_cols_padded = H.n_ref_haps + ((H.n_ref_haps % 8) ? (8 - (H.n_ref_haps % 8)) : 0);
			row_bytes = n_cols_padded >> 3;
			H.ShapRef.resize(H.n_ref_haps);
			ploidy_inited = true;
		}

		double MAF = std::min(info_cref * 1.0f / (info_cref + info_calt), info_calt * 1.0f / (info_cref + info_calt));
		const bool is_common = (MAF >= sparse_maf);
		const bool major = (info_calt > info_cref);
		const unsigned int i_site = H.n_tot_sites;

		H.flag_common.push_back(is_common);
		H.major_alleles.push_back(major);
		H.n_com_sites += is_common;
		H.n_rar_sites += !is_common;
		if (is_common) H.common2tot.push_back((int)i_site);
		H.n_tot_sites++;

		const int8_t line_type = bcf_get_variant_types(line_ref);
		const bool is_hq = (line_type == VCF_SNP) && (line_ref->pos != prev_pos);
		H.n_com_sites_hq += (is_common && is_hq);
		V.push(new variant(line_ref->pos + 1, std::string(line_ref->d.id), line_ref->d.allele[0], line_ref->d.allele[1], line_type, V.size(), info_cref, info_calt, is_hq));
		prev_pos = (int)line_ref->pos;

		BatchItem & it = batch[nb];
		bcf_copy(it.rec, line_ref);
		it.i_site = i_site;
		it.is_common = is_common;
		it.major = major;
		it.info_cref = info_cref;
		it.info_calt = info_calt;
		if (is_common) {
			it.row_off = hvar_buf.size();
			hvar_buf.resize(it.row_off + row_bytes, 0);
		} else {
			it.row_off = 0;
		}

		if (++nb == BATCH) {
			flush_batch();
			if (ac_mismatch.load(std::memory_order_relaxed)) break;
		}
	}
	if (!ac_mismatch.load(std::memory_order_relaxed)) flush_batch();

	if (P > 1) {
		{
			std::lock_guard<std::mutex> lk(pmtx);
			pstop = true;
			pcv.notify_all();
		}
		for (auto & th : workers) if (th.joinable()) th.join();
	}
	for (int b = 0; b < BATCH; ++b) bcf_destroy1(batch[b].rec);
	for (int t = 0; t < P; ++t) free(w_gt[t]);
	free(vAC);
	free(vAN);
	const int sr_err = sr->errnum;
	bcf_sr_destroy(sr);

	if (ac_mismatch.load(std::memory_order_relaxed))
		vrb.error("AC/AN INFO fields in VCF are inconsistent with GT field, update the values in the VCF");
	if (sr_err && sr_err != no_eof)
		vrb.error("Error while scanning the reference panel [" + fref + "]: " + std::string(bcf_sr_strerror(sr_err)));
	if (H.n_tot_sites == 0) vrb.error("No variants to be imputed in files");

	H.HvarRef.allocate(H.n_com_sites, H.n_ref_haps);
	if (!hvar_buf.empty()) std::memcpy(H.HvarRef.bytes, hvar_buf.data(), hvar_buf.size());

	vrb.bullet("VCF/BCF scanning [L=" + stb.str(H.n_tot_sites) + " (Lrare= " + stb.str(H.n_rar_sites) + " (" + stb.str(((float)H.n_rar_sites/H.n_tot_sites)*100.0, 1) + "%) - Lcommon= " + stb.str(H.n_com_sites) + " - hq= " + stb.str(H.n_com_sites) + " (" + stb.str(((float)H.n_com_sites/H.n_tot_sites)*100.0, 1) + "%))]");
	vrb.bullet("VCF/BCF scanning [Nr=" + stb.str(n_ref_samples) + " (Nrh=" + stb.str(n_ref_haploid) + " - Nrd=" + stb.str(n_ref_samples-n_ref_haploid) + ")" + "]");
	vrb.bullet("Reference panel parsing done (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
	return true;
}

void ref_genotype_reader::readRefPanel(std::string fref,int nthreads)
{
	if (stb.get_extension(fref) == "xsi") fref += "_var.bcf";
	else if (readRefPanelFastBGZF(fref, nthreads)) return;
	else if (readRefPanelFastBCF(fref, nthreads)) return;

	bcf_srs_t * sr_scan =  bcf_sr_init();
	initReader(sr_scan, fref, nthreads);

	scanGenotypesCommon(sr_scan,fref, 0);
	bcf_sr_destroy(sr_scan);

	bcf_srs_t * sr_parse =  bcf_sr_init();
	initReader(sr_parse, fref, nthreads);
	parseRefGenotypes(sr_parse,fref);
	bcf_sr_destroy(sr_parse);
}

void ref_genotype_reader::scanGenotypesCommon(bcf_srs_t * sr,const std::string fref, int ref_sr_n /* Reference reader number*/) {
	if(sr==nullptr) vrb.error("Error reading input files");

	vrb.wait("  * VCF/BCF scanning");
	tac.clock();

	//Scan Ref file
	#ifdef __XSI__
		n_ref_samples = c_xcf_nsamples(fref.c_str());
	#else
		n_ref_samples = bcf_hdr_nsamples(sr->readers[ref_sr_n].header);
	#endif
	if (n_ref_samples == 0) vrb.error("The reference panel [" + fref + "] has no samples (is it a sites-only file?). GLIMPSE2_split_reference needs the phased haplotypes of the reference panel.");
	H.n_tot_sites = 0;

	//Scan file
	int nset;
	bcf1_t * line_ref = NULL;
	int rAC=0, nAC=0, *vAC = NULL;
	int rAN=0, nAN=0, *vAN = NULL;
	unsigned int cref = 0, calt = 0;
	int n_inc_sites = 0;
	int n_mis_sites = 0;

	sr->max_unpack = BCF_UN_INFO;
	H.n_com_sites_hq=0;
	bool warning_out=false;
	int prev_pos=-1;

	while ((nset = bcf_sr_next_line (sr)))
	{
		if (bcf_sr_get_line(sr, ref_sr_n)->n_allele != 2) continue; //always ref
		line_ref =  bcf_sr_get_line(sr, ref_sr_n);

		//Get AC / AN
		rAC = bcf_get_info_int32(sr->readers[ref_sr_n].header, line_ref, "AC", &vAC, &nAC);
		rAN = bcf_get_info_int32(sr->readers[ref_sr_n].header, line_ref, "AN", &vAN, &nAN);
		if ((nAC!=1)||(nAN!=1)) vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
		calt = vAC[0]; cref = (vAN[0] - vAC[0]);

		if (std::min(calt, cref) == 0 && !keep_mono) { if (!warning_out) vrb.warning("Monomorphic site found [AC field] in reference panel at position: " + std::to_string(line_ref->pos + 1) + ". ALL monomorphic variants will be skipped. Please check your reference panel file. Use the --keep-monomorphic-ref-sites option to force GLIMPSE to use monomorphic sites in the reference panel. This warning is shown only once."); warning_out=true; continue;}

		//Classify variant
		double MAF = std::min(cref*1.0f/(cref+calt), calt*1.0f/(cref+calt));
		const bool is_common = MAF >= sparse_maf;
		H.flag_common.push_back(is_common);
		H.major_alleles.push_back(calt > cref);
		H.n_com_sites += is_common;
		H.n_rar_sites += !is_common;
		if (is_common) H.common2tot.push_back(H.n_tot_sites);//build sparse idx mapping
		H.n_tot_sites ++;

		int8_t line_type = bcf_get_variant_types(line_ref);
		H.n_com_sites_hq += is_common && line_type==VCF_SNP && (line_ref->pos != prev_pos);
		//Push new variant into map
		V.push(new variant (line_ref->pos + 1, std::string(line_ref->d.id), line_ref->d.allele[0], line_ref->d.allele[1], line_type, V.size(), cref, calt, line_type==VCF_SNP && (line_ref->pos != prev_pos)));
		prev_pos=line_ref->pos;
	}
	if (sr->errnum && sr->errnum != no_eof) vrb.error("Error while scanning the reference panel [" + fref + "]: " + std::string(bcf_sr_strerror(sr->errnum)));
	free(vAC);
	free(vAN);
	if (H.n_tot_sites == 0) vrb.error("No variants to be imputed in files");

	if (ref_sr_n > 0 /* warning relies on reader number */) {
		n_mis_sites=H.n_tot_sites-n_inc_sites;
		vrb.bullet("VCF/BCF scanning [Reg=" + region + " / L=" + stb.str(H.n_tot_sites) + " (Li= " + stb.str(n_inc_sites) + " (" + stb.str(((float)n_inc_sites/H.n_tot_sites)*100.0) + "%) - Lm= " + stb.str(n_mis_sites)  + " (" + stb.str(((float)n_mis_sites/H.n_tot_sites)*100.0) + "%))]");
		if (n_mis_sites > 0) vrb.warning("There are variants of the reference panel with no genotype likelihood in the target dataset. Please compute the likelihoods at all variants in the reference panel in order to use all the information of the sequencing reads.");
	}

	vrb.bullet("VCF/BCF scanning [L=" + stb.str(H.n_tot_sites) + " (Lrare= " + stb.str(H.n_rar_sites) + " (" + stb.str(((float)H.n_rar_sites/H.n_tot_sites)*100.0, 1) + "%) - Lcommon= " + stb.str(H.n_com_sites) + " - hq= " + stb.str(H.n_com_sites)  + " (" + stb.str(((float)H.n_com_sites/H.n_tot_sites)*100.0, 1) + "%))]");
}

void ref_genotype_reader::parseRefGenotypes(bcf_srs_t * sr,const std::string fref) {
	if(sr==nullptr) vrb.error("Error reading reference file");

	unsigned int i_site = 0, i_common =0, n_ref_unphased = 0;
	int ngt_ref, *gt_arr_ref = NULL, ngt_arr_ref = 0;
	bcf1_t * line_ref;
	float prog_step = 1.0/H.n_tot_sites;
	float prog_bar = 0.0;
	sr->max_unpack=BCF_UN_ALL;

	unsigned int cref = 0, calt = 0;
	int line_max_ploidy=0;
	int idx_ref_hap=0;
	bool a = false;
	int *ptr;
	float *ptr_f;

	#ifdef __XSI__
		c_xcf* c_xcf_p = c_xcf_new();
		c_xcf_add_readers(c_xcf_p, sr);
	#endif

	int rAC=0, nAC=0, *vAC = NULL;
	int rAN=0, nAN=0, *vAN = NULL;
	while (bcf_sr_next_line (sr))
	{
		if (bcf_sr_get_line(sr, 0)->n_allele != 2) continue; //always ref

		line_ref =  bcf_sr_get_line(sr, 0);

		rAC = bcf_get_info_int32(sr->readers[0].header, line_ref, "AC", &vAC, &nAC);
		rAN = bcf_get_info_int32(sr->readers[0].header, line_ref, "AN", &vAN, &nAN);
		if ((nAC!=1)||(nAN!=1)) vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
		calt = vAC[0]; cref = (vAN[0] - vAC[0]);

		if (std::min(calt, cref) == 0 && !keep_mono) continue;
		if (i_site >= H.n_tot_sites) vrb.error("The reference panel [" + fref + "] has more sites in the parsing pass than in the scanning pass (" + stb.str(H.n_tot_sites) + "); a read was probably cut short.");

		#ifdef __XSI__
			ngt_ref = c_xcf_get_genotypes(c_xcf_p, 0, sr->readers[0].header, line_ref, &gt_arr_ref, &ngt_arr_ref);
		#else
			ngt_ref = bcf_get_genotypes(sr->readers[0].header, line_ref, &gt_arr_ref, &ngt_arr_ref);
		#endif

		if (i_site==0) set_ploidy_ref(ngt_ref, gt_arr_ref, ngt_arr_ref);
		line_max_ploidy = ngt_ref/n_ref_samples;
		idx_ref_hap=0, cref = 0, calt = 0;

		if (H.flag_common[i_site])
		{
			for(int i = 0 ; i < n_ref_samples ; ++i) {
				ptr = gt_arr_ref + i*line_max_ploidy;
				for (int j=0; j<ploidy_ref_samples[i]; j++) {
					a = (bcf_gt_allele(ptr[j])==1);
					if (a) H.HvarRef.set(i_common, idx_ref_hap, a);
					++idx_ref_hap;
					a?++calt:++cref;
				}
			}
		}
		else
		{
			for(int i = 0 ; i < n_ref_samples ; ++i) {
				ptr = gt_arr_ref + i*line_max_ploidy;
				for (int j=0; j<ploidy_ref_samples[i]; j++) {
					a = (bcf_gt_allele(ptr[j])==1);
					if (a != H.major_alleles[i_site]) H.ShapRef[idx_ref_hap].push_back(i_site);
					++idx_ref_hap;
					a?++calt:++cref;
				}
			}
		}
		if ((cref!=V.vec_pos[i_site]->cref)||(calt!=V.vec_pos[i_site]->calt))
			vrb.error("AC/AN INFO fields in VCF are inconsistent with GT field, update the values in the VCF");
		i_common+=H.flag_common[i_site];
		i_site++;
		prog_bar+=prog_step;
		vrb.progress("  * Reference panel parsing ", prog_bar);
	}
	#ifdef __XSI__
		c_xcf_delete(c_xcf_p);
	#endif
	if (sr->errnum && sr->errnum != no_eof) vrb.error("Error while parsing the reference panel [" + fref + "]: " + std::string(bcf_sr_strerror(sr->errnum)));
	if (i_site != H.n_tot_sites) vrb.error("The reference panel [" + fref + "] has " + stb.str(i_site) + " sites in the parsing pass but " + stb.str(H.n_tot_sites) + " in the scanning pass; a read was probably cut short.");
	free(gt_arr_ref);

	// Report
	vrb.bullet("Reference panel parsing done ("+stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}
