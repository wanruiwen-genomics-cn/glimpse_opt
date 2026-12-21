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

#include <chunker/chunker_header.h>
#include <htslib/bgzf.h>
#include <htslib/tbx.h>
#include <cstring>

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

// Fast short-circuit scan of VCF INFO field for single-integer AC and AN tags.
// Returns true iff both AC and AN are present as single non-negative integers (matching bcf_get_info_int32 nAC==1 && nAN==1).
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

} // namespace

void chunker::readData(std::string fmain, std::string region, long int nthreads) {
	tac.clock();
	vrb.title("Reading input files");
	vrb.progress("  * Reading              : [" + fmain + "]");

	// P11 + P7 fast path: detect BGZF-compressed indexed VCF and stream raw BGZF blocks directly,
	// avoiding htslib VCF->BCF full INFO parsing (70+ unused tags) and tbx_parse1 overhead.
	bool use_fast_bgzf_vcf = false;
	htsFile * probe = hts_open(fmain.c_str(), "r");
	if (probe) {
		const htsFormat * fmt = hts_get_format(probe);
		if (fmt && fmt->format == vcf && fmt->compression == bgzf) {
			tbx_t * tbx = tbx_index_load(fmain.c_str());
			if (tbx) {
				bcf_hdr_t * hdr = bcf_hdr_read(probe);
				if (hdr) {
					if (whole_chr) {
						int nseq = 0;
						const char ** seq = tbx_seqnames(tbx, &nseq);
						for (int i = 0; i < nseq; ++i) {
							if (seq[i] != region) continue;
							bcf_hrec_t * hrec = bcf_hdr_get_hrec(hdr, BCF_HL_CTG, "ID", seq[i], NULL);
							int hkey = hrec ? bcf_hrec_find_key(hrec, "length") : -1;
							if (hkey >= 0) contig_len = atol(hrec->vals[hkey]);
							if (contig_len <= 0) contig_len = 1248956422;
							break;
						}
						free(seq);
					}

					hts_pos_t reg_beg = 0, reg_end = HTS_POS_MAX;
					const char * colon = hts_parse_reg64(region.c_str(), &reg_beg, &reg_end);
					std::string target_chr = colon ? region.substr(0, (size_t)(colon - region.c_str())) : region;
					hts_itr_t * itr = tbx_itr_querys(tbx, region.c_str());
					if (itr != nullptr) {
						use_fast_bgzf_vcf = true;
						int n_variants = 0;
						int n_comm_variants_cnt = 0;

						if (itr->n_off > 0) {
							BGZF * bgzf = bgzf_open(fmain.c_str(), "r");
							if (!bgzf) vrb.error("Failed to open file: " + fmain);
							if (nthreads > 1) bgzf_mt(bgzf, (int)nthreads, 256);
							if (bgzf_seek(bgzf, itr->off[0].u, SEEK_SET) < 0) {
								bgzf_close(bgzf);
								vrb.error("Impossible to jump to region [" + region + "] in [" + fmain + "]");
							}

							const size_t READ_CHUNK = 1u << 20; // 1 MiB
							std::vector<char> buf(READ_CHUNK + (1u << 16));
							size_t carry = 0;
							bool seen_target_chr = false;
							bool stop_reading = false;
							const char * tchr = target_chr.data();
							const size_t tchr_len = target_chr.size();

							positions_all_mb.reserve(1 << 20);
							all2common.reserve(1 << 20);
							positions_common_mb.reserve(1 << 19);
							common2all.reserve(1 << 19);

							while (!stop_reading) {
								if (buf.size() < carry + READ_CHUNK) buf.resize(carry + READ_CHUNK);
								ssize_t nread = bgzf_read(bgzf, buf.data() + carry, READ_CHUNK);
								if (nread < 0) {
									bgzf_close(bgzf);
									vrb.error("Error while reading [" + fmain + "]");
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
									const size_t chr_len = (size_t)(t0 - line);
									if (chr_len != tchr_len || std::memcmp(line, tchr, tchr_len) != 0) {
										if (seen_target_chr) { stop_reading = true; break; }
										continue;
									}
									seen_target_chr = true;

									// Col 1: POS (1-based)
									const char * p1 = t0 + 1;
									const char * t1 = (const char *)std::memchr(p1, '\t', (size_t)(line_end - p1));
									if (!t1) continue;
									long int pos_1 = 0;
									for (const char * q = p1; q < t1; ++q) pos_1 = pos_1 * 10 + (*q - '0');
									const hts_pos_t pos_0 = (hts_pos_t)(pos_1 - 1);
									if (pos_0 >= reg_end) { stop_reading = true; break; }

									// Col 2: ID
									const char * p2 = t1 + 1;
									const char * t2 = (const char *)std::memchr(p2, '\t', (size_t)(line_end - p2));
									if (!t2) continue;

									// Col 3: REF
									const char * p3 = t2 + 1;
									const char * t3 = (const char *)std::memchr(p3, '\t', (size_t)(line_end - p3));
									if (!t3) continue;
									const hts_pos_t ref_len = (hts_pos_t)(t3 - p3);
									if (pos_0 + ref_len <= reg_beg) continue;

									// Col 4: ALT -> check biallelic (n_allele == 2)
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

									// Col 7: INFO
									const char * p7 = t6 + 1;
									const char * t7 = (const char *)std::memchr(p7, '\t', (size_t)(line_end - p7));
									const char * info_end = t7 ? t7 : line_end;

									int vAC = 0, vAN = 0;
									if (!extract_ac_an_fast(p7, info_end, vAC, vAN)) {
										bgzf_close(bgzf);
										tbx_itr_destroy(itr);
										bcf_hdr_destroy(hdr);
										tbx_destroy(tbx);
										hts_close(probe);
										vrb.error("VCF/BCF needs AC/AN INFO fields to be present");
									}

									n_variants++;
									if (n_comm_variants_cnt < 1) chrID = target_chr;
									double MAF = std::min(((vAN - vAC) * 1.0f) / (vAN), (vAC * 1.0f) / (vAN));
									const bool is_common = MAF >= sparse_maf;

									const long int idx = (long int)positions_all_mb.size();
									positions_all_mb.push_back(pos_1);
									all2common.push_back(n_comm_variants_cnt);
									if (is_common) {
										positions_common_mb.push_back(pos_1);
										common2all.push_back(idx);
										n_comm_variants_cnt++;
									}
								}

								if (at_eof) break;
								carry = (size_t)(end - cur);
								if (carry > 0) std::memmove(buf.data(), cur, carry);
							}
							bgzf_close(bgzf);
						}

						tbx_itr_destroy(itr);
						bcf_hdr_destroy(hdr);
						tbx_destroy(tbx);
						hts_close(probe);
						vrb.bullet("Input file read      : [" + fmain + "] (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
						vrb.bullet("#variants            : [" + stb.str(n_variants) + " total | " +  stb.str(n_variants-n_comm_variants_cnt) + " rare | " +  stb.str(n_comm_variants_cnt) +" common]");
						return;
					}
					bcf_hdr_destroy(hdr);
				}
				tbx_destroy(tbx);
			}
		}
		hts_close(probe);
	}

	// Fallback path: BCF, non-BGZF VCF, or non-standard region expression via htslib synced reader.
	bcf_srs_t * sr =  bcf_sr_init();
	sr->collapse = COLLAPSE_NONE;
	sr->require_index = 1;
	sr->max_unpack = BCF_UN_INFO;

	if (nthreads > 1) bcf_sr_set_threads(sr, nthreads);
	if (bcf_sr_set_regions(sr, region.c_str(), 0) == -1) vrb.error("Impossible to jump to region [" + region + "] in [" + fmain + "]");
	if(!(bcf_sr_add_reader (sr, fmain.c_str())))
	{
		//we do not build an index here, as the target and reference panel could be accessed in parallel
		if (sr->errnum != idx_load_failed) vrb.error("Failed to open file: " + fmain + "");
		else vrb.error("Failed to load index of the file: " + fmain + "");
	}

	if (whole_chr)
	{
		const char **seq;
		int i, nseq;
		tbx_t *tbx = NULL;
		hts_idx_t *idx = NULL;

		if ( hts_get_format(sr->readers[0].file)->format==vcf )
		{
			tbx = tbx_index_load(fmain.c_str());
			if ( !tbx ) { vrb.error("Could not load index for VCF: " + fmain); }
		}
		else if ( hts_get_format(sr->readers[0].file)->format==bcf )
		{
			idx = bcf_index_load(fmain.c_str());
			if ( !idx ) { vrb.error("Could not load index for BCF: " + fmain); }
		}
		else  vrb.error("Could not detect the file type as VCF or BCF: " + fmain);

		seq = tbx ? tbx_seqnames(tbx, &nseq) : bcf_index_seqnames(idx, sr->readers[0].header, &nseq);
		for (i=0; i<nseq; i++)
		{
			if (seq[i] != region) continue;
	        bcf_hrec_t *hrec = sr ? bcf_hdr_get_hrec(sr->readers[0].header, BCF_HL_CTG, "ID", seq[i], NULL) : NULL;
	        int hkey = hrec ? bcf_hrec_find_key(hrec, "length") : -1;

			if (hkey>=0) contig_len = atol(hrec->vals[hkey]);
			if (contig_len <= 0) contig_len = 1248956422;
			break;
		}
		free(seq);
		if (tbx) tbx_destroy(tbx);
		if (idx) hts_idx_destroy(idx);

	}

	int n_variants = 0;
	int n_comm_variants_cnt=0;
	int *itmp=NULL;
	int rAC=0, nAC=0, *vAC = NULL;
	int rAN=0, nAN=0, *vAN = NULL;

	bcf1_t * line_main;
	while (bcf_sr_next_line (sr)) {
		line_main =  bcf_sr_get_line(sr, 0);
		if (line_main->n_allele == 2)
		{
			n_variants++;
			if (n_comm_variants_cnt < 1) chrID = bcf_hdr_id2name(sr->readers[0].header, line_main->rid);
			rAC = bcf_get_info_int32(sr->readers[0].header, line_main, "AC", &vAC, &nAC);
			rAN = bcf_get_info_int32(sr->readers[0].header, line_main, "AN", &vAN, &nAN);
			if ((nAC!=1)||(nAN!=1)) vrb.error("VCF/BCF needs AC/AN INFO fields to be present");
			//Classify variant
			double MAF = std::min(((vAN[0] - vAC[0])*1.0f)/(vAN[0]), (vAC[0]*1.0f)/(vAN[0]));
			const bool is_common = MAF >= sparse_maf;

			positions_all_mb.push_back(line_main->pos + 1);
			all2common.push_back(n_comm_variants_cnt);
			if (is_common)
			{
				positions_common_mb.push_back(line_main->pos + 1);
				common2all.push_back(positions_all_mb.size()-1);
				n_comm_variants_cnt++;
			}
		}
	}
	if (sr->errnum && sr->errnum != no_eof) vrb.error("Error while reading [" + fmain + "]: " + std::string(bcf_sr_strerror(sr->errnum)));
	bcf_sr_destroy(sr);
	if (itmp) free(itmp);
	if (vAC) free(vAC);
	if (vAN) free(vAN);
	vrb.bullet("Input file read      : [" + fmain + "] (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
	vrb.bullet("#variants            : [" + stb.str(n_variants) + " total | " +  stb.str(n_variants-n_comm_variants_cnt) + " rare | " +  stb.str(n_comm_variants_cnt) +" common]");
}
