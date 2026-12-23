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

#include <io/genotype_reader.h>
#include <io/retry_io.h>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <chrono>
#include <cstring>
#include <cerrno>
#include <unordered_map>
#include <numeric>
#ifdef __GLIBC__
#include <malloc.h>
#endif

std::map<std::string, int> mapPloidy = {
		{"1",1},
		{"2",2}
};

//Synced-reader pass result sentinels (distinct from htslib's bcf_sr_error codes, which are
//0..10). open_failed is 0 in htslib's enum and errnum is zero-initialized, so a raw errnum
//of 0 is ambiguous; these sentinels give the streaming passes an unambiguous nonzero code.
static constexpr int SR_OPEN_FAILED = -1;	//bcf_sr_add_reader failed to open/index
static constexpr int SR_TRUNCATED   = -2;	//scan/parse site counts disagree -> a pass was truncated

//Build a human-readable description of a synced-reader failure. bcf_sr_strerror returns an
//empty string for several codes (including the open_failed==0 case and anything we cannot
//map), so fall back to errno and, failing that, point at htslib's own [E::...] stderr lines
//which carry the real underlying cause (e.g. libcurl/bgzf errors when cloud-streaming).
static std::string describe_sr_error(int errnum, int saved_errno)
{
	const char * s = bcf_sr_strerror(errnum);
	if (s && s[0]) return std::string(s);
	if (saved_errno) return std::string(strerror(saved_errno));
	return "no detail available from htslib (error code " + std::to_string(errnum) + "); see the [E::...] messages above for the underlying cause";
}

genotype_reader::genotype_reader(
		haplotype_set & _H,
		genotype_set & _G,
		variant_map & _V,
		glimpse_mpileup & _M,
		const float _sparse_maf,
		const bool _inputGL,
		const bool _impute_refonly,
		const bool _keep_mono,
		const bool _use_gl_indels) :
				H(_H), G(_G), V(_V), M(_M),
				sparse_maf(_sparse_maf),
				inputGL(_inputGL), impute_refonly(_impute_refonly), n_ref_samples(0), keep_mono(_keep_mono), use_gl_indels(_use_gl_indels)
{
	H.sparse_maf = _sparse_maf;
}

genotype_reader::~genotype_reader() {
}
/*
void genotype_reader::readInitializingSamples(string ftext) {
	string buffer;
	input_file fd (ftext);
	while (getline(fd, buffer)) initializing_samples.insert(buffer);
	vrb.bullet("Subset of "+stb.str(initializing_samples.size()) + " samples used for initialization");
	fd.close();
}
*/
void genotype_reader::readSamplesFilePloidy(std::string ftext) {
	std::string buffer;
	input_file fd (ftext);
	if (fd.fail()) vrb.error("Cannot open samples file [" + ftext + "]");

	bool repeated_samples=false;
	std::vector<std::string> tokens(2);
	while (getline(fd, buffer))
	{
		if (stb.split(buffer, tokens) != 2) vrb.error("Samples file should contain two columns.");
		if (mapPloidy.find(tokens[1]) == mapPloidy.end()) vrb.error("Unrecognized ploidy. Accepted values: [1,2]");
		if (ploidy_samples.find(tokens[0]) == ploidy_samples.end()) ploidy_samples.insert(std::make_pair(tokens[0],mapPloidy[tokens[1]]));
		else repeated_samples=true;
	}
	// A file that opens but fails mid-read (e.g. a truncated .gz) ends the loop like end of file.
	if (fd.bad()) vrb.error("Cannot read samples file [" + ftext + "]; it may be truncated or corrupt");
	if (repeated_samples) vrb.warning("Repeated sample in the file. Kept first instance");
	if (ploidy_samples.empty()) vrb.warning("The samples file [" + ftext + "] lists no samples, so all target samples are treated as diploid.");
	fd.close();
}

void genotype_reader::set_ploidy_ref(bcf_srs_t * sr, int id_ref)
{
	int ngt_ref, *gt_arr_ref = NULL, ngt_arr_ref = 0;
	int max_ploidy_ref = 0;
	int n_ref_haploid = 0;

	ngt_ref = bcf_get_genotypes(sr->readers[id_ref].header, bcf_sr_get_line(sr, id_ref), &gt_arr_ref, &ngt_arr_ref);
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

	free(gt_arr_ref);

	//Allocate some parts of haplotype set
	H.allocate();

	//Verbose
	vrb.bullet("VCF/BCF scanning [Nm=" + stb.str(M.n_tar_samples) + " (Nmh=" + stb.str(M.n_tar_haploid) + " - Nmd=" + stb.str(M.n_tar_diploid) + ")" + " / Nr=" + stb.str(n_ref_samples) + " (Nrh=" + stb.str(n_ref_haploid) + " - Nrd=" + stb.str(n_ref_samples-n_ref_haploid) + ")" + "]");
	vrb.bullet("VCF/BCF scanning [Reg=" + V.input_gregion + " / L=" + stb.str(H.n_tot_sites) + "] [" + stb.str(tac.rel_time()*1.0/1000, 2) + "s]");
	vrb.wait("  * Reference panel parsing");
	tac.clock();
}



void genotype_reader::initReader(bcf_srs_t *sr, std::string& file, int nthreads)
{
	sr->require_index = 1;
	if (bcf_sr_set_regions(sr, V.input_gregion.c_str(), 0) == -1) vrb.error("Impossible to jump to region [" + V.input_gregion + "] in [" + file + "]");
	if (bcf_sr_set_targets(sr, V.input_gregion.c_str(), 0, 0) == -1) vrb.error("Impossible to set target region [" + V.input_gregion + "] in [" + file + "]");

	if (nthreads>1) bcf_sr_set_threads(sr, nthreads);

	//Opening files
	if(!(bcf_sr_add_reader (sr, file.c_str())))
	{
		//we do not build an index here, as the target and reference panel could be accessed in parallel
		if (sr->errnum != idx_load_failed) vrb.error("Failed to open file: " + file + "");
		else vrb.error("Failed to load index of the file: " + file + "");
	}
}

int genotype_reader::openTargetReader(bcf_srs_t *sr, std::string& file, int nthreads, std::string& err_out)
{
	sr->require_index = 1;
	//Region/target setup failures are deterministic config errors, not transient cloud
	//hiccups, so they stay fatal.
	if (bcf_sr_set_regions(sr, V.input_gregion.c_str(), 0) == -1) vrb.error("Impossible to jump to region [" + V.input_gregion + "] in [" + file + "]");
	if (bcf_sr_set_targets(sr, V.input_gregion.c_str(), 0, 0) == -1) vrb.error("Impossible to set target region [" + V.input_gregion + "] in [" + file + "]");

	if (nthreads>1) bcf_sr_set_threads(sr, nthreads);

	//A failed open/index load is the most common transient cloud-streaming failure; return
	//a nonzero code so the caller can retry instead of aborting here. Capture errno right
	//here (it carries the real cause, e.g. EPERM on a flaky GCS read) before bcf_sr_destroy
	//or anything else can clobber it; bcf_sr_strerror often returns nothing for open_failed.
	errno = 0;
	if(!(bcf_sr_add_reader (sr, file.c_str())))
	{
		err_out = "failed to open/index file: " + describe_sr_error(sr->errnum, errno);
		return SR_OPEN_FAILED;
	}
	return 0;
}

void genotype_reader::readGenotypesAndBAMs(std::string fref,int nthreads)
{
	bcf_srs_t * sr_scan =  bcf_sr_init();
	initReader(sr_scan, fref, nthreads);

	set_ploidy_tar();
	scanGenotypesCommon(sr_scan, 0);

	bcf_sr_destroy(sr_scan);

	bcf_srs_t * sr_parse =  bcf_sr_init();
	initReader(sr_parse, fref, nthreads);
	parseRefGenotypes(sr_parse);
	bcf_sr_destroy(sr_parse);
}

void genotype_reader::initReader(bcf_srs_t *sr, std::string& fmain, std::string& fref, int nthreads)
{
	sr->collapse = COLLAPSE_NONE;
	sr->require_index = 1;
	if (bcf_sr_set_regions(sr, V.input_gregion.c_str(), 0) == -1) vrb.error("Impossible to jump to region [" + V.input_gregion + "] in [" + fmain + "]");
	if (bcf_sr_set_targets(sr, V.input_gregion.c_str(), 0, 0) == -1) vrb.error("Impossible to set target region [" + V.input_gregion + "] in [" + fmain + "]");

	if (nthreads>1) bcf_sr_set_threads(sr, nthreads);

	//Opening files
	std::array<std::string,2> fnames = {fmain,fref};
	for (int reader_id=0; reader_id<2; ++reader_id)
	{
		if(!(bcf_sr_add_reader (sr, fnames[reader_id].c_str())))
		{
			//we do not build an index here, as the target and reference panel could be accessed in parallel
			if (sr->errnum != idx_load_failed) vrb.error("Failed to open file: " + fnames[reader_id] + "");
			else vrb.error("Failed to load index of the file: " + fnames[reader_id] + "");
		}
	}
}


void genotype_reader::readGenotypes(std::string fmain, std::string fref, int nthreads)
{
	vrb.bullet("Reading target GLs from [" + fmain + "] via synced-reader path (VCF/BCF reference panel) -- NO streaming retries on this path");
	bcf_srs_t * sr_scan =  bcf_sr_init();

	initReader(sr_scan, fmain, fref, nthreads);
	scanGenotypes(sr_scan);
	bcf_sr_destroy(sr_scan);

	bcf_srs_t * sr_parse =  bcf_sr_init();
	initReader(sr_parse, fmain, fref, nthreads);
	parseGenotypes(sr_parse);
	bcf_sr_destroy(sr_parse);
}

void genotype_reader::scanGenotypesCommon(bcf_srs_t * sr, int ref_sr_n /* Reference reader number*/) {
	if(sr==nullptr) vrb.error("Error reading input files");

	vrb.wait("  * VCF/BCF scanning");
	tac.clock();

	//Scan Ref file
	n_ref_samples = bcf_hdr_nsamples(sr->readers[ref_sr_n].header);
	if (n_ref_samples == 0) vrb.error("The reference panel [" + std::string(sr->readers[ref_sr_n].fname) + "] has no samples (is it a sites-only file?). GLIMPSE2_phase needs the phased haplotypes of the reference panel.");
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
	H.n_com_sites_hq = 0;
	bool warning_out =false;
	int prev_pos=-1;

	while ((nset = bcf_sr_next_line (sr)))
	{
		if (!bcf_sr_has_line(sr, ref_sr_n) || bcf_sr_get_line(sr, ref_sr_n)->n_allele != 2 || (nset < (ref_sr_n+1 /* warning relies on reader number */) && !impute_refonly)) continue; //always ref
		line_ref =  bcf_sr_get_line(sr, ref_sr_n);

		//Get AC / AN
		rAC = bcf_get_info_int32(sr->readers[ref_sr_n].header, line_ref, "AC", &vAC, &nAC);
		rAN = bcf_get_info_int32(sr->readers[ref_sr_n].header, line_ref, "AN", &vAN, &nAN);
		if ((nAC!=1)||(nAN!=1)) vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
		calt = vAC[0]; cref = (vAN[0] - vAC[0]);

		//TODO: Check AN for missing data too
		if (std::min(calt, cref) == 0 && !keep_mono) { if (!warning_out) vrb.warning("Monomorphic site found [AC field] in reference panel at position: " + stb.str(line_ref->pos + 1) + ". ALL monomorphic variants will be skipped. Please check your reference panel file. Use the --keep-monomorphic-ref-sites option to force GLIMPSE to use monomorphic sites in the reference panel. This warning is shown only once."); warning_out=true; continue;}
		if (ref_sr_n > 0 ) { /* warning relies on reader number */
			n_inc_sites += bcf_sr_has_line(sr, ref_sr_n-1);
		}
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
	if (sr->errnum) vrb.error("Error while scanning VCF/BCF file(s): " + std::string(bcf_sr_strerror(sr->errnum)));
	free(vAC);
	free(vAN);
	if (H.n_tot_sites == 0) vrb.error("No variants to be imputed in files");

	if (ref_sr_n > 0 /* warning relies on reader number */) {
		n_mis_sites=H.n_tot_sites-n_inc_sites;
		vrb.bullet("VCF/BCF scanning [Reg=" + V.input_gregion + " / L=" + stb.str(H.n_tot_sites) + " (Li= " + stb.str(n_inc_sites) + " (" + stb.str(((float)n_inc_sites/H.n_tot_sites)*100.0) + "%) - Lm= " + stb.str(n_mis_sites)  + " (" + stb.str(((float)n_mis_sites/H.n_tot_sites)*100.0) + "%))]");
		if (n_mis_sites > 0) vrb.warning("There are variants of the reference panel with no genotype likelihood in the target dataset. Please compute the likelihoods at all variants in the reference panel in order to use all the information of the sequencing reads.");
	}

	vrb.bullet("VCF/BCF scanning [L=" + stb.str(H.n_tot_sites) + " (Lrare= " + stb.str(H.n_rar_sites) + " (" + stb.str(((float)H.n_rar_sites/H.n_tot_sites)*100.0, 1) + "%) - Lcommon= " + stb.str(H.n_com_sites)  + " (" + stb.str(((float)H.n_com_sites/H.n_tot_sites)*100.0, 1) + "%))]");
}

void genotype_reader::scanGenotypes(bcf_srs_t * sr) {
	M.n_tar_samples = bcf_hdr_nsamples(sr->readers[0].header);
	M.tar_sample_names = std::vector<std::string> (M.n_tar_samples);

	for (int i = 0 ; i < M.n_tar_samples ; i ++)
		M.tar_sample_names[i] = std::string(sr->readers[0].header->samples[i]);

	scanGenotypesCommon(sr, 1);
	set_ploidy_tar();

}
void genotype_reader::readTarGenotypes(std::string fmain, int nthreads)
{
	// Single-pass streaming read (P1: eliminates 2x BCF decompression & header reopen)
	// + Wave 7: parallel batched BCF_UN_FMT decode & sample-partitioned GL/flat scatter
	// while preserving retry_with_backoff for transient cloud-streaming read errors.
	vrb.bullet("Reading target GLs from [" + fmain + "] via retry-enabled single-pass streaming path (binary reference panel)");
	bool ploidy_set = false;
	const int io_threads = (nthreads > 8) ? std::min(nthreads, 16) : std::min(nthreads, 8);

	vrb.wait("  * VCF/BCF parsing");
	tac.clock();
	retry_with_backoff("reading target GLs [" + fmain + "]", 3, std::chrono::seconds(1), [&]() -> attempt_result {
		std::string err;
		bcf_srs_t * sr = bcf_sr_init();
		const int open_err = openTargetReader(sr, fmain, io_threads, err);
		if (open_err) { bcf_sr_destroy(sr); return { false, false, err }; }

		if (!ploidy_set) {
			M.n_tar_samples = bcf_hdr_nsamples(sr->readers[0].header);
			M.tar_sample_names = std::vector<std::string>(M.n_tar_samples);
			for (int i = 0; i < M.n_tar_samples; ++i)
				M.tar_sample_names[i] = std::string(sr->readers[0].header->samples[i]);
			set_ploidy_tar(nthreads > 1 && M.n_tar_samples >= 64);
			ploidy_set = true;
		} else {
			for (int i = 0; i < (int)G.vecG.size(); ++i) {
				if (G.vecG[i]->gl_mode == 0) {
					std::fill(G.vecG[i]->GL.begin(), G.vecG[i]->GL.end(), (unsigned char)0);
				} else {
					G.vecG[i]->GL.clear();
					G.vecG[i]->GL_esc.clear();
				}
				std::fill(G.vecG[i]->flat.begin(), G.vecG[i]->flat.end(), true);
			}
		}

		const int max_ploidyP1 = H.max_ploidy + 1;
		const int n_tar = (int)H.n_tar_samples;
		const bool use_gl = inputGL;
		const bcf_hdr_t * hdr0 = sr->readers[0].header;

		if (nthreads > 1 && n_tar >= 64) {
			// P5b/P10: stream-encode GL directly during BCF_UN_STR batched read (skips full 3B*N*L dense allocation!)
			G.gl_codec = GLCodec();
			bool codec_ready = false;
			int max_seen_site = -1;
			for (int i = 0; i < n_tar; ++i) {
				genotype * gi = G.vecG[i];
				gi->GL.clear();
				gi->GL_esc.clear();
				gi->gl_mode = (gi->ploidy == 2) ? 2 : 1;
				gi->gl_codec = (gi->ploidy == 2) ? &G.gl_codec : nullptr;
			}

			// Helper: insert/replace a GL entry out-of-order (rare duplicate-pos records)
			auto insert_or_replace_gl = [&](genotype * gi, int sidx, unsigned char g0, unsigned char g1, unsigned char g2, bool was_nonflat) {
				const int ploidy = gi->ploidy;
				const int stride = ploidy + 1;
				if (gi->gl_mode == 2) {
					const uint8_t c = gi->gl_codec->encode(g0, g1, g2);
					size_t gpos = 0, epos = 0;
					const auto & fl = gi->flat;
					const auto & glv = gi->GL;
					for (int l = 0; l < sidx; ++l) {
						if (!fl[l]) {
							if (glv[gpos++] == 255u) epos += 3;
						}
					}
					if (was_nonflat) {
						const uint8_t old_c = glv[gpos];
						gi->GL[gpos] = c;
						if (old_c == 255u && c == 255u) {
							gi->GL_esc[epos] = g0; gi->GL_esc[epos + 1] = g1; gi->GL_esc[epos + 2] = g2;
						} else if (old_c == 255u) {
							gi->GL_esc.erase(gi->GL_esc.begin() + epos, gi->GL_esc.begin() + epos + 3);
						} else if (c == 255u) {
							const unsigned char tri[3] = {g0, g1, g2};
							gi->GL_esc.insert(gi->GL_esc.begin() + epos, tri, tri + 3);
						}
					} else {
						gi->GL.insert(gi->GL.begin() + gpos, c);
						if (c == 255u) {
							const unsigned char tri[3] = {g0, g1, g2};
							gi->GL_esc.insert(gi->GL_esc.begin() + epos, tri, tri + 3);
						}
					}
				} else {
					size_t gpos = 0;
					for (int l = 0; l < sidx; ++l) if (!gi->flat[l]) gpos += stride;
					if (was_nonflat) {
						gi->GL[gpos] = g0; gi->GL[gpos + 1] = g1;
						if (ploidy > 1) gi->GL[gpos + 2] = g2;
					} else {
						const unsigned char vals[3] = {g0, g1, g2};
						gi->GL.insert(gi->GL.begin() + gpos, vals, vals + stride);
					}
				}
			};

			// Wave 7: unpack only STR on main thread; defer FORMAT decode & scatter to worker pool
			sr->max_unpack = BCF_UN_STR;
			constexpr int BATCH = 32;
			const int P = std::min(nthreads, 32);

			// Persistent lightweight local worker pool for this read pass
			std::mutex pmtx;
			std::condition_variable pcv, pdone;
			std::function<void(int)> ptask;
			uint64_t pgen = 0;
			int pactive = 0;
			bool pstop = false;
			std::vector<std::thread> workers;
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
			auto run_local_par = [&](const std::function<void(int)> & fn) {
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

			std::vector<bcf1_t*> batch_rec(BATCH);
			for (int b = 0; b < BATCH; ++b) batch_rec[b] = bcf_init1();
			std::vector<int> batch_site(BATCH, 0);
			std::vector<uint8_t> batch_valid(BATCH, 0);
			std::vector<int*> batch_pl(BATCH, nullptr);
			std::vector<int> batch_npl(BATCH, 0);
			std::vector<float*> batch_gl(BATCH, nullptr);
			std::vector<int> batch_ngl(BATCH, 0);
			std::mutex err_mtx;
			std::string val_err;
			int nb = 0;

			auto flush_batch = [&]() {
				if (nb == 0) return;
				// Phase 1: parallel FORMAT unpack per record
				std::atomic<int> next_b(0);
				run_local_par([&](int) {
					for (;;) {
						const int b = next_b.fetch_add(1, std::memory_order_relaxed);
						if (b >= nb) break;
						if (use_gl) {
							const int ng = bcf_get_format_float(hdr0, batch_rec[b], "GL", &batch_gl[b], &batch_ngl[b]);
							batch_valid[b] = (ng > 0 && ng / n_tar == max_ploidyP1);
						} else {
							const int np = bcf_get_format_int32(hdr0, batch_rec[b], "PL", &batch_pl[b], &batch_npl[b]);
							batch_valid[b] = (np > 0 && np / n_tar == max_ploidyP1);
						}
					}
				});

				// Build shared top-255 GLCodec dictionary from the first non-empty diploid batch
				if (!codec_ready && H.max_ploidy > 1) {
					std::unordered_map<uint32_t, uint64_t> freq;
					const int n_samp = std::min(n_tar, 1024);
					for (int s = 0; s < n_samp; ++s) {
						const int i = (int)((long long)s * n_tar / n_samp);
						if (G.vecG[i]->ploidy != 2) continue;
						const size_t off = (size_t)i * (size_t)max_ploidyP1;
						for (int b = 0; b < nb; ++b) {
							if (!batch_valid[b]) continue;
							unsigned char g0, g1, g2;
							if (use_gl) {
								const float * pf = batch_gl[b] + off;
								if (bcf_float_is_missing(pf[0]) || bcf_float_is_vector_end(pf[0])) continue;
								if (bcf_float_is_missing(pf[1]) || bcf_float_is_vector_end(pf[1])) continue;
								if (bcf_float_is_missing(pf[2]) || bcf_float_is_vector_end(pf[2])) continue;
								const long int l0 = lroundf(-10 * pf[0]), l1 = lroundf(-10 * pf[1]), l2 = lroundf(-10 * pf[2]);
								if (l0 < 0 || l1 < 0 || l2 < 0) continue;
								g0 = (unsigned char)std::min(l0, 255l);
								g1 = (unsigned char)std::min(l1, 255l);
								g2 = (unsigned char)std::min(l2, 255l);
							} else {
								const int * p = batch_pl[b] + off;
								if (p[0] == bcf_int32_missing || p[0] == bcf_int32_vector_end) continue;
								if (p[1] == bcf_int32_missing || p[1] == bcf_int32_vector_end) continue;
								if (p[2] == bcf_int32_missing || p[2] == bcf_int32_vector_end) continue;
								if (p[0] < 0 || p[1] < 0 || p[2] < 0) continue;
								g0 = (unsigned char)std::min(p[0], 255);
								g1 = (unsigned char)std::min(p[1], 255);
								g2 = (unsigned char)std::min(p[2], 255);
							}
							if (!(g0 == g1 && g0 == g2)) {
								const uint32_t k = (uint32_t)g0 | ((uint32_t)g1 << 8) | ((uint32_t)g2 << 16);
								++freq[k];
							}
						}
					}
					if (!freq.empty()) {
						std::vector<std::pair<uint64_t, uint32_t>> items;
						items.reserve(freq.size());
						for (const auto & kv : freq) items.emplace_back(kv.second, kv.first);
						std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) {
							return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
						});
						const int n_ent = (int)std::min<size_t>(255, items.size());
						G.gl_codec = GLCodec();
						G.gl_codec.n_entries = n_ent;
						for (int idx = 0; idx < n_ent; ++idx) {
							const uint32_t k = items[idx].second;
							const unsigned char g0 = (unsigned char)(k & 0xFFu);
							const unsigned char g1 = (unsigned char)((k >> 8) & 0xFFu);
							const unsigned char g2 = (unsigned char)((k >> 16) & 0xFFu);
							G.gl_codec.tbl[idx][0] = g0;
							G.gl_codec.tbl[idx][1] = g1;
							G.gl_codec.tbl[idx][2] = g2;
							uint32_t slot = GLCodec::hash3(g0, g1, g2) & 4095u;
							while (G.gl_codec.lut[slot] != 0xFFFFu) slot = (slot + 1u) & 4095u;
							G.gl_codec.lut[slot] = (uint16_t)idx;
						}
						codec_ready = true;
					}
				}

				// Ensure batch order is strictly sorted by variant index (handles rare dup-pos reordering)
				int order[BATCH];
				bool need_sort = false;
				for (int b = 0; b < nb; ++b) {
					order[b] = b;
					if (b > 0 && batch_site[b] < batch_site[b - 1]) need_sort = true;
				}
				if (need_sort) {
					std::stable_sort(order, order + nb, [&](int a, int b) { return batch_site[a] < batch_site[b]; });
				}
				const int batch_max_before = max_seen_site;
				int batch_max_after = max_seen_site;
				for (int oi = 0; oi < nb; ++oi) {
					if (batch_site[order[oi]] > batch_max_after) batch_max_after = batch_site[order[oi]];
				}
				const GLCodec * codec_ptr = &G.gl_codec;

				// Phase 2: parallel sample-partitioned streaming encode & scatter
				run_local_par([&](int tid) {
					const int i_beg = (int)((long long)tid * n_tar / P);
					const int i_end = (int)((long long)(tid + 1) * n_tar / P);
					for (int i = i_beg; i < i_end; ++i) {
						genotype * gi = G.vecG[i];
						const int ploidy = gi->ploidy;
						std::vector<bool> & flat = gi->flat;
						std::vector<unsigned char> & glv = gi->GL;
						std::vector<unsigned char> & gl_esc = gi->GL_esc;
						const bool is_dict = (gi->gl_mode == 2);
						const size_t off = (size_t)i * (size_t)max_ploidyP1;
						int cur_max = batch_max_before;

						for (int oi = 0; oi < nb; ++oi) {
							const int b = order[oi];
							if (!batch_valid[b]) continue;
							unsigned char g0 = 0, g1 = 0, g2 = 0;
							if (use_gl) {
								const float * ptr_f = batch_gl[b] + off;
								if (bcf_float_is_missing(ptr_f[0]) || bcf_float_is_vector_end(ptr_f[0])) continue;
								if (bcf_float_is_missing(ptr_f[1]) || bcf_float_is_vector_end(ptr_f[1])) continue;
								if (ploidy > 1 && (bcf_float_is_missing(ptr_f[2]) || bcf_float_is_vector_end(ptr_f[2]))) continue;

								const long int l0 = lroundf(-10 * ptr_f[0]);
								const long int l1 = lroundf(-10 * ptr_f[1]);
								const long int l2 = (ploidy > 1) ? lroundf(-10 * ptr_f[2]) : 0;
								if (l0 < 0 || l1 < 0 || (ploidy > 1 && l2 < 0)) {
									std::lock_guard<std::mutex> lk(err_mtx);
									if (val_err.empty()) {
										val_err = "Found positive value in FORMAT/GL for individual [" +
											M.tar_sample_names[i] + "] at site [" +
											bcf_hdr_id2name(hdr0, batch_rec[b]->rid) + ":" + std::to_string(batch_rec[b]->pos + 1) + "_" +
											V.vec_pos[batch_site[b]]->ref + "_" + V.vec_pos[batch_site[b]]->alt + "]";
									}
									return;
								}
								g0 = (unsigned char)std::min(l0, 255l);
								g1 = (unsigned char)std::min(l1, 255l);
								if (ploidy > 1) g2 = (unsigned char)std::min(l2, 255l);
							} else {
								const int * ptr = batch_pl[b] + off;
								if (ptr[0] == bcf_int32_missing || ptr[0] == bcf_int32_vector_end) continue;
								if (ptr[1] == bcf_int32_missing || ptr[1] == bcf_int32_vector_end) continue;
								if (ploidy > 1 && (ptr[2] == bcf_int32_missing || ptr[2] == bcf_int32_vector_end)) continue;

								if (ptr[0] < 0 || ptr[1] < 0 || (ploidy > 1 && ptr[2] < 0)) {
									std::lock_guard<std::mutex> lk(err_mtx);
									if (val_err.empty()) {
										val_err = "Found negative value in FORMAT/PL for individual [" +
											M.tar_sample_names[i] + "] at site [" +
											bcf_hdr_id2name(hdr0, batch_rec[b]->rid) + ":" + stb.str(batch_rec[b]->pos + 1) + "_" +
											V.vec_pos[batch_site[b]]->ref + "_" + V.vec_pos[batch_site[b]]->alt + "]";
									}
									return;
								}
								g0 = (unsigned char)std::min(ptr[0], 255);
								g1 = (unsigned char)std::min(ptr[1], 255);
								if (ploidy > 1) g2 = (unsigned char)std::min(ptr[2], 255);
							}
							const int sidx = batch_site[b];
							const bool is_flat = (g0 == g1 && g0 == (ploidy > 1 ? g2 : g1));
							if (is_flat) {
								if (__builtin_expect(!flat[sidx], 0)) {
									// Rare duplicate (POS,REF,ALT) record overwriting prior non-flat with flat
									insert_or_replace_gl(gi, sidx, g0, g1, g2, true);
								}
								continue;
							}

							const bool was_nonflat = !flat[sidx];
							if (__builtin_expect(sidx > cur_max && !was_nonflat, 1)) {
								if (is_dict) {
									const uint8_t c = codec_ptr->encode(g0, g1, g2);
									glv.push_back(c);
									if (__builtin_expect(c == 255u, 0)) {
										gl_esc.push_back(g0);
										gl_esc.push_back(g1);
										gl_esc.push_back(g2);
									}
								} else {
									glv.push_back(g0);
									glv.push_back(g1);
									if (ploidy > 1) glv.push_back(g2);
								}
								cur_max = sidx;
							} else {
								insert_or_replace_gl(gi, sidx, g0, g1, g2, was_nonflat);
								if (sidx > cur_max) cur_max = sidx;
							}
							flat[sidx] = false;
						}
					}
				});
				max_seen_site = batch_max_after;
				nb = 0;
			};

			while (bcf_sr_next_line(sr)) {
				if (!bcf_sr_has_line(sr, 0)) continue;
				bcf1_t * line_main = bcf_sr_get_line(sr, 0);
				if (line_main->n_allele != 2) continue;
				if (bcf_get_variant_types(line_main) != VCF_SNP && !use_gl_indels) continue;

				const int pos1 = (int)(line_main->pos + 1);
				const auto range = V.map_pos.equal_range(pos1);
				variant * matched = nullptr;
				for (auto it = range.first; it != range.second; ++it) {
					if (it->second->ref == line_main->d.allele[0] && it->second->alt == line_main->d.allele[1]) {
						matched = it->second;
						break;
					}
				}
				if (!matched) continue;

				bcf_copy(batch_rec[nb], line_main);
				batch_site[nb] = matched->idx;
				if (++nb == BATCH) {
					flush_batch();
					if (!val_err.empty()) break;
				}
			}
			if (val_err.empty()) flush_batch();

			// Exact-shrink streamed GL/GL_esc capacity in parallel (and fall back to raw gl_mode=1 if escape rate >= 66.7%)
			if (val_err.empty()) {
				run_local_par([&](int tid) {
					const int i_beg = (int)((long long)tid * n_tar / P);
					const int i_end = (int)((long long)(tid + 1) * n_tar / P);
					for (int i = i_beg; i < i_end; ++i) {
						genotype * gi = G.vecG[i];
						if (gi->gl_mode == 2 && !gi->GL.empty() && gi->GL_esc.size() >= gi->GL.size() * 2) {
							const size_t n_nf = gi->GL.size();
							std::vector<unsigned char> raw;
							raw.reserve(n_nf * 3);
							const unsigned char * codes = gi->GL.data();
							const unsigned char * esc = gi->GL_esc.data();
							const GLCodec * codec = gi->gl_codec;
							size_t eptr = 0;
							for (size_t j = 0; j < n_nf; ++j) {
								const uint8_t c = codes[j];
								const unsigned char * g = (c < 255u) ? codec->tbl[c] : (esc + eptr);
								if (c == 255u) eptr += 3;
								raw.push_back(g[0]);
								raw.push_back(g[1]);
								raw.push_back(g[2]);
							}
							gi->GL.swap(raw);
							std::vector<unsigned char>().swap(gi->GL_esc);
							gi->gl_mode = 1;
							gi->gl_codec = nullptr;
						} else {
							if (gi->GL.capacity() > gi->GL.size()) {
								std::vector<unsigned char>(gi->GL).swap(gi->GL);
							}
							if (gi->GL_esc.capacity() > gi->GL_esc.size()) {
								std::vector<unsigned char>(gi->GL_esc).swap(gi->GL_esc);
							}
						}
					}
				});
			}

			{
				std::lock_guard<std::mutex> lk(pmtx);
				pstop = true;
				pcv.notify_all();
			}
			for (auto & th : workers) if (th.joinable()) th.join();
			for (int b = 0; b < BATCH; ++b) {
				bcf_destroy1(batch_rec[b]);
				free(batch_pl[b]);
				free(batch_gl[b]);
			}
#ifdef __GLIBC__
			malloc_trim(0);
#endif
			if (!val_err.empty()) {
				bcf_sr_destroy(sr);
				vrb.error(val_err);
			}
		} else {
			sr->max_unpack = BCF_UN_ALL;
			int npl_main = 0, npl_arr_main = 0, *pl_arr_main = NULL;
			int ngl_main = 0, ngl_arr_main = 0;
			float *gl_arr_main = NULL;

			while (bcf_sr_next_line(sr)) {
				if (!bcf_sr_has_line(sr, 0)) continue;
				bcf1_t * line_main = bcf_sr_get_line(sr, 0);
				if (line_main->n_allele != 2) continue;
				if (bcf_get_variant_types(line_main) != VCF_SNP && !use_gl_indels) continue;

				const int pos1 = (int)(line_main->pos + 1);
				const auto range = V.map_pos.equal_range(pos1);
				variant * matched = nullptr;
				for (auto it = range.first; it != range.second; ++it) {
					if (it->second->ref == line_main->d.allele[0] && it->second->alt == line_main->d.allele[1]) {
						matched = it->second;
						break;
					}
				}
				if (!matched) continue;
				const int site_idx = matched->idx;

				if (use_gl) {
					ngl_main = bcf_get_format_float(hdr0, line_main, "GL", &gl_arr_main, &ngl_arr_main);
					if (ngl_main / n_tar == max_ploidyP1) {
						for (int i = 0; i < n_tar; ++i) {
							const float * ptr_f = gl_arr_main + i * max_ploidyP1;
							const int ploidy = G.vecG[i]->ploidy;
							unsigned char * gl = G.vecG[i]->GL.data() + (ploidy + 1) * site_idx;

							if (bcf_float_is_missing(ptr_f[0]) || bcf_float_is_vector_end(ptr_f[0])) continue;
							if (bcf_float_is_missing(ptr_f[1]) || bcf_float_is_vector_end(ptr_f[1])) continue;
							if (ploidy > 1 && (bcf_float_is_missing(ptr_f[2]) || bcf_float_is_vector_end(ptr_f[2]))) continue;

							const long int l0 = lroundf(-10 * ptr_f[0]);
							const long int l1 = lroundf(-10 * ptr_f[1]);
							const long int l2 = (ploidy > 1) ? lroundf(-10 * ptr_f[2]) : 0;
							if (l0 < 0 || l1 < 0 || (ploidy > 1 && l2 < 0))
								vrb.error("Found positive value in FORMAT/GL for individual [" +
										M.tar_sample_names[i] + "] at site [" +
										bcf_hdr_id2name(hdr0, line_main->rid) + ":" + std::to_string(line_main->pos + 1) + "_" +
										line_main->d.allele[0] + "_" + line_main->d.allele[1] + "]");

							gl[0] = (unsigned char)std::min(l0, 255l);
							gl[1] = (unsigned char)std::min(l1, 255l);
							if (ploidy > 1) gl[2] = (unsigned char)std::min(l2, 255l);
							if (!(gl[0] == gl[1] && gl[0] == gl[ploidy]))
								G.vecG[i]->flat[site_idx] = false;
						}
					}
				} else {
					npl_main = bcf_get_format_int32(hdr0, line_main, "PL", &pl_arr_main, &npl_arr_main);
					if (npl_main / n_tar == max_ploidyP1) {
						for (int i = 0; i < n_tar; ++i) {
							const int * ptr = pl_arr_main + i * max_ploidyP1;
							const int ploidy = G.vecG[i]->ploidy;
							unsigned char * gl = G.vecG[i]->GL.data() + (ploidy + 1) * site_idx;

							if (ptr[0] == bcf_int32_missing || ptr[0] == bcf_int32_vector_end) continue;
							if (ptr[1] == bcf_int32_missing || ptr[1] == bcf_int32_vector_end) continue;
							if (ploidy > 1 && (ptr[2] == bcf_int32_missing || ptr[2] == bcf_int32_vector_end)) continue;

							if (ptr[0] < 0 || ptr[1] < 0 || (ploidy > 1 && ptr[2] < 0))
								vrb.error("Found negative value in FORMAT/PL for individual [" +
										M.tar_sample_names[i] + "] at site [" +
										bcf_hdr_id2name(hdr0, line_main->rid) + ":" + stb.str(line_main->pos + 1) + "_" +
										line_main->d.allele[0] + "_" + line_main->d.allele[1] + "]");

							gl[0] = (unsigned char)std::min(ptr[0], 255);
							gl[1] = (unsigned char)std::min(ptr[1], 255);
							if (ploidy > 1) gl[2] = (unsigned char)std::min(ptr[2], 255);
							if (!(gl[0] == gl[1] && gl[0] == gl[ploidy]))
								G.vecG[i]->flat[site_idx] = false;
						}
					}
				}
			}
			free(pl_arr_main);
			free(gl_arr_main);
		}

		const int saved_errno = errno;
		const int sr_err = sr->errnum;
		bcf_sr_destroy(sr);
		if (sr_err) {
			err = describe_sr_error(sr_err, saved_errno);
			return { false, false, err };
		}
		return { true, false, std::string() };
	});
	vrb.bullet("VCF/BCF parsing done (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

int genotype_reader::scanTarGenotypes(std::string fmain, int nthreads, std::vector<variant*>& vec_pos_tar, std::string& err_out)
{
	vec_pos_tar.clear(); //reset any partial accumulation from a failed attempt

	bcf_srs_t * sr_scan = bcf_sr_init();
	const int open_err = openTargetReader(sr_scan, fmain, nthreads, err_out);
	if (open_err) { bcf_sr_destroy(sr_scan); return open_err; }
	sr_scan->max_unpack = BCF_UN_INFO;

	//Read sample names/header from this (retried) pass, so a transient open failure here
	//is retried rather than aborting the run in a separate, un-retried header open.
	M.n_tar_samples = bcf_hdr_nsamples(sr_scan->readers[0].header);
	M.tar_sample_names = std::vector<std::string> (M.n_tar_samples);
	for (int i = 0 ; i < M.n_tar_samples ; i ++)
		M.tar_sample_names[i] = std::string(sr_scan->readers[0].header->samples[i]);

	bcf1_t * line_main = NULL;
	while (bcf_sr_next_line (sr_scan))
	{
		if (!bcf_sr_has_line(sr_scan, 0) || bcf_sr_get_line(sr_scan, 0)->n_allele != 2) continue; //always ref
		line_main =  bcf_sr_get_line(sr_scan, 0);
		int8_t line_type = bcf_get_variant_types(line_main);
		std::vector < variant * > vecS = V.getByRef(line_main->pos + 1, line_main->d.allele[0], line_main->d.allele[1]);
		if (vecS.size() > 0) vec_pos_tar.push_back(vecS[0]);
		else vec_pos_tar.push_back(nullptr);
	}
	//NB: htslib may end the loop on a mid-stream read failure WITHOUT setting errnum, in
	//which case this returns 0 and the truncated vec_pos_tar is caught downstream by the
	//parse pass's site-count cross-check (SR_TRUNCATED).
	const int saved_errno = errno;
	const int err = sr_scan->errnum;
	bcf_sr_destroy(sr_scan);
	if (err) err_out = describe_sr_error(err, saved_errno);
	return err;
}

int genotype_reader::parseTarGenotypes(std::string fmain, int nthreads, const std::vector<variant*>& vec_pos_tar, std::string& err_out)
{
	bcf1_t * line_main = NULL;
	int npl_main, npl_arr_main = 0, *pl_arr_main = NULL;
	int ngl_main, ngl_arr_main = 0;
	float *gl_arr_main = NULL;
	const int max_ploidyP1=H.max_ploidy+1;
	int *ptr;
	int main_file_max_ploidy=0;
	float *ptr_f;
	int i_site=0;
	const int n_ref_haps = H.n_ref_haps;
	bool truncated = false;

	bcf_srs_t * sr_parse =  bcf_sr_init();
	const int open_err = openTargetReader(sr_parse, fmain, nthreads, err_out);
	if (open_err) { bcf_sr_destroy(sr_parse); return open_err; }
	sr_parse->max_unpack = BCF_UN_ALL;

	while (bcf_sr_next_line (sr_parse))
	{
		if (!bcf_sr_has_line(sr_parse, 0) || bcf_sr_get_line(sr_parse, 0)->n_allele != 2) continue; //always ref
		//The scan and parse passes are independent re-opens applying the same filter, so they
		//must yield the same number of biallelic sites. If the parse pass yields MORE, one
		//pass was truncated by a transient read error (htslib may not flag this via errnum) -
		//stop before indexing vec_pos_tar[i_site] out of bounds and report a retryable
		//truncation rather than corrupting output.
		if (i_site >= (int)vec_pos_tar.size()) { truncated = true; break; }
		if (vec_pos_tar[i_site] == nullptr)
		{
			++i_site;
			continue;
		}
		else
		{
			line_main = bcf_sr_get_line(sr_parse, 0);

			//request: switch on/off indel calling from gl file
			if (bcf_get_variant_types(line_main)!=VCF_SNP && !use_gl_indels) { ++i_site; continue;}

			if (inputGL)
			{
				ngl_main = bcf_get_format_float(sr_parse->readers[0].header, line_main, "GL", &gl_arr_main, &ngl_arr_main);
				main_file_max_ploidy = ngl_main/H.n_tar_samples;
				std::array<long int, 3> llk;

				if (max_ploidyP1 == main_file_max_ploidy)
				{
					for(int i = 0 ; i < H.n_tar_samples ; ++i)
					{
						ptr_f = gl_arr_main + i*max_ploidyP1;
						const int ploidy = G.vecG[i]->ploidy;
						unsigned char *gl = G.vecG[i]->GL.data() + (ploidy+1)*vec_pos_tar[i_site]->idx;

						if (bcf_float_is_missing(ptr_f[0]) || bcf_float_is_vector_end(ptr_f[0])) continue;
						if (bcf_float_is_missing(ptr_f[1]) || bcf_float_is_vector_end(ptr_f[1])) continue;
						if (ploidy > 1 && (bcf_float_is_missing(ptr_f[2]) || bcf_float_is_vector_end(ptr_f[2]))) continue;

						llk[0] = lroundf(-10 * ptr_f[0]);
						llk[1] = lroundf(-10 * ptr_f[1]);
						if (ploidy > 1) llk[2] = lroundf(-10 * ptr_f[2]);

						if (llk[0] < 0 || llk[1] < 0 || (ploidy >1 && llk[2] < 0))
							vrb.error("Found positive value in FORMAT/GL for individual [" +
									M.tar_sample_names[i] + "] at site [" +
									bcf_hdr_id2name(sr_parse->readers[0].header, line_main->rid) + ":" + std::to_string(line_main->pos + 1) + "_" +
									line_main->d.allele[0] + "_" + line_main->d.allele[1] + "]");

						gl[0] = (unsigned char) std::min(llk[0], 255l);// (ptr[0]<0 || ptr[0]>=256) ? (unsigned char) 255 : (unsigned char) ptr[0];
						gl[1] = (unsigned char) std::min(llk[1], 255l);//(ptr[1]<0 || ptr[1]>=256) ? (unsigned char) 255 : (unsigned char) ptr[1];

						if (ploidy > 1) gl[2] = (unsigned char) std::min(llk[2], 255l);//(ptr[2]<0 || ptr[2]>=256) ? (unsigned char) 255 : (unsigned char) ptr[2];
						if (!(gl[0] == gl[1] && gl[0] == gl[ploidy]))
							G.vecG[i]->flat[vec_pos_tar[i_site]->idx] = false;
					}
				}
			}
			else
			{
				npl_main = bcf_get_format_int32(sr_parse->readers[0].header, line_main, "PL", &pl_arr_main, &npl_arr_main);

				int main_file_max_ploidy = npl_main/H.n_tar_samples;
				if (max_ploidyP1 == main_file_max_ploidy)
				{
					for(int i = 0 ; i < H.n_tar_samples ; ++i)
					{
						ptr = pl_arr_main + i*max_ploidyP1;
						const int ploidy = G.vecG[i]->ploidy;
						unsigned char *gl = G.vecG[i]->GL.data() + (ploidy+1)*vec_pos_tar[i_site]->idx;

						if (ptr[0]==bcf_int32_missing || ptr[0]==bcf_int32_vector_end) continue;
						if (ptr[1]==bcf_int32_missing || ptr[1]==bcf_int32_vector_end) continue;
						if (ploidy > 1 && (ptr[2]==bcf_int32_missing || ptr[2]==bcf_int32_vector_end)) continue;

						if (ptr[0] < 0 || ptr[1] < 0 || (ploidy >1 && ptr[2] < 0))
							vrb.error("Found negative value in FORMAT/PL for individual [" +
									M.tar_sample_names[i] + "] at site [" +
									bcf_hdr_id2name(sr_parse->readers[0].header, line_main->rid) + ":" + stb.str(line_main->pos + 1) + "_" +
									line_main->d.allele[0] + "_" + line_main->d.allele[1] + "]");

						gl[0] = (unsigned char) std::min(ptr[0], 255);// (ptr[0]<0 || ptr[0]>=256) ? (unsigned char) 255 : (unsigned char) ptr[0];
						gl[1] = (unsigned char) std::min(ptr[1], 255);//(ptr[1]<0 || ptr[1]>=256) ? (unsigned char) 255 : (unsigned char) ptr[1];

						if (ploidy > 1) gl[2] = (unsigned char) std::min(ptr[2], 255);//(ptr[2]<0 || ptr[2]>=256) ? (unsigned char) 255 : (unsigned char) ptr[2];
						if (!(gl[0] == gl[1] && gl[0] == gl[ploidy]))
							G.vecG[i]->flat[vec_pos_tar[i_site]->idx] = false;

						//if (vec_pos_tar[i_site]->getMAC() / (2.0*n_ref_haps) < 1e-5)
						//	G.vecG[i]->flat[vec_pos_tar[i_site]->idx] = true;
					}
				}
			}
			++i_site;
		}
	}
	//If the parse pass read FEWER biallelic sites than the scan recorded (and did not
	//already overrun above), it was itself truncated mid-stream. Either direction means a
	//pass did not complete, so report a retryable truncation.
	if (!truncated && i_site != (int)vec_pos_tar.size()) truncated = true;

	const int saved_errno = errno;
	const int err = sr_parse->errnum;
	bcf_sr_destroy(sr_parse);
	free(pl_arr_main);
	free(gl_arr_main);

	if (truncated)
	{
		err_out = "scan/parse site-count mismatch (scanned " + std::to_string(vec_pos_tar.size()) + ", parsed " + std::to_string(i_site) + "+); a streaming pass was likely truncated by a transient read error";
		return SR_TRUNCATED;
	}
	if (err) err_out = describe_sr_error(err, saved_errno);
	return err;
}

void genotype_reader::set_ploidy_tar(bool defer_gl)
{
	M.tar_ploidy = std::vector<int> (M.n_tar_samples,2);
	M.tar_ind2gt = std::vector<int> (M.n_tar_samples);
	M.tar_ind2pl = std::vector<int> (M.n_tar_samples);

	M.n_tar_diploid=0;
	M.n_tar_haploid=0;
	if (ploidy_samples.size() > 0)
	{
		int n_listed = 0;
		for (int i = 0 ; i < M.n_tar_samples ; i ++)
		{
			M.tar_ind2gt[i] = 2*M.n_tar_diploid + M.n_tar_haploid;
			M.tar_ind2pl[i] = 3*M.n_tar_diploid + 2*M.n_tar_haploid;
			const bool listed = ploidy_samples.find(M.tar_sample_names[i]) != ploidy_samples.end();
			M.tar_ploidy[i] = listed ? ploidy_samples[M.tar_sample_names[i]] : 2;
			n_listed += listed;
			(M.tar_ploidy[i] > 1) ? ++M.n_tar_diploid : ++M.n_tar_haploid;
		}
		M.n_tar_haps = 2*M.n_tar_diploid + M.n_tar_haploid;
		if (!samples_file_reported) vrb.bullet("Ploidy from --samples-file: " + stb.str(M.n_tar_haploid) + " haploid / " + stb.str(M.n_tar_diploid) + " diploid target samples (" + stb.str(n_listed) + " of the " + stb.str(ploidy_samples.size()) + " samples in the file are targets)");
		samples_file_reported = true;
	}
	else
	{	//default 2 ploidy
		M.n_tar_haps = 2*M.n_tar_samples;
		M.n_tar_diploid = M.n_tar_samples;
		for (int i = 0 ; i < M.n_tar_samples ; i ++)
		{
			M.tar_ind2gt[i] = 2*i;
			M.tar_ind2pl[i] = 3*i;
		}
	}
	M.max_ploidy = 1 + (M.n_tar_diploid != 0);
	M.fploidy = M.max_ploidy;
	if (M.n_tar_diploid > 0 && M.n_tar_haploid > 0) M.fploidy=-M.fploidy;

	//This is crutial, as we have few dependencies
	H.n_tar_samples = M.n_tar_samples;
	H.n_tar_haps = M.n_tar_haps;
	H.max_ploidy = M.max_ploidy;
	H.fploidy = M.fploidy;
	H.tar_ploidy = M.tar_ploidy;
	H.tar_ind2hapid = M.tar_ind2gt;

	//Allocate genotype set
	G.vecG = std::vector < genotype * > (H.n_tar_samples, NULL);
	G.n_ind = H.n_tar_samples;
	for (unsigned int i = 0 ; i < M.n_tar_samples ; i ++) {
		G.vecG[i] = new genotype (M.tar_sample_names[i], i, H.n_tot_sites, H.tar_ploidy[i], H.tar_ind2hapid[i]);
		if (defer_gl) G.vecG[i]->allocate_no_gl();
		else G.vecG[i]->allocate();
	}
}


void genotype_reader::parseGenotypes(bcf_srs_t * sr) {
	if(sr==nullptr) vrb.error("Error reading input files");

	unsigned int i_site = 0, nset = 0, n_ref_unphased = 0, i_common = 0;
	int npl_main, npl_arr_main = 0, *pl_arr_main = NULL;
	int ngl_main, ngl_arr_main = 0;
	float *gl_arr_main = NULL;
	int ngt_ref, *gt_arr_ref = NULL, ngt_arr_ref = 0;
	bcf1_t * line_main, * line_ref;
	float prog_step = 1.0/H.n_tot_sites;
	float prog_bar = 0.0;
	const int max_ploidyP1=H.max_ploidy+1;
	//sr->max_unpack=BCF_UN_FMT;
	sr->max_unpack=BCF_UN_ALL;

	unsigned int cref = 0, calt = 0;

	int line_max_ploidy=0;
	int idx_ref_hap=0;
	bool a = false;
	int *ptr;
	int main_file_max_ploidy=0;
	float *ptr_f;
	int rAC=0, nAC=0, *vAC = NULL;
	int rAN=0, nAN=0, *vAN = NULL;
	while ((nset = bcf_sr_next_line (sr)))
	{
		if (!bcf_sr_has_line(sr,1) || bcf_sr_get_line(sr, 1)->n_allele != 2 || (nset < 2 && !impute_refonly)) continue; //always ref

		line_ref =  bcf_sr_get_line(sr, 1);
		rAC = bcf_get_info_int32(sr->readers[1].header, line_ref, "AC", &vAC, &nAC);
		rAN = bcf_get_info_int32(sr->readers[1].header, line_ref, "AN", &vAN, &nAN);
		if ((nAC!=1)||(nAN!=1)) vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
		calt = vAC[0]; cref = (vAN[0] - vAC[0]);

		if (std::min(calt, cref) == 0 && !keep_mono) continue;

		if (i_site==0) set_ploidy_ref(sr,1);

		ngt_ref = bcf_get_genotypes(sr->readers[1].header, line_ref, &gt_arr_ref, &ngt_arr_ref);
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

		//Check that AC and AN used for classification were actually correct
		if ((cref!=V.vec_pos[i_site]->cref)||(calt!=V.vec_pos[i_site]->calt))
			vrb.error("AC/AN INFO fields in VCF are inconsistent with GT field, update the values in the VCF");

		//Read target data
		if (nset == 2)
		{
			line_main = bcf_sr_get_line(sr, 0);

			if (inputGL)
			{
				ngl_main = bcf_get_format_float(sr->readers[0].header, line_main, "GL", &gl_arr_main, &ngl_arr_main);

				main_file_max_ploidy = ngl_main/H.n_tar_samples;
				std::array<long int, 3> llk;

				if (max_ploidyP1 == main_file_max_ploidy)
				{
					for(int i = 0 ; i < H.n_tar_samples ; ++i)
					{
						ptr_f = gl_arr_main + i*max_ploidyP1;
						const int ploidy = G.vecG[i]->ploidy;
						unsigned char *gl = G.vecG[i]->GL.data() + (ploidy+1)*i_site;

						if (bcf_float_is_missing(ptr_f[0]) || bcf_float_is_vector_end(ptr_f[0])) continue;
						if (bcf_float_is_missing(ptr_f[1]) || bcf_float_is_vector_end(ptr_f[1])) continue;
						if (ploidy > 1 && (bcf_float_is_missing(ptr_f[2]) || bcf_float_is_vector_end(ptr_f[2]))) continue;

						llk[0] = lroundf(-10 * ptr_f[0]);
						llk[1] = lroundf(-10 * ptr_f[1]);
						if (ploidy > 1) llk[2] = lroundf(-10 * ptr_f[2]);

						if (llk[0] < 0 || llk[1] < 0 || (ploidy >1 && llk[2] < 0))
							vrb.error("Found positive value in FORMAT/GL for individual [" +
									M.tar_sample_names[i] + "] at site [" +
									bcf_hdr_id2name(sr->readers[1].header, line_ref->rid) + ":" + std::to_string(line_ref->pos + 1) + "_" +
									line_ref->d.allele[0] + "_" + line_ref->d.allele[1] + "]");

						gl[0] = (unsigned char) std::min(llk[0], 255l);// (ptr[0]<0 || ptr[0]>=256) ? (unsigned char) 255 : (unsigned char) ptr[0];
						gl[1] = (unsigned char) std::min(llk[1], 255l);//(ptr[1]<0 || ptr[1]>=256) ? (unsigned char) 255 : (unsigned char) ptr[1];

						if (ploidy > 1) gl[2] = (unsigned char) std::min(llk[2], 255l);//(ptr[2]<0 || ptr[2]>=256) ? (unsigned char) 255 : (unsigned char) ptr[2];
						if (!(gl[0] == gl[1] && gl[0] == gl[ploidy])) G.vecG[i]->flat[i_site] = false;
						/*
						if (!(gl[0] == gl[1] && gl[0] == gl[ploidy]))
						{
							G.vecG[i]->flat[i_site] = false;
							int best_gt = 0;
							for (int j=1;j<ploidy+1;++j) if (gl[j] < gl[best_gt]) best_gt=j;

							if (!H.flag_common[i_site] && H.major_alleles[i_site]*2 == )
							{

							}
							if (H.major_alleles[i_site]*2 == best_gt) continue;
							const int f = (rng.getFloat() < 0.5);
							ShapTar[hapid+f].push_back(v);
							if (best_gt!=1) ShapTar[hapid+(1-f)].push_back(v);
						}*/

					}
				}
			}
			else
			{
				npl_main = bcf_get_format_int32(sr->readers[0].header, line_main, "PL", &pl_arr_main, &npl_arr_main);

				int main_file_max_ploidy = npl_main/H.n_tar_samples;
				if (max_ploidyP1 == main_file_max_ploidy)
				{
					for(int i = 0 ; i < H.n_tar_samples ; ++i)
					{
						ptr = pl_arr_main + i*max_ploidyP1;
						const int ploidy = G.vecG[i]->ploidy;
						unsigned char *gl = G.vecG[i]->GL.data() + (ploidy+1)*i_site;

						if (ptr[0]==bcf_int32_missing || ptr[0]==bcf_int32_vector_end) continue;
						if (ptr[1]==bcf_int32_missing || ptr[1]==bcf_int32_vector_end) continue;
						if (ploidy > 1 && (ptr[2]==bcf_int32_missing || ptr[2]==bcf_int32_vector_end)) continue;

						if (ptr[0] < 0 || ptr[1] < 0 || (ploidy >1 && ptr[2] < 0))
							vrb.error("Found negative value in FORMAT/PL for individual [" +
									M.tar_sample_names[i] + "] at site [" +
									bcf_hdr_id2name(sr->readers[1].header, line_ref->rid) + ":" + std::to_string(line_ref->pos + 1) + "_" +
									line_ref->d.allele[0] + "_" + line_ref->d.allele[1] + "]");

						gl[0] = (unsigned char) std::min(ptr[0], 255);// (ptr[0]<0 || ptr[0]>=256) ? (unsigned char) 255 : (unsigned char) ptr[0];
						gl[1] = (unsigned char) std::min(ptr[1], 255);//(ptr[1]<0 || ptr[1]>=256) ? (unsigned char) 255 : (unsigned char) ptr[1];

						if (ploidy > 1) gl[2] = (unsigned char) std::min(ptr[2], 255);//(ptr[2]<0 || ptr[2]>=256) ? (unsigned char) 255 : (unsigned char) ptr[2];
						if (!(gl[0] == gl[1] && gl[0] == gl[ploidy])) G.vecG[i]->flat[i_site] = false;
					}
				}
			}
		}

		//H.ref_mac[i_site] = cref;
		//V.push(new variant (bcf_hdr_id2name(hdr_ref, line_ref->rid), line_ref->pos + 1, string(line_ref->d.id), line_ref->d.allele[0], line_ref->d.allele[1], V.size(), cref, calt));

		//Increment
		//H.n_com_sites += H.flag_common[i_site];
		//H.n_rar_sites += !H.flag_common[i_site];
		i_common+=H.flag_common[i_site];
		i_site++;
		prog_bar+=prog_step;
		vrb.progress("  * VCF/BCF parsing", prog_bar);
	}
	if (sr->errnum) vrb.error("Error while parsing VCF/BCF file(s): " + std::string(bcf_sr_strerror(sr->errnum)));
	free(pl_arr_main);
	free(gl_arr_main);
	free(gt_arr_ref);

	// Report
	vrb.bullet("VCF/BCF parsing done ("+stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

void genotype_reader::parseRefGenotypes(bcf_srs_t * sr) {
	if(sr==nullptr) vrb.error("Error reading reference file");

	tac.clock();
	unsigned int i_site = 0, i_common =0, n_ref_unphased = 0;
	int ngt_ref, *gt_arr_ref = NULL, ngt_arr_ref = 0;
	bcf1_t * line_ref;
	float prog_step = 1.0/H.n_tot_sites;
	float prog_bar = 0.0;
	const int max_ploidyP1=H.max_ploidy+1;
	sr->max_unpack=BCF_UN_ALL;

	unsigned int cref = 0, calt = 0;
	int line_max_ploidy=0;
	int idx_ref_hap=0;
	bool a = false;
	int *ptr;
	float *ptr_f;
	int rAC=0, nAC=0, *vAC = NULL;
	int rAN=0, nAN=0, *vAN = NULL;

	while (bcf_sr_next_line (sr))
	{
		if (bcf_sr_get_line(sr, 0)->n_allele != 2) continue; //always ref

		line_ref =  bcf_sr_get_line(sr, 0);

		//Skip the monomorphic records scanGenotypesCommon skipped, so that i_site indexes the same sites
		rAC = bcf_get_info_int32(sr->readers[0].header, line_ref, "AC", &vAC, &nAC);
		rAN = bcf_get_info_int32(sr->readers[0].header, line_ref, "AN", &vAN, &nAN);
		if ((nAC!=1)||(nAN!=1)) vrb.error("VCF for reference panel needs AC/AN INFO fields to be present");
		calt = vAC[0]; cref = (vAN[0] - vAC[0]);
		if (std::min(calt, cref) == 0 && !keep_mono) continue;

		if (i_site==0) set_ploidy_ref(sr,0);

		ngt_ref = bcf_get_genotypes(sr->readers[0].header, line_ref, &gt_arr_ref, &ngt_arr_ref);
		line_max_ploidy = ngt_ref/n_ref_samples;
		idx_ref_hap=0, cref = 0, calt = 0;

		for(int i = 0 ; i < n_ref_samples ; ++i)
		{
			ptr = gt_arr_ref + i*line_max_ploidy;
			for (int j=0; j<ploidy_ref_samples[i]; j++) {
				a = (bcf_gt_allele(ptr[j])==1);
				if (H.flag_common[i_site]) H.HvarRef.set(i_common, idx_ref_hap, a);
				else if (a != H.major_alleles[i_site]) H.ShapRef[idx_ref_hap].push_back(i_site);
				++idx_ref_hap;
				calt+=a;
				cref+=!a;
			}
		}

		//Check that AC and AN used for classification were actually correct
		if ((cref!=V.vec_pos[i_site]->cref)||(calt!=V.vec_pos[i_site]->calt)) vrb.error("AC/AN INFO fields in VCF are inconsistent with GT field, update the values in the VCF");
		i_common+=H.flag_common[i_site];
		i_site++;
		prog_bar+=prog_step;
		vrb.progress("  * Reference panel parsing ", prog_bar);
	}
	if (sr->errnum) vrb.error("Error while parsing reference panel: " + std::string(bcf_sr_strerror(sr->errnum)));
	free(gt_arr_ref);
	free(vAC);
	free(vAN);

	// Report
	vrb.bullet("Reference panel parsing done ("+stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}




