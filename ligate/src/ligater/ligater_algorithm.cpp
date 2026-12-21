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

#include <ligater/ligater_header.h>
#include <htslib/khash.h>
#include <sys/stat.h>
#include <cstring>
#include <cerrno>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <utils/otools.h>
#include <utils/basic_stats.h>


#define GET(n,i)	(((n)>>(i))&1U)
#define TOG(n,i)	((n)^=(1UL<<(i)))

#define SWAP(type_t, a, b) { type_t t = a; a = b; b = t; }
KHASH_MAP_INIT_STR(vdict, bcf_idinfo_t)
typedef khash_t(vdict) vdict_t;

void ligater::remove_info(bcf_hdr_t *hdr, bcf1_t *line)
{
    // remove all INFO fields
    if ( !(line->unpacked & BCF_UN_INFO) ) bcf_unpack(line, BCF_UN_INFO);

    for (int i=0; i<line->n_info; i++)
    {
        bcf_info_t *inf = &line->d.info[i];
        const char *key = bcf_hdr_int2id(hdr,BCF_DT_ID,inf->key);
        if ( key[0]=='A' && key[1]=='N' && !key[2] ) continue;
        if ( key[0]=='A' && key[1]=='C' && !key[2] ) continue;

        if ( inf->vptr_free )
        {
            free(inf->vptr - inf->vptr_off);
            inf->vptr_free = 0;
        }
        line->d.shared_dirty |= BCF1_DIRTY_INF;
        inf->vptr = NULL;
        inf->vptr_off = inf->vptr_len = 0;
    }
}

void ligater::remove_format(bcf_hdr_t *hdr, bcf1_t *line)
{
    // remove all FORMAT fields except GT
    if ( !(line->unpacked & BCF_UN_FMT) ) bcf_unpack(line, BCF_UN_FMT);

    for (int i=0; i<line->n_fmt; i++)
    {
        bcf_fmt_t *fmt = &line->d.fmt[i];
        const char *key = bcf_hdr_int2id(hdr,BCF_DT_ID,fmt->id);
        if ( key[0]=='G' && key[1]=='T' && !key[2] ) continue;

        if ( fmt->p_free )
        {
            free(fmt->p - fmt->p_off);
            fmt->p_free = 0;
        }
        line->d.indiv_dirty = 1;
        fmt->p = NULL;
    }
}

void ligater::phase_update(bcf_hdr_t *hdr, bcf1_t *line, const bool uphalf)
{
	int nGTs = bcf_get_genotypes(hdr, line, &GTa, &mGTa);
	if ( nGTs <= 0 ) return;    // GT field is not present
	if ( nGTs != 2*bcf_hdr_nsamples(hdr) ) return;    // not diploid-width (e.g. all-haploid FPLOIDY=1): no phase to swap
	for (auto i=0; i<bcf_hdr_nsamples(hdr); i++)
    {
		if ( !swap_phase[uphalf][i] ) continue;
		int *gt = &GTa[i*2];
		if ( bcf_gt_is_missing(gt[0]) || gt[1]==bcf_int32_vector_end ) continue;
		if (!bcf_gt_is_phased(gt[1])) continue;
        const int gt0 = bcf_gt_phased(bcf_gt_allele(gt[1])==1);
        const int gt1 = bcf_gt_phased(bcf_gt_allele(gt[0])==1);
        gt[0] = gt0;
        gt[1] = gt1;
    }
    bcf_update_genotypes(hdr,line,GTa,nGTs);
}

void ligater::update_distances()
{
	for (int i = 0 ; i < nsamples; i++)
	{
	    int *gta = &GTa[i*2];
	    int *gtb = &GTb[i*2];
	    if ( gta[1]==bcf_int32_vector_end || gtb[1]==bcf_int32_vector_end ) continue;
	    if ( bcf_gt_is_missing(gta[0]) || bcf_gt_is_missing(gta[1]) || bcf_gt_is_missing(gtb[0]) || bcf_gt_is_missing(gtb[1]) ) continue;
	    if ( !bcf_gt_is_phased(gta[1]) || !bcf_gt_is_phased(gtb[1]) ) continue;
	    if ( bcf_gt_allele(gta[0])==bcf_gt_allele(gta[1]) || bcf_gt_allele(gtb[0])==bcf_gt_allele(gtb[1]) ) continue;
	    if ( bcf_gt_allele(gta[0])==bcf_gt_allele(gtb[0]) && bcf_gt_allele(gta[1])==bcf_gt_allele(gtb[1]) )
	    {
	        if ( swap_phase[0][i] ) nmism[i]++; else nmatch[i]++;
	    }
	    if ( bcf_gt_allele(gta[0])==bcf_gt_allele(gtb[1]) && bcf_gt_allele(gta[1])==bcf_gt_allele(gtb[0]) )
	    {
	        if ( swap_phase[0][i] ) nmatch[i]++; else nmism[i]++;
	    }
	}
}

void ligater::write_record(htsFile *fd, bcf_hdr_t * out_hdr, bcf_hdr_t * hdr_in, bcf1_t *line, const bool uphalf)
{
	if ( nswap[uphalf] ) phase_update(hdr_in, line, uphalf);
	//remove_info(out_hdr,line);
	//remove_format(out_hdr,line);
	bcf_translate(out_hdr, hdr_in, line);
	if (bcf_write(fd, out_hdr, line) ) vrb.error("Failed to write the record output to file");
}

void ligater::scan_overlap(const int ifname, const char * seek_chr, int seek_pos)
{
	bcf_srs_t * sr =  bcf_sr_init();
	sr->require_index = 1;
	sr->collapse = COLLAPSE_NONE;
	sr->max_unpack = BCF_UN_STR;

	int n_threads = options["threads"].as < int > ();
	const int io_threads = (n_threads > 1) ? std::min(n_threads, 12) : 1;
	if (io_threads > 1) bcf_sr_set_threads(sr, io_threads);

	if (!bcf_sr_add_reader (sr, filenames[ifname-2].c_str())) vrb.error("Failed to open/index [" + filenames[ifname-2] + "]: " + std::string(bcf_sr_strerror(sr->errnum)) + ". The file may be missing, malformed, or (if cloud-streamed) the read may have failed.");
	if (!bcf_sr_add_reader (sr, filenames[ifname-1].c_str())) vrb.error("Failed to open/index [" + filenames[ifname-1] + "]: " + std::string(bcf_sr_strerror(sr->errnum)) + ". The file may be missing, malformed, or (if cloud-streamed) the read may have failed.");

	const bcf_hdr_t * hdr0 = sr->readers[0].header;
	const bcf_hdr_t * hdr1 = sr->readers[1].header;
	int nset = 0;
	int n_sites_buff = 0;
	int n_sites_tot = 0;
	int last_pos = seek_pos;

	if (n_threads > 1 && nsamples >= 1024) {
		// Parallel batched overlap scan: unpacks GT directly from raw int8_t BCF bytes
		// and accumulates nmatch/nmism partitioned by sample across worker threads (100% bit-exact).
		constexpr int BATCH = 32;
		const int P = std::min(n_threads, 32);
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

		std::vector<bcf1_t*> rec0(BATCH), rec1(BATCH);
		for (int b = 0; b < BATCH; ++b) { rec0[b] = bcf_init1(); rec1[b] = bcf_init1(); }
		std::vector<const int8_t*> p0_i8(BATCH, nullptr), p1_i8(BATCH, nullptr);
		std::vector<int32_t*> fb0(BATCH, nullptr), fb1(BATCH, nullptr);
		std::vector<int> mfb0(BATCH, 0), mfb1(BATCH, 0);
		std::vector<uint8_t> use_i8(BATCH, 0), valid_pair(BATCH, 0);
		std::mutex err_mtx;
		std::string err_msg;
		int nb = 0;

		auto flush_overlap = [&]() {
			if (nb == 0) return;
			// Phase 1: parallel GT unpack per pair
			std::atomic<int> next_b(0);
			run_local_par([&](int) {
				for (;;) {
					const int b = next_b.fetch_add(1, std::memory_order_relaxed);
					if (b >= nb) break;
					bcf_unpack(rec0[b], BCF_UN_FMT);
					bcf_unpack(rec1[b], BCF_UN_FMT);
					const bcf_fmt_t * f0 = bcf_get_fmt(hdr0, rec0[b], "GT");
					const bcf_fmt_t * f1 = bcf_get_fmt(hdr1, rec1[b], "GT");
					if (!f0 || !f1) {
						std::lock_guard<std::mutex> lk(err_mtx);
						if (err_msg.empty())
							err_msg = "GT field is not present in overlap at position: " + std::to_string(rec0[b]->pos + 1);
						return;
					}
					if (f0->type == BCF_BT_INT8 && f1->type == BCF_BT_INT8 &&
						f0->n == 2 && f1->n == 2 &&
						rec0[b]->n_sample == nsamples && rec1[b]->n_sample == nsamples) {
						p0_i8[b] = (const int8_t *)f0->p;
						p1_i8[b] = (const int8_t *)f1->p;
						use_i8[b] = true;
						valid_pair[b] = true;
					} else {
						use_i8[b] = false;
						const int na = bcf_get_genotypes(hdr0, rec0[b], &fb0[b], &mfb0[b]);
						const int nb_gt = bcf_get_genotypes(hdr1, rec1[b], &fb1[b], &mfb1[b]);
						if (na <= 0 || nb_gt <= 0) {
							std::lock_guard<std::mutex> lk(err_mtx);
							if (err_msg.empty())
								err_msg = "GT field is not present in overlap at position: " + std::to_string(rec0[b]->pos + 1);
							return;
						}
						valid_pair[b] = (na == 2 * nsamples && nb_gt == 2 * nsamples);
					}
				}
			});
			if (!err_msg.empty()) { nb = 0; return; }

			// Phase 2: parallel per-sample distance accumulation across all nb sites
			run_local_par([&](int tid) {
				const int i_beg = (int)((long long)tid * nsamples / P);
				const int i_end = (int)((long long)(tid + 1) * nsamples / P);
				for (int i = i_beg; i < i_end; ++i) {
					const bool sp0 = swap_phase[0][i];
					int nm_ok = nmatch[i];
					int nm_bad = nmism[i];
					const size_t off = (size_t)i << 1;
					for (int b = 0; b < nb; ++b) {
						if (!valid_pair[b]) continue;
						if (use_i8[b]) {
							const int8_t a0 = p0_i8[b][off], a1 = p0_i8[b][off + 1];
							const int8_t b0 = p1_i8[b][off], b1 = p1_i8[b][off + 1];
							if (a1 == bcf_int8_vector_end || b1 == bcf_int8_vector_end) continue;
							if ((a0 >> 1) == 0 || (a1 >> 1) == 0 || (b0 >> 1) == 0 || (b1 >> 1) == 0) continue;
							if (!(a1 & 1) || !(b1 & 1)) continue;
							const int aa0 = (a0 >> 1) - 1, aa1 = (a1 >> 1) - 1;
							const int bb0 = (b0 >> 1) - 1, bb1 = (b1 >> 1) - 1;
							if (aa0 == aa1 || bb0 == bb1) continue;
							if (aa0 == bb0 && aa1 == bb1) { if (sp0) ++nm_bad; else ++nm_ok; }
							if (aa0 == bb1 && aa1 == bb0) { if (sp0) ++nm_ok; else ++nm_bad; }
						} else {
							const int * gta = fb0[b] + off;
							const int * gtb = fb1[b] + off;
							if (gta[1] == bcf_int32_vector_end || gtb[1] == bcf_int32_vector_end) continue;
							if (bcf_gt_is_missing(gta[0]) || bcf_gt_is_missing(gta[1]) || bcf_gt_is_missing(gtb[0]) || bcf_gt_is_missing(gtb[1])) continue;
							if (!bcf_gt_is_phased(gta[1]) || !bcf_gt_is_phased(gtb[1])) continue;
							const int aa0 = bcf_gt_allele(gta[0]), aa1 = bcf_gt_allele(gta[1]);
							const int bb0 = bcf_gt_allele(gtb[0]), bb1 = bcf_gt_allele(gtb[1]);
							if (aa0 == aa1 || bb0 == bb1) continue;
							if (aa0 == bb0 && aa1 == bb1) { if (sp0) ++nm_bad; else ++nm_ok; }
							if (aa0 == bb1 && aa1 == bb0) { if (sp0) ++nm_ok; else ++nm_bad; }
						}
					}
					nmatch[i] = nm_ok;
					nmism[i] = nm_bad;
				}
			});
			nb = 0;
		};

		bcf_sr_seek(sr, seek_chr, seek_pos);
		while ((nset = bcf_sr_next_line(sr))) {
			if (nset == 1) {
				if (!bcf_sr_has_line(sr, 0) && bcf_sr_region_done(sr, 0)) break;
				++n_sites_tot;
				continue;
			}
			bcf1_t * line0 = bcf_sr_get_line(sr, 0);
			if (line0->n_allele != 2) continue;
			bcf1_t * line1 = bcf_sr_get_line(sr, 1);
			bcf_copy(rec0[nb], line0);
			bcf_copy(rec1[nb], line1);
			last_pos = line0->pos;
			++n_sites_buff;
			++n_sites_tot;
			if (++nb == BATCH) {
				flush_overlap();
				if (!err_msg.empty()) break;
			}
		}
		if (err_msg.empty()) flush_overlap();

		{
			std::lock_guard<std::mutex> lk(pmtx);
			pstop = true;
			pcv.notify_all();
		}
		for (auto & th : workers) if (th.joinable()) th.join();
		for (int b = 0; b < BATCH; ++b) {
			bcf_destroy1(rec0[b]); bcf_destroy1(rec1[b]);
			free(fb0[b]); free(fb1[b]);
		}
		if (!err_msg.empty()) { bcf_sr_destroy(sr); vrb.error(err_msg); }
	} else {
		bcf1_t * line0 = NULL, * line1 = NULL;
		bcf_sr_seek(sr, seek_chr, seek_pos);
		while ((nset = bcf_sr_next_line (sr)))
		{
			if (nset==1)
			{
				if ( !bcf_sr_has_line(sr,0) && bcf_sr_region_done(sr,0)) break;
				++n_sites_tot;
				continue;
			}
			line0 =  bcf_sr_get_line(sr, 0);
			if (line0->n_allele != 2) continue;

			line1 =  bcf_sr_get_line(sr, 1);
			int nGTsa = bcf_get_genotypes(sr->readers[0].header, line0, &GTa, &mGTa);
			int nGTsb = bcf_get_genotypes(sr->readers[1].header, line1, &GTb, &mGTb);
			if ( nGTsa <= 0 || nGTsb <= 0 )
				vrb.error("GT field is not present in overlap at position: " + std::to_string(line0->pos + 1));

			if ( nGTsa == 2*nsamples && nGTsb == 2*nsamples ) update_distances();
			last_pos = line0->pos;
			++n_sites_buff;
			++n_sites_tot;
		}
	}
	if (sr->errnum) vrb.error("Error reading VCF/BCF mid-stream while scanning the overlap of [" + filenames[ifname-2] + "] / [" + filenames[ifname-1] + "]: " + std::string(bcf_sr_strerror(sr->errnum)) + ". An input chunk may be incomplete or, if cloud-streamed, the read dropped.");
	bcf_sr_destroy(sr);

	stats1D stats_all;
	stats1D phaseq;

	nswap[1]=0;
	swap_indices[1].clear();
	for (int i = 0 ; i < nsamples; i++)
	{
		const bool sw = nmatch[i] < nmism[i];
		swap_phase[1][i] = sw;
		if (sw) {
			++nswap[1];
			swap_indices[1].push_back(i);
		}

		stats_all.push(nmatch[i] + nmism[i]);

		float f = 99;
        if ( nmatch[i] && nmism[i] )
        {
           float f0 = (float)nmatch[i]/(nmatch[i]+nmism[i]);
           f = (99*(0.7 + f0*logf(f0) + (1-f0)*logf(1-f0))/0.7);
        }
        phaseq.push(f);

		nmatch[i] = 0;
		nmism[i]  = 0;
	}

	if (n_sites_buff <=0) vrb.error("Overlap is empty");
	nsites_buff_d2.push_back(n_sites_buff/2);
	vrb.print("Buf " + stb.str(nsites_buff_d2.size() -1) + " ["+std::string(seek_chr)+":"+stb.str(seek_pos+1)+"-"+stb.str(last_pos+1)+"] [L_isec=" + stb.str(n_sites_buff) + " / L_tot=" + stb.str(n_sites_tot) + "] [Avg #hets=" + stb.str(stats_all.mean()) + "] [Switch rate=" + stb.str(nswap[1]*1.0 / nsamples) + "] [Avg phaseQ=" + stb.str(phaseq.mean()) + "]");
}

static bool lig_hdr_ids_identical(const bcf_hdr_t * out_hdr, const bcf_hdr_t * hdr_in) {
	if (!out_hdr || !hdr_in) return false;
	for (int dt : {BCF_DT_CTG, BCF_DT_ID}) {
		const int n = hdr_in->n[dt];
		if (n > out_hdr->n[dt]) return false;
		for (int id = 0; id < n; ++id) {
			const char * key = hdr_in->id[dt][id].key;
			if (!key) continue;
			if (bcf_hdr_id2int(out_hdr, dt, key) != id) return false;
		}
	}
	return true;
}

void ligater::ligate() {
	tac.clock();
	vrb.title("Ligating chunks");

	//Create all input file descriptors
	vrb.bullet("Creating file descriptor");

	std::string fname = options["output"].as < std::string > ();
	bcf_srs_t * sr =  bcf_sr_init();
	sr->require_index = 1;
	sr->max_unpack = BCF_UN_STR;
	int n_threads = options["threads"].as < int > ();
	const int in_io_threads = (n_threads > 1) ? std::min(n_threads, 12) : 1;
	if (in_io_threads > 1) if (bcf_sr_set_threads(sr, in_io_threads) < 0) vrb.error("Failed to create threads");

	struct input_chunk {
		std::string filename;
		int chrid;	//contig id in out_hdr
		int pos;	//position of the first record
	};
	std::vector<input_chunk> chunks(nfiles);
	bcf_hdr_t * out_hdr = NULL;	//headers merged in input-list order
	bcf1_t *line_t = bcf_init();
	std::string fploidy0;	//FPLOIDY of the first file ("" if absent); all files must agree

	for (int f = 0 ; f < nfiles ; f ++)
	{
		htsFile *fp = hts_open(filenames[f].c_str(), "r"); if ( !fp ) vrb.error("Failed to open [" + filenames[f] + "] (" + std::string(strerror(errno)) + "). The file may be missing, unreadable, or (if cloud-streamed) the read may have failed.");
		bcf_hdr_t *hdr = bcf_hdr_read(fp); if ( !hdr ) vrb.error("Failed to parse header of [" + filenames[f] +"]. The file may be malformed or truncated (e.g. an incomplete cloud-stream).");
		out_hdr = bcf_hdr_merge(out_hdr,hdr);	//samples come from the first file only (merge does not add samples)
		const int ns = bcf_hdr_nsamples(hdr);
		if ( ns != bcf_hdr_nsamples(out_hdr) ) vrb.error("Different number of samples in " + filenames[f] + ".");
		for (int j=0; j<ns; j++)
			if ( std::strcmp(out_hdr->samples[j], hdr->samples[j]) != 0 ) vrb.error("Different sample names in " + filenames[f] + ".");
		bcf_hrec_t * hrec_fploidy = bcf_hdr_get_hrec(hdr, BCF_HL_GEN, "FPLOIDY", NULL, NULL);
		const std::string fploidy = hrec_fploidy ? std::string(hrec_fploidy->value) : "";
		if (f == 0) fploidy0 = fploidy;
		else if (fploidy != fploidy0) vrb.error("Files [" + filenames[0] + "] (FPLOIDY=" + (fploidy0.empty() ? "missing" : fploidy0) + ") and [" + filenames[f] + "] (FPLOIDY=" + (fploidy.empty() ? "missing" : fploidy) + ") have different ploidy and cannot be ligated together. Ligate them separately (e.g. PAR and non-PAR regions of chrX).");
		if ( bcf_read(fp, hdr, line_t)!=0 ) vrb.error("Empty file detected: " + filenames[f] +".");
		chunks[f] = {filenames[f], bcf_hdr_id2int(out_hdr,BCF_DT_CTG,bcf_seqname(hdr,line_t)), (int)line_t->pos};
		bcf_hdr_destroy(hdr);
		if ( hts_close(fp)!=0 ) vrb.error("Close failed: " + filenames[f] + ".");
	}
	bcf_destroy(line_t);

	auto by_locus = [](const input_chunk & a, const input_chunk & b) { return std::tie(a.chrid, a.pos) < std::tie(b.chrid, b.pos); };
	if (!std::is_sorted(chunks.begin(), chunks.end(), by_locus))
	{
		vrb.bullet("Input files are not sorted by contig and position: sorting them");
		std::stable_sort(chunks.begin(), chunks.end(), by_locus);
	}

	std::vector<int> start_pos(nfiles);
	for (int f = 0 ; f < nfiles ; f ++)
	{
		filenames[f] = chunks[f].filename;

		const bool same_contig = f > 0 && chunks[f].chrid == chunks[f-1].chrid;
		if (same_contig && chunks[f].pos == chunks[f-1].pos)
			vrb.error("Files [" + chunks[f-1].filename + "] and [" + filenames[f] + "] both start at " + std::string(bcf_hdr_id2name(out_hdr, chunks[f].chrid)) + ":" + stb.str(chunks[f].pos + 1) + ". Duplicate or nested chunks cannot be ligated.");
		start_pos[f] = same_contig ? chunks[f].pos : -1;
	}

	nsamples = bcf_hdr_nsamples(out_hdr);

	nswap = {0,0};
	swap_phase = {std::vector<bool>(nsamples, false), std::vector<bool>(nsamples, false)};
	swap_indices = {std::vector<int>(), std::vector<int>()};
	nmatch = std::vector < int > (nsamples, 0);
	nmism = std::vector < int > (nsamples, 0);

	GTa = GTb = NULL;
	mGTa = 0, mGTb=0;

	htsFile * out_fp = hts_open(fname.c_str(),out_file_format.c_str());
	if ( out_fp == NULL ) vrb.error("Can't write to " + fname + ".");
	const bool use_par_write = (n_threads > 1 && nsamples >= 1024);
	const int out_io_threads = (n_threads > 1) ? ((nsamples >= 1000) ? std::min(n_threads, 24) : std::min(n_threads, 8)) : 1;
	if (use_par_write && out_io_threads > 1) hts_set_threads(out_fp, out_io_threads);
	else if (n_threads > 1) hts_set_opt(out_fp, HTS_OPT_THREAD_POOL, sr->p);
	bcf_hdr_add_sample(out_hdr, NULL);
	if (bcf_hdr_write(out_fp, out_hdr)) vrb.error("Failed to write header to output file");

	std::string fnidx= (out_file_type == OFILE_BCFC)? fname +".csi" : fname+".tbi";
	if (out_file_type!=OFILE_VCFU)
	{
		std::ifstream file_idx(fnidx);
		if (file_idx.good())
		{
			file_idx.close();
			if (std::remove(fnidx.c_str()))
			{
				vrb.warning("Detected index file. Were not able to delete it. Trying to skip index creation.");
				out_file_type=OFILE_VCFU;
			}
		}
		if (out_file_type!=OFILE_VCFU)
		{
			if (bcf_idx_init(out_fp, out_hdr, 14, fnidx.c_str())) vrb.error("Initializing index");
		}
	}

	// Parallel double-buffered in-place GT-swap + overlapped bcf_write pipeline (amortized only for large cohorts N>=1024)
	constexpr int WBATCH = 32;
	const int P_w = use_par_write ? std::min(n_threads, 16) : 1;

	struct WriteItem {
		bcf1_t * rec = nullptr;
		bcf_hdr_t * hdr_in = nullptr;
		bool uphalf = false;
		bool need_translate = true;
	};
	WriteItem wbatch[2][WBATCH];
	if (use_par_write) {
		for (int b = 0; b < 2; ++b)
			for (int j = 0; j < WBATCH; ++j)
				wbatch[b][j].rec = bcf_init1();
	}

	std::mutex pmtx;
	std::condition_variable pcv, pdone;
	std::function<void(int)> ptask;
	uint64_t pgen = 0;
	int pactive = 0;
	bool pstop = false;
	std::vector<std::thread> workers;
	std::vector<int32_t*> w_gta(P_w, nullptr);
	std::vector<int> w_mgta(P_w, 0);
	if (use_par_write && P_w > 1) {
		workers.reserve(P_w - 1);
		for (int tid = 1; tid < P_w; ++tid) {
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
	auto run_wpar = [&](const std::function<void(int)> & fn) {
		if (P_w <= 1) { fn(0); return; }
		{
			std::lock_guard<std::mutex> lk(pmtx);
			ptask = fn;
			pactive = P_w - 1;
			++pgen;
			pcv.notify_all();
		}
		fn(0);
		{
			std::unique_lock<std::mutex> lk(pmtx);
			pdone.wait(lk, [&]() { return pactive == 0; });
		}
	};

	std::mutex wmtx;
	std::condition_variable wcv_work, wcv_done;
	int w_buf = -1, w_cnt = 0;
	bool w_busy = false, w_stop = false;
	bool write_failed = false;
	std::thread writer_th;
	if (use_par_write) {
		writer_th = std::thread([&]() {
			for (;;) {
				int buf = -1, cnt = 0;
				{
					std::unique_lock<std::mutex> lk(wmtx);
					wcv_work.wait(lk, [&]() { return w_busy || w_stop; });
					if (!w_busy && w_stop) return;
					buf = w_buf; cnt = w_cnt;
				}
				for (int dl = 0; dl < cnt; ++dl) {
					if (bcf_write(out_fp, out_hdr, wbatch[buf][dl].rec)) {
						write_failed = true;
						break;
					}
				}
				{
					std::lock_guard<std::mutex> lk(wmtx);
					w_busy = false;
					wcv_done.notify_one();
				}
			}
		});
	}

	int cur_buf = 0, cur_cnt = 0;
	auto wait_writer_idle = [&]() {
		if (!use_par_write) return;
		std::unique_lock<std::mutex> lk(wmtx);
		wcv_done.wait(lk, [&]() { return !w_busy; });
		if (write_failed) vrb.error("Failed to write the record output to file");
	};
	auto flush_write_batch = [&](bool drain_writer) {
		if (!use_par_write) return;
		if (cur_cnt > 0) {
			const int cnt = cur_cnt;
			const int buf = cur_buf;
			std::atomic<int> next_dl(0);
			run_wpar([&](int tid) {
				for (;;) {
					const int dl = next_dl.fetch_add(1, std::memory_order_relaxed);
					if (dl >= cnt) break;
					WriteItem & it = wbatch[buf][dl];
					bcf1_t * rec = it.rec;
					const bool uphalf = it.uphalf;
					if (nswap[uphalf] > 0) {
						bcf_unpack(rec, BCF_UN_FMT);
						bcf_fmt_t * fmt = bcf_get_fmt(it.hdr_in, rec, "GT");
						if (fmt && fmt->type == BCF_BT_INT8 && fmt->n == 2 && rec->n_sample == nsamples) {
							// Zero-copy in-place raw int8_t GT phase flip inside rec->indiv.s (zero indiv_dirty, zero bcf1_sync!)
							int8_t * __restrict__ p = (int8_t *)fmt->p;
							const auto & sw_idx = swap_indices[uphalf];
							for (int idx : sw_idx) {
								int8_t * g = p + ((size_t)idx << 1);
								const int8_t b0 = g[0], b1 = g[1];
								if ((b0 >> 1) == 0 || b0 == bcf_int8_missing || b1 == bcf_int8_vector_end) continue;
								if (!(b1 & 1)) continue;
								g[0] = ((uint8_t)(b1 - 4) <= 1u) ? (int8_t)5 : (int8_t)3;
								g[1] = ((uint8_t)(b0 - 4) <= 1u) ? (int8_t)5 : (int8_t)3;
							}
						} else {
							const int nGTs = bcf_get_genotypes(it.hdr_in, rec, &w_gta[tid], &w_mgta[tid]);
							if (nGTs == 2 * nsamples) {
								int32_t * gt_arr = w_gta[tid];
								for (int idx : swap_indices[uphalf]) {
									int * gt = gt_arr + ((size_t)idx << 1);
									if (bcf_gt_is_missing(gt[0]) || gt[1] == bcf_int32_vector_end) continue;
									if (!bcf_gt_is_phased(gt[1])) continue;
									const int gt0 = bcf_gt_phased(bcf_gt_allele(gt[1]) == 1);
									const int gt1 = bcf_gt_phased(bcf_gt_allele(gt[0]) == 1);
									gt[0] = gt0; gt[1] = gt1;
								}
								bcf_update_genotypes(it.hdr_in, rec, gt_arr, nGTs);
							}
						}
					}
					if (it.need_translate) bcf_translate(out_hdr, it.hdr_in, rec);
				}
			});
			{
				std::unique_lock<std::mutex> lk(wmtx);
				wcv_done.wait(lk, [&]() { return !w_busy; });
				if (write_failed) vrb.error("Failed to write the record output to file");
				w_buf = buf;
				w_cnt = cnt;
				w_busy = true;
				wcv_work.notify_one();
			}
			cur_buf ^= 1;
			cur_cnt = 0;
		}
		if (drain_writer) wait_writer_idle();
	};

	bool reader_need_tr[2] = {true, true};
	auto refresh_reader_tr = [&]() {
		for (int r = 0; r < sr->nreaders && r < 2; ++r)
			reader_need_tr[r] = !lig_hdr_ids_identical(out_hdr, sr->readers[r].header);
	};

	auto enqueue_record = [&](bcf_hdr_t * hdr_in, bcf1_t * rec, const bool uphalf, const bool need_tr) {
		if (!use_par_write) {
			if (nswap[uphalf] > 0) {
				bcf_unpack(rec, BCF_UN_FMT);
				bcf_fmt_t * fmt = bcf_get_fmt(hdr_in, rec, "GT");
				if (fmt && fmt->type == BCF_BT_INT8 && fmt->n == 2 && rec->n_sample == nsamples) {
					int8_t * __restrict__ p = (int8_t *)fmt->p;
					for (int idx : swap_indices[uphalf]) {
						int8_t * g = p + ((size_t)idx << 1);
						const int8_t b0 = g[0], b1 = g[1];
						if ((b0 >> 1) == 0 || b0 == bcf_int8_missing || b1 == bcf_int8_vector_end) continue;
						if (!(b1 & 1)) continue;
						g[0] = ((uint8_t)(b1 - 4) <= 1u) ? (int8_t)5 : (int8_t)3;
						g[1] = ((uint8_t)(b0 - 4) <= 1u) ? (int8_t)5 : (int8_t)3;
					}
				} else {
					phase_update(hdr_in, rec, uphalf);
				}
			}
			if (need_tr) bcf_translate(out_hdr, hdr_in, rec);
			if (bcf_write(out_fp, out_hdr, rec)) vrb.error("Failed to write the record output to file");
			return;
		}
		WriteItem & it = wbatch[cur_buf][cur_cnt];
		bcf_copy(it.rec, rec);
		it.hdr_in = hdr_in;
		it.uphalf = uphalf;
		it.need_translate = need_tr;
		if (++cur_cnt == WBATCH) flush_write_batch(false);
	};

	bcf1_t* line = NULL;
	int i = 0;
	int n_variants = 0;
	int n_variants_at_start_cnk = 0;
	int n_sites_buff = 0;

	int prev_readers_size = 0;
    std::string prev_chr = "";
    std::array<int,2> prev_pos = {0,0};
    int first_pos = 0;
    int ifname = 0;

	vrb.bullet("#samples = " + stb.str(nsamples));
	vrb.print("");
	tac.clock();

    // keep only two open files at a time
    while ( ifname < nfiles )
    {
        flush_write_batch(true);
        int new_file = 0;
        while ( sr->nreaders < 2 && ifname < nfiles )
        {
            if ( sr->nreaders==0 && start_pos[ifname]!=-1 )
                vrb.warning("Files [" + filenames[ifname-1] + "] and [" + filenames[ifname] + "] do not overlap: gap on " + prev_chr + " before position " + stb.str(start_pos[ifname] + 1) + ". Phase cannot be aligned across the gap; is a chunk missing from the input list?");
            if ( !bcf_sr_add_reader (sr, filenames[ifname].c_str())) vrb.error("Failed to open/index [" + filenames[ifname] + "]: " + std::string(bcf_sr_strerror(sr->errnum)) + ". The file may be missing, malformed, or (if cloud-streamed) the read may have failed.");
            new_file = 1;
            ifname++;
            if ( start_pos[ifname-1]==-1 )   // new chromosome, start with only one file open
            {
                nswap = {0,0};
                swap_phase = {std::vector<bool>(nsamples, false), std::vector<bool>(nsamples, false)};
                swap_indices = {std::vector<int>(), std::vector<int>()};
                prev_readers_size = 0;
                n_sites_buff = 0;
                break;
            }
            if ( ifname < nfiles && start_pos[ifname]==-1 ) break;
        }
        refresh_reader_tr();

        int seek_pos = -1;
        int seek_chr = -1;
        if ( bcf_sr_has_line(sr,0) )
        {
            bcf1_t *line0 = bcf_sr_get_line(sr,0);
            bcf_sr_seek(sr, bcf_seqname(sr->readers[0].header,line0), line0->pos);
            seek_pos = line0->pos;
            seek_chr = bcf_hdr_name2id(out_hdr, bcf_seqname(sr->readers[0].header,line0));
        }
        else if ( new_file ) bcf_sr_seek(sr,NULL,0);

        int nret;
        while ( (nret = bcf_sr_next_line(sr)) )
        {
            if ( sr->nreaders==2 && bcf_sr_has_line(sr,0) && !bcf_sr_has_line(sr,1) && bcf_sr_region_done(sr,1) )
                vrb.error("File [" + std::string(sr->readers[1].fname) + "] is nested inside [" + std::string(sr->readers[0].fname) + "]. Nested chunks cannot be ligated.");
            if ( !bcf_sr_has_line(sr,0) ) if ( bcf_sr_region_done(sr,0) ) {
                flush_write_batch(true);
                bcf_sr_remove_reader(sr, 0);
                refresh_reader_tr();
            }

            for (i=0; i<sr->nreaders; i++) if ( bcf_sr_has_line(sr,i) ) break;
            line = bcf_sr_get_line(sr,i);

            if ( seek_chr>=0 && seek_pos>line->pos && seek_chr==bcf_hdr_name2id(out_hdr, bcf_seqname(sr->readers[i].header,line)) ) continue;
            seek_pos = seek_chr = -1;

            int must_seek = 0;
            while ( ifname < nfiles && start_pos[ifname]!=-1 && line->pos >= start_pos[ifname] )
            {
                if (!must_seek) flush_write_batch(true);
                must_seek = 1;
                if ( !bcf_sr_add_reader(sr, filenames[ifname].c_str())) vrb.error("Failed to open/index [" + filenames[ifname] + "]: " + std::string(bcf_sr_strerror(sr->errnum)) + ". The file may be missing, malformed, or (if cloud-streamed) the read may have failed.");
                if  (sr->nreaders>2) vrb.error("Three files overlapping at position: " + std::to_string(line->pos+1));
                ifname++;
            }
            if ( must_seek )
            {
                refresh_reader_tr();
                bcf_sr_seek(sr, bcf_seqname(sr->readers[i].header,line), line->pos);
                seek_pos = line->pos;
                seek_chr = bcf_hdr_name2id(out_hdr, bcf_seqname(sr->readers[i].header,line));
                continue;
            }

            if ( sr->nreaders>1 && ((!bcf_sr_has_line(sr,0) && !bcf_sr_region_done(sr,0)) || (!bcf_sr_has_line(sr,1) && !bcf_sr_region_done(sr,1))) )
            {
            	const bool uphalf = !bcf_sr_has_line(sr,0);
            	line = bcf_sr_get_line(sr,uphalf);
				enqueue_record(sr->readers[0].header, line, uphalf, reader_need_tr[0]);
                prev_pos[uphalf]=line->pos;
                prev_readers_size = sr->nreaders;
				n_variants++;
            	continue;
            }

            if (sr->nreaders<2)
            {
            	if (prev_readers_size == 0)
            	{
            		n_variants_at_start_cnk = n_variants;
            		prev_chr = std::string(bcf_seqname(sr->readers[i].header,line));
            		first_pos = (int)bcf_sr_get_line(sr,i)->pos + 1;
            		vrb.wait("Cnk " + stb.str(ifname-1) + " [" + prev_chr + ":" + stb.str(first_pos) + "-]");
            	}
            	else if (prev_readers_size == 2)
    			{
            		flush_write_batch(true);
            		n_variants_at_start_cnk = n_variants;
            		prev_chr = std::string(bcf_seqname(sr->readers[i].header,line));
            		first_pos = (int)bcf_sr_get_line(sr,i)->pos + 1;
    				vrb.wait("Cnk " + stb.str(ifname-1) + " [" + prev_chr + ":" + stb.str(first_pos) + "-]");
    				n_sites_buff = 0;
            		nswap[0]=nswap[1];
            		swap_phase[0] = swap_phase[1];
            		swap_indices[0] = swap_indices[1];
    			}
				line = bcf_sr_get_line(sr,i);
    			enqueue_record(sr->readers[0].header, line, i, reader_need_tr[0]);
            	prev_pos[i]=line->pos;
            }
            else
            {
            	if (n_sites_buff==0)
            	{
            		flush_write_batch(true);
            		prev_chr = std::string(bcf_seqname(sr->readers[i].header,line));
    				vrb.print("Cnk " + stb.str(ifname-2) + " [" + prev_chr + ":" + stb.str(first_pos) + "-" + stb.str(prev_pos[0] + 1) + "] [L=" + stb.str(n_variants-n_variants_at_start_cnk) + "]" );
            		scan_overlap(ifname, bcf_seqname(sr->readers[i].header,line), line->pos);
            	}

				const bool uphalf = n_sites_buff >= nsites_buff_d2.back();
				line = bcf_sr_get_line(sr,uphalf);
				enqueue_record(sr->readers[uphalf].header, line, uphalf, reader_need_tr[uphalf]);
				++n_sites_buff;
	            prev_pos[0]=prev_pos[1]=line->pos;
            }
            prev_readers_size = sr->nreaders;
    		n_variants++;
        }
        flush_write_batch(true);
        if (sr->errnum) vrb.error("Error reading VCF/BCF mid-stream during concatenation: " + std::string(bcf_sr_strerror(sr->errnum)) + ". An input chunk may be incomplete or, if cloud-streamed, the read dropped.");
        if ( sr->nreaders ) while ( sr->nreaders ) bcf_sr_remove_reader(sr, 0);
    }
	flush_write_batch(true);
	if (use_par_write) {
		{
			std::lock_guard<std::mutex> lk(wmtx);
			w_stop = true;
			wcv_work.notify_one();
		}
		if (writer_th.joinable()) writer_th.join();
		if (P_w > 1) {
			{
				std::lock_guard<std::mutex> lk(pmtx);
				pstop = true;
				pcv.notify_all();
			}
			for (auto & th : workers) if (th.joinable()) th.join();
		}
		for (int b = 0; b < 2; ++b)
			for (int j = 0; j < WBATCH; ++j)
				bcf_destroy1(wbatch[b][j].rec);
		for (int t = 0; t < P_w; ++t) free(w_gta[t]);
	}

	vrb.print("Cnk " + stb.str(ifname-1) + " [" + prev_chr + ":" + stb.str(first_pos) + "-" + stb.str(prev_pos[0] + 1) + "] [L=" + stb.str(n_variants-n_variants_at_start_cnk) + "]" );
	if (out_file_type!=OFILE_VCFU)
	{
		if (bcf_idx_save(out_fp)) vrb.warning("Error writing index");
	}

	if (hts_close(out_fp)) vrb.error("Non zero status when closing VCF/BCF file descriptor");
	out_fp=NULL;
	bcf_sr_destroy(sr);
	sr=NULL;
	bcf_hdr_destroy(out_hdr);
	out_hdr=NULL;
	if (GTa) free(GTa);
	GTa=NULL;
	if (GTb) free(GTb);
	GTb=NULL;
	if (n_variants == 0) vrb.error("No variants to be phased in files");
	vrb.title("Writing completed [L=" + stb.str(n_variants) + "] (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");
}

