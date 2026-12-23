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

#include <io/genotype_writer.h>
#include "../../versions/versions.h"
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <functional>

#define OFILE_VCFU	0
#define OFILE_VCFC	1
#define OFILE_BCFC	2

#define OFILE_BGENU	3
#define OFILE_BGENG	4
#define OFILE_BGENZ	5

genotype_writer::genotype_writer(const haplotype_set & _H, const genotype_set & _G, const variant_map & _V, const caller &  _C): H(_H), G(_G), V(_V), C(_C) {
}

genotype_writer::~genotype_writer() {
}

void genotype_writer::writeGenotypes(const std::string fname, OutputFormat output_fmt, OutputCompression output_compr, const int n_bits_bgen, const int n_main, const int n_threads, const std::string fai_fname, const int compression_level) const {
	tac.clock();
	unsigned int file_type = OFILE_BCFC;
	std::string file_format = "wb";

	if (output_fmt == OutputFormat::VCF)
	{
		if (output_compr == OutputCompression::NONE) {file_format = "w"; file_type = OFILE_VCFU;}
		else {file_format = "wz"; file_type = OFILE_VCFC;}
	}

	//htslib takes the compression level as a digit in the mode string
	if (file_type != OFILE_VCFU) file_format += std::to_string(compression_level);

	const int n_samples = (int)G.vecG.size();
	const int io_threads = (n_samples >= 1000) ? std::min(n_threads, 24) : std::min(n_threads, 8);
	htsFile * fp = hts_open(fname.c_str(),file_format.c_str());
	if (io_threads > 1) hts_set_threads(fp, io_threads);
	bcf_hdr_t * hdr = bcf_hdr_init("w");

	std::string file_fmt = "";
	switch (file_type) {
		case OFILE_VCFU: file_fmt="VCF"; break;
		case OFILE_VCFC: file_fmt="VCF"; break;
		case OFILE_BCFC: file_fmt="BCF"; break;
	}

	// Create VCF header
	bcf_hdr_append(hdr, std::string("##fileDate="+tac.date()).c_str());
	bcf_hdr_append(hdr, std::string("##source=GLIMPSE_phase v" + std::string(PHASE_VERSION)).c_str());
	if (!fai_fname.empty()) update_header_from_fai(hdr,fai_fname);
	else bcf_hdr_append(hdr, std::string("##contig=<ID="+ V.chrid + ">").c_str());
	bcf_hdr_append(hdr, "##INFO=<ID=RAF,Number=A,Type=Float,Description=\"ALT allele frequency in the reference panel\">");
	bcf_hdr_append(hdr, "##INFO=<ID=AF,Number=A,Type=Float,Description=\"ALT allele frequency computed from DS/GP field across target samples\">");
	bcf_hdr_append(hdr, "##INFO=<ID=INFO,Number=A,Type=Float,Description=\"IMPUTE info quality score\">");
	bcf_hdr_append(hdr, "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Phased genotypes\">");
	bcf_hdr_append(hdr, "##FORMAT=<ID=DS,Number=1,Type=Float,Description=\"Genotype dosage\">");
	bcf_hdr_append(hdr, "##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">");
	bcf_hdr_append(hdr, std::string("##NMAIN="+stb.str(n_main)).c_str());
	bcf_hdr_append(hdr, std::string("##FPLOIDY="+stb.str(H.fploidy)).c_str());

	//Add samples
	for (int i = 0 ; i < n_samples ; i ++) bcf_hdr_add_sample(hdr, G.vecG[i]->name.c_str());
	bcf_hdr_add_sample(hdr, NULL);      // to update internal structures
	if (bcf_hdr_write(fp, hdr) )  vrb.error("Failed to write header to file [" + std::string(fname) + "]");

	//Add records
	const int max_ploidy = H.max_ploidy;
	const int gp_stride = max_ploidy + 1;
	const int nsites = (int)V.vec_pos.size();
	float prog_step = 1.0f / std::max(1, nsites);
	float prog_bar = 0.0f;
	int32_t chrid = bcf_hdr_name2id(hdr, V.chrid.c_str());
	const int gt_phased_0 = bcf_gt_phased(false);
	const int gt_phased_1 = bcf_gt_phased(true);

	if (n_threads > 1 && n_samples >= 64 && nsites >= 4) {
		// Wave 7: double-buffered parallel sparse-bucket BCF encoding + overlapped BGZF writer
		// Preserves exact ascending-sample floating-point summation and record order (100% bit-exact).
		constexpr int BATCH = 32;
		const int P = std::min(n_threads, 16);

		struct SparseEntry {
			int sample;
			inferred_genotype sd;
		};

		// Persistent local worker pool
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

		// Per-worker reusable template arrays (initialized once to Ref/Ref defaults, sparsely patched & restored)
		struct WorkerScratch {
			std::vector<int> gt;
			std::vector<float> ds;
			std::vector<float> gp;
			std::string alleles;
		};
		std::vector<WorkerScratch> scratch(P);
		run_local_par([&](int tid) {
			auto & sc = scratch[tid];
			sc.gt.assign((size_t)n_samples * max_ploidy, gt_phased_0);
			sc.ds.assign((size_t)n_samples, 0.0f);
			sc.gp.assign((size_t)n_samples * gp_stride, 0.0f);
			sc.alleles.reserve(64);
			for (int i = 0; i < n_samples; ++i) {
				sc.gp[(size_t)gp_stride * i] = 1.0f;
				if (max_ploidy > 1 && G.vecG[i]->ploidy == 1) {
					sc.gt[(size_t)max_ploidy * i + 1] = bcf_int32_vector_end;
					bcf_float_set(&sc.gp[(size_t)gp_stride * i + 2], bcf_float_vector_end);
				}
			}
		});

		// Double-buffered bcf1_t records for overlapped bcf_write1
		bcf1_t * batch_recs[2][BATCH];
		for (int b = 0; b < 2; ++b)
			for (int j = 0; j < BATCH; ++j)
				batch_recs[b][j] = bcf_init1();

		// Dedicated writer thread for overlapped bcf_write1
		std::mutex wmtx;
		std::condition_variable wcv_work, wcv_done;
		int w_buf = -1, w_cnt = 0, w_l0 = 0;
		bool w_busy = false, w_stop = false;
		std::string write_err;
		std::thread writer_th([&]() {
			for (;;) {
				int buf = -1, cnt = 0, l0 = 0;
				{
					std::unique_lock<std::mutex> lk(wmtx);
					wcv_work.wait(lk, [&]() { return w_busy || w_stop; });
					if (!w_busy && w_stop) return;
					buf = w_buf; cnt = w_cnt; l0 = w_l0;
				}
				for (int dl = 0; dl < cnt; ++dl) {
					if (bcf_write1(fp, hdr, batch_recs[buf][dl])) {
						const variant * var = V.vec_pos[l0 + dl];
						write_err = "Failed to write the record [" + V.chrid + ":" + std::to_string(var->bp) + "_" + var->ref + "_" + var->alt + "] to file [" + std::string(fname) + "]";
						break;
					}
					prog_bar += prog_step;
					vrb.progress("  * " + file_fmt + " writing", prog_bar);
				}
				{
					std::lock_guard<std::mutex> lk(wmtx);
					w_busy = false;
					wcv_done.notify_one();
				}
			}
		});

		std::vector<int> ptr_gps(n_samples, 0);
		std::vector<std::vector<std::vector<SparseEntry>>> buckets(P, std::vector<std::vector<SparseEntry>>(BATCH));

		int cur_buf = 0;
		for (int l0 = 0; l0 < nsites; l0 += BATCH) {
			const int cur_B = std::min(BATCH, nsites - l0);
			const int l1 = l0 + cur_B;

			// Step A: parallel sample-partitioned sparse transpose into buckets[tid][dl]
			run_local_par([&](int tid) {
				auto & my_b = buckets[tid];
				for (int dl = 0; dl < cur_B; ++dl) my_b[dl].clear();
				const int i_beg = (int)((long long)tid * n_samples / P);
				const int i_end = (int)((long long)(tid + 1) * n_samples / P);
				for (int i = i_beg; i < i_end; ++i) {
					const auto & svec = G.vecG[i]->stored_data;
					const int sz = (int)svec.size();
					int ptr = ptr_gps[i];
					while (ptr < sz && svec[ptr].getIdx() < l1) {
						my_b[svec[ptr].getIdx() - l0].push_back({i, svec[ptr]});
						++ptr;
					}
					ptr_gps[i] = ptr;
				}
			});

			// Step B: parallel site-level sparse patch, exact ascending-i stats, bcf_update_*, sparse restore
			std::atomic<int> next_dl(0);
			run_local_par([&](int tid) {
				auto & sc = scratch[tid];
				int * genotypes = sc.gt.data();
				float * dosages = sc.ds.data();
				float * posteriors = sc.gp.data();
				std::string & alleles = sc.alleles;

				for (;;) {
					const int dl = next_dl.fetch_add(1, std::memory_order_relaxed);
					if (dl >= cur_B) break;
					const int l = l0 + dl;
					bcf1_t * rec = batch_recs[cur_buf][dl];
					bcf_clear1(rec);

					const variant * var = V.vec_pos[l];
					rec->rid = chrid;
					rec->pos = var->bp - 1;
					bcf_update_id(hdr, rec, var->id.c_str());
					alleles.clear();
					alleles.append(var->ref);
					alleles.push_back(',');
					alleles.append(var->alt);
					bcf_update_alleles_str(hdr, rec, alleles.c_str());

					float ds_sum = 0.0f, ds2_sum = 0.0f, ds4_sum = 0.0f;
					// Visit t = 0..P-1 in ascending sample order -> bit-identical float summation
					for (int t = 0; t < P; ++t) {
						const auto & vec = buckets[t][dl];
						for (const auto & e : vec) {
							const int i = e.sample;
							const int ploidy = G.vecG[i]->ploidy;
							const auto & sd = e.sd;
							float * p_out = &posteriors[(size_t)gp_stride * i];

							const float gp0 = sd.gp0;
							const float gp1 = sd.gp1;
							float gp2 = 0.0f, ds = 0.0f;
							if (ploidy > 1) {
								gp2 = sd.getGp2();
								ds = gp1 + 2.0f * gp2;
								if (gp1 > gp0 && gp1 > gp2) {
									const bool hds = sd.getHds();
									genotypes[(size_t)max_ploidy * i + hds] = gt_phased_1;
									genotypes[(size_t)max_ploidy * i + (1 - hds)] = gt_phased_0;
								} else {
									const int gt_val = (gp0 < gp2) ? gt_phased_1 : gt_phased_0;
									genotypes[(size_t)max_ploidy * i + 0] = gt_val;
									genotypes[(size_t)max_ploidy * i + 1] = gt_val;
								}
							} else {
								ds = gp1;
								genotypes[(size_t)max_ploidy * i + 0] = (gp0 < gp1) ? gt_phased_1 : gt_phased_0;
							}

							dosages[i] = std::roundf(ds * 1000.0) / 1000.0;
							p_out[0] = floorf(gp0 * 1000.0) / 1000.0;
							p_out[1] = floorf(gp1 * 1000.0) / 1000.0;
							struct PsItem { float k; float * p; };
							PsItem items[3];
							int n_items = 0;
							auto push_unique = [&](float k, float * p) {
								for (int j = 0; j < n_items; ++j) if (items[j].k == k) return;
								items[n_items++] = {k, p};
							};
							push_unique(1.0f - (gp0 - p_out[0]), &p_out[0]);
							push_unique(1.0f - (gp1 - p_out[1]), &p_out[1]);
							if (max_ploidy > 1 && ploidy > 1) {
								p_out[2] = floorf(std::max(1.0f - (p_out[0] + p_out[1]), 0.0f) * 1000.0) / 1000.0;
								push_unique(1.0f - (gp2 - p_out[2]), &p_out[2]);
							}
							if (n_items >= 2 && items[1].k < items[0].k) std::swap(items[0], items[1]);
							if (n_items == 3 && items[2].k < items[1].k) {
								std::swap(items[1], items[2]);
								if (items[1].k < items[0].k) std::swap(items[0], items[1]);
							}
							for (int j = 0; j < n_items; ++j) {
								const float s = (ploidy > 1) ? ((p_out[0] + p_out[1]) + p_out[2]) : (p_out[0] + p_out[1]);
								if (!(s < 0.9999f)) break;
								*(items[j].p) += 0.001f;
							}

							ds_sum += ds;
							ds2_sum += ds * ds;
							ds4_sum += (ploidy > 1) ? (gp1 + 4.0 * gp2) : gp1;
						}
					}

					float freq_alt_refp = var->calt * 1.0f / (var->calt + var->cref);
					float freq_alt_main = ds_sum / H.n_tar_haps;
					float infoscore = (freq_alt_main>0.0 && freq_alt_main<1.0) ? (float)(1.0 - (ds4_sum - ds2_sum) / (H.n_tar_haps * freq_alt_main * (1.0 - freq_alt_main))) : 1.0f;
					infoscore = (infoscore<0.0f)?0.0f:infoscore;
					infoscore = roundf(infoscore * 1000.0) / 1000.0;
					bcf_update_info_float(hdr, rec, "RAF", &freq_alt_refp, 1);
					bcf_update_info_float(hdr, rec, "AF", &freq_alt_main, 1);
					bcf_update_info_float(hdr, rec, "INFO", &infoscore, 1);

					bcf_update_genotypes(hdr, rec, genotypes, n_samples * max_ploidy);
					bcf_update_format_float(hdr, rec, "DS", dosages, n_samples);
					bcf_update_format_float(hdr, rec, "GP", posteriors, n_samples * gp_stride);

					// Sparsely restore only patched entries back to Ref/Ref defaults
					for (int t = 0; t < P; ++t) {
						const auto & vec = buckets[t][dl];
						for (const auto & e : vec) {
							const int i = e.sample;
							const int ploidy = G.vecG[i]->ploidy;
							genotypes[(size_t)max_ploidy * i + 0] = gt_phased_0;
							if (max_ploidy > 1 && ploidy > 1) genotypes[(size_t)max_ploidy * i + 1] = gt_phased_0;
							dosages[i] = 0.0f;
							float * p_out = &posteriors[(size_t)gp_stride * i];
							p_out[0] = 1.0f;
							p_out[1] = 0.0f;
							if (max_ploidy > 1 && ploidy > 1) p_out[2] = 0.0f;
						}
					}
				}
			});

			// Wait for previous batch write to finish, then hand off cur_buf to writer thread
			{
				std::unique_lock<std::mutex> lk(wmtx);
				wcv_done.wait(lk, [&]() { return !w_busy; });
				if (!write_err.empty()) break;
				w_buf = cur_buf;
				w_cnt = cur_B;
				w_l0 = l0;
				w_busy = true;
				wcv_work.notify_one();
			}
			cur_buf ^= 1;
		}

		// Wait for final batch & shut down writer + workers
		{
			std::unique_lock<std::mutex> lk(wmtx);
			wcv_done.wait(lk, [&]() { return !w_busy; });
			w_stop = true;
			wcv_work.notify_one();
		}
		if (writer_th.joinable()) writer_th.join();
		{
			std::lock_guard<std::mutex> lk(pmtx);
			pstop = true;
			pcv.notify_all();
		}
		for (auto & th : workers) if (th.joinable()) th.join();
		for (int b = 0; b < 2; ++b)
			for (int j = 0; j < BATCH; ++j)
				bcf_destroy1(batch_recs[b][j]);
		if (!write_err.empty()) vrb.error(write_err);
	} else {
		bcf1_t *rec = bcf_init1();
		std::vector < int > ptr_gps(n_samples, 0);
		int * genotypes = (int*)malloc((size_t)n_samples * max_ploidy * sizeof(int));
		float * dosages = (float*)malloc((size_t)n_samples * sizeof(float));
		float * posteriors = (float*)malloc((size_t)n_samples * gp_stride * sizeof(float));
		std::string alleles;
		alleles.reserve(64);

		for (int l = 0 ; l < nsites ; l ++) {
			bcf_clear1(rec);
			const variant * var = V.vec_pos[l];
			rec->rid = chrid;
			rec->pos = var->bp - 1;
			bcf_update_id(hdr, rec, var->id.c_str());
			alleles.clear();
			alleles.append(var->ref);
			alleles.push_back(',');
			alleles.append(var->alt);
			bcf_update_alleles_str(hdr, rec, alleles.c_str());

			float ds_sum = 0.0f, ds2_sum = 0.0f, ds4_sum = 0.0f;
			std::fill(&genotypes[0], &genotypes[0] + max_ploidy * n_samples, gt_phased_0);
			for (int i = 0 ; i < n_samples ; i++)
			{
				const genotype * gi = G.vecG[i];
				const int ploidy = gi->ploidy;
				float * p_out = &posteriors[gp_stride * i];
				const int ptr = ptr_gps[i];

				if (ptr < (int)gi->stored_data.size() && gi->stored_data[ptr].getIdx() == l)
				{
					const auto & sd = gi->stored_data[ptr];
					ptr_gps[i] = ptr + 1;
					const float gp0 = sd.gp0;
					const float gp1 = sd.gp1;
					float gp2 = 0.0f, ds = 0.0f;
					if (ploidy > 1)
					{
						gp2 = sd.getGp2();
						ds = gp1 + 2.0f * gp2;
						if (gp1 > gp0 && gp1 > gp2)
						{
							const bool hds = sd.getHds();
							genotypes[max_ploidy * i + hds] = gt_phased_1;
							genotypes[max_ploidy * i + (1 - hds)] = gt_phased_0;
						}
						else
						{
							const int gt_val = (gp0 < gp2) ? gt_phased_1 : gt_phased_0;
							genotypes[max_ploidy * i + 0] = gt_val;
							genotypes[max_ploidy * i + 1] = gt_val;
						}
					}
					else
					{
						ds = gp1;
						genotypes[max_ploidy * i + 0] = (gp0 < gp1) ? gt_phased_1 : gt_phased_0;
						if (max_ploidy > 1) genotypes[max_ploidy * i + 1] = bcf_int32_vector_end;
					}

					dosages[i] = std::roundf(ds * 1000.0) / 1000.0;
					p_out[0] = floorf(gp0 * 1000.0) / 1000.0;
					p_out[1] = floorf(gp1 * 1000.0) / 1000.0;
					struct PsItem { float k; float * p; };
					PsItem items[3];
					int n_items = 0;
					auto push_unique = [&](float k, float * p) {
						for (int j = 0; j < n_items; ++j) if (items[j].k == k) return;
						items[n_items++] = {k, p};
					};
					push_unique(1.0f - (gp0 - p_out[0]), &p_out[0]);
					push_unique(1.0f - (gp1 - p_out[1]), &p_out[1]);
					if (max_ploidy > 1)
					{
						if (ploidy > 1)
						{
							p_out[2] = floorf(std::max(1.0f - (p_out[0] + p_out[1]), 0.0f) * 1000.0) / 1000.0;
							push_unique(1.0f - (gp2 - p_out[2]), &p_out[2]);
						}
						else
						{
							genotypes[max_ploidy * i + 1] = bcf_int32_vector_end;
							bcf_float_set(&p_out[2], bcf_float_vector_end);
						}
					}
					if (n_items >= 2 && items[1].k < items[0].k) std::swap(items[0], items[1]);
					if (n_items == 3 && items[2].k < items[1].k)
					{
						std::swap(items[1], items[2]);
						if (items[1].k < items[0].k) std::swap(items[0], items[1]);
					}
					for (int j = 0; j < n_items; ++j)
					{
						const float s = (ploidy > 1) ? ((p_out[0] + p_out[1]) + p_out[2]) : (p_out[0] + p_out[1]);
						if (!(s < 0.9999f)) break;
						*(items[j].p) += 0.001f;
					}

					ds_sum += ds;
					ds2_sum += ds * ds;
					ds4_sum += (ploidy > 1) ? (gp1 + 4.0 * gp2) : gp1;
				}
				else
				{
					dosages[i] = 0.0f;
					p_out[0] = 1.0f;
					p_out[1] = 0.0f;
					if (max_ploidy > 1)
					{
						if (ploidy > 1) p_out[2] = 0.0f;
						else
						{
							genotypes[max_ploidy * i + 1] = bcf_int32_vector_end;
							bcf_float_set(&p_out[2], bcf_float_vector_end);
						}
					}
				}
			}

			float freq_alt_refp = var->calt * 1.0f / (var->calt + var->cref);
			float freq_alt_main = ds_sum / H.n_tar_haps;
			float infoscore = (freq_alt_main>0.0 && freq_alt_main<1.0) ? (float)(1.0 - (ds4_sum - ds2_sum) / (H.n_tar_haps * freq_alt_main * (1.0 - freq_alt_main))) : 1.0f;
			infoscore = (infoscore<0.0f)?0.0f:infoscore;
			infoscore = roundf(infoscore * 1000.0) / 1000.0;
			bcf_update_info_float(hdr, rec, "RAF", &freq_alt_refp, 1);
			bcf_update_info_float(hdr, rec, "AF", &freq_alt_main, 1);
			bcf_update_info_float(hdr, rec, "INFO", &infoscore, 1);

			bcf_update_genotypes(hdr, rec, genotypes, n_samples * max_ploidy);
			bcf_update_format_float(hdr, rec, "DS", dosages, n_samples);
			bcf_update_format_float(hdr, rec, "GP", posteriors, n_samples * gp_stride);

			if (bcf_write1(fp, hdr, rec) ) vrb.error("Failed to write the record [" + V.chrid + ":" + std::to_string(var->bp) + "_" + var->ref + "_" + var->alt +"] to file [" + std::string(fname) + "]");
			prog_bar+=prog_step;
			vrb.progress("  * " + file_fmt + " writing", prog_bar);
		}
		free(genotypes);
		free(dosages);
		free(posteriors);
		bcf_destroy1(rec);
	}
	bcf_hdr_destroy(hdr);
	if (hts_close(fp)) vrb.error("Non zero status when closing VCF/BCF file descriptor");

	switch (file_type) {
	case OFILE_VCFU: vrb.bullet("VCF writing [Uncompressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(V.size()) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;
	case OFILE_VCFC: vrb.bullet("VCF writing [Compressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(V.size()) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;
	case OFILE_BCFC: vrb.bullet("BCF writing [Compressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(V.size()) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;
	}

	vrb.bullet("Validating output and creating index");
	//create index using htslib (csi, using default bcftools option 14)
	if (!bcf_index_build3(fname.c_str(), NULL, 14, io_threads)) vrb.bullet("Index successfully created");
	else vrb.warning("Problem building the index for the output file. This can indicate a problem during the creation of the file. Try to build the index using tabix/bcftools.");
}

void genotype_writer::update_header_from_fai(bcf_hdr_t * hdr, const std::string fai_fname) const
{
    faidx_t *fai = fai_load3(fai_fname.c_str(),fai_fname.c_str(),NULL,FAI_FASTA);
    if ( !fai ) vrb.error("Could not parse " + fai_fname);

    // add any new contig lines
    int i, n = faidx_nseq(fai);
    for (i=0; i<n; i++)
    	bcf_hdr_append(hdr, std::string("##contig=<ID="+ std::string(faidx_iseq(fai,i)) + ",length=" + std::to_string(faidx_seq_len(fai,faidx_iseq(fai,i))) + ">").c_str());

    fai_destroy(fai);
}

#ifdef __BGEN__
void genotype_writer::writeGenotypesBgen(const std::string fname, OutputFormat oformat, OutputCompression ocompr, const int n_bits_bgen, const int n_main, const int n_threads) const
{
	// Init
	tac.clock();
	unsigned int file_type = 0;
	if (oformat == OutputFormat::BGEN && ocompr == OutputCompression::NONE) { file_type = OFILE_BGENU; }
	else if (oformat == OutputFormat::BGEN  && ocompr == OutputCompression::ZSTD) { file_type = OFILE_BGENZ; }
	else { file_type = OFILE_BGENG; }

	size_t n_sites_unbuf = 0;
	const std::size_t nsites = V.vec_pos.size();
	for (int l = 0 ; l < nsites ; l ++) if ((V.vec_pos[l]->bp >= V.output_start) && (V.vec_pos[l]->bp <= V.output_stop)) n_sites_unbuf++;

	std::vector < int > ptr_gps = std::vector < int > (G.vecG.size(), 0);		// Pointers to iterate over sparse GPs
	genfile::bgen::Context context;
	std::ios_base::openmode openmode = std::ostream::out;
	if (ocompr != OutputCompression::NONE) openmode |= std::ostream::binary;
	std::ofstream ofile(fname, openmode);
	initialiseBGEN(context, ocompr, n_sites_unbuf);
	initialiseStream(context,ofile);

	//Add records
	float prog_step = 1.0/n_sites_unbuf;
	float prog_bar = 0.0;
	for (int l = 0 ; l < nsites ; l ++) {
		if ((V.vec_pos[l]->bp < V.output_start) || (V.vec_pos[l]->bp > V.output_stop)) continue;
		std::vector< genfile::byte_t > buffer ;
		std::vector< genfile::byte_t > buffer2 ;
		const variant* curr_variant = V.vec_pos[l];
		genfile::byte_t* end =  genfile::bgen::write_snp_identifying_data(
				&buffer,
				context,
				V.chrid + ":" + stb.str(curr_variant->bp) + "_" + curr_variant->ref + "_" + curr_variant->alt,
				curr_variant->id,
				V.chrid,
				curr_variant->bp,
				2, [&curr_variant]( std::size_t i ) { if( i == 0 ) { return curr_variant->ref; } else { return curr_variant->alt ; }}
		);

		ofile.write( reinterpret_cast< char* >( &buffer[0] ), end - &buffer[0] ) ;

		// Store individual data
		genfile::bgen::GenotypeDataBlockWriter writer( &buffer, &buffer2, context, n_bits_bgen);
		writer.initialise(G.vecG.size(), 2 ) ; //nsamples, nalleles

		for (int i = 0 ; i < G.vecG.size() ; i++)
		{
			// Initialialize output data in case of Ref/Ref genotype
			float gp0 = 1.0f, gp1 = 0.0f, gp2 = 0.0f;

			// Genotype is NOT 100% certain Ref/Ref
			if ((ptr_gps[i]<G.vecG[i]->stored_data.size()) && (G.vecG[i]->stored_data[ptr_gps[i]].getIdx()==l))
			{
				gp0 = G.vecG[i]->stored_data[ptr_gps[i]].gp0;
				gp1 = G.vecG[i]->stored_data[ptr_gps[i]].gp1;
				if (G.vecG[i]->ploidy > 1) gp2 = G.vecG[i]->stored_data[ptr_gps[i]].getGp2();
				ptr_gps[i] ++;
			}
			writer.set_sample(i) ;
			writer.set_number_of_entries( G.vecG[i]->ploidy, G.vecG[i]->ploidy+1, genfile::ePerUnorderedGenotype, genfile::eProbability ) ; //ploidy, ngenotypes
			writer.set_value( 0, gp0);
			writer.set_value( 1, gp1);
			if (G.vecG[i]->ploidy > 1) writer.set_value( 2, gp2);
		}
		writer.finalise() ;
		ofile.write( reinterpret_cast< char const* >( writer.repr().first ), writer.repr().second - writer.repr().first ) ;
		//Write record
		prog_bar+=prog_step;
		vrb.progress("  * BGEN writing", prog_bar);
	}
	ofile.close();
	switch (file_type) {
	case OFILE_VCFU: vrb.bullet("VCF writing [Uncompressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(V.size()) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;

		case OFILE_BGENU: vrb.bullet("BGEN writing completed. [Uncompressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(n_sites_unbuf) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;
		case OFILE_BGENG: vrb.bullet("BGEN writing completed. [ZLIB compressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(n_sites_unbuf) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;
		case OFILE_BGENZ: vrb.bullet("BGEN writing completed. [ZSTD compressed / N=" + stb.str(G.vecG.size()) + " / L=" + stb.str(n_sites_unbuf) + "] (" + stb.str(tac.rel_time()*0.001, 2) + "s)"); break;
	}
}

void genotype_writer::initialiseBGEN(genfile::bgen::Context& context,OutputCompression ocompr, const size_t n_sites_unbuf) const
{
	context.number_of_variants = n_sites_unbuf;
	context.number_of_samples = G.vecG.size();

	//change the values of this line to change layout and compression method
	genfile::bgen::Compression compression;
	switch (ocompr)
	{
		case OutputCompression::NONE :
			compression = genfile::bgen::Compression::e_NoCompression;
			break;
		case OutputCompression::ZLIB :
			compression = genfile::bgen::Compression::e_ZlibCompression;
			break;
		case OutputCompression::ZSTD :
			compression = genfile::bgen::Compression::e_ZstdCompression;
			break;
	}
	context.flags = genfile::bgen::e_Layout2 | compression;
};

void genotype_writer::initialiseStream(genfile::bgen::Context& context,std::ostream& oStream) const
{
	context.flags |= genfile::bgen::e_SampleIdentifiers;
	set_sample_names_impl(context,oStream);
};

void genotype_writer::set_sample_names_impl(genfile::bgen::Context& context,std::ostream& oStream) const
{
	std::vector<std::string> sample_names(G.vecG.size());
	for (int i = 0 ; i < G.vecG.size() ; i ++) sample_names[i] = G.vecG[i]->name;

	uint32_t offset = context.header_size() ;
	update_offset_and_header_block(context,oStream, offset) ;
	if( context.flags && genfile::bgen::e_SampleIdentifiers ) {
		offset += genfile::bgen::write_sample_identifier_block(
			oStream,
			context,
			sample_names
		) ;
	}
	update_offset_and_header_block(context,oStream, offset) ;
	oStream.seekp( offset+4, std::ios_base::beg ) ;

};

void genotype_writer::update_offset_and_header_block(genfile::bgen::Context& context,std::ostream& oStream, uint32_t offset) const
{
	oStream.seekp( 0, std::ios_base::beg ) ;
	if( !oStream.bad() ) {
		genfile::bgen::write_offset( oStream, offset ) ;
		genfile::bgen::write_header_block(
				oStream,
				context
		) ;
	}
}
#endif
