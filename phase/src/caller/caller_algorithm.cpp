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

#include <caller/caller_header.h>
#include "boost/serialization/serialization.hpp"
#include <boost/archive/binary_oarchive.hpp>
#include <boost/archive/binary_iarchive.hpp>
#include <filesystem>
#ifdef __GLIBC__
#include <malloc.h>
#endif

const std::string stage_names[3] = {"Init", "Burn-in", "Main"};

void * phase_callback(void * ptr) {
	caller * S = static_cast< caller * >(ptr);
	int id_worker, id_job;
	float prog_step = 1.0/S->G.n_ind;
	const int n_ind = S->G.n_ind;
	pthread_mutex_lock(&S->mutex_workers);
	id_worker = S->i_workers ++;
	pthread_mutex_unlock(&S->mutex_workers);
	for(;;) {
		pthread_mutex_lock(&S->mutex_workers);
		id_job = S->i_jobs ++;
		if (id_job <= n_ind) vrb.progress("  * HMM imputation", id_job*prog_step);
		pthread_mutex_unlock(&S->mutex_workers);
		if (id_job < n_ind) S->phase_individual(id_worker, id_job);
		else pthread_exit(NULL);
	}
	return nullptr;
}

void caller::phase_individual(const int id_worker, const int id_job) {
	genotype * const g = G.vecG[id_job];
	const int ploidy = g->ploidy;
	const bool use_local_rng = (pool_nthreads > 1);
	fast_local_rng ind_rng;
	fast_local_rng * lrng = nullptr;
	if (use_local_rng) {
		const uint64_t key = ((uint64_t)rng.getSeed() << 32)
			^ ((uint64_t)(uint32_t)(current_stage * 1009 + current_iteration) << 16)
			^ (uint64_t)(uint32_t)id_job;
		ind_rng.seed(key);
		lrng = &ind_rng;
	}

	COND[id_worker]->select(id_job, current_stage, lrng);

	if (current_stage == STAGE_INIT) g->initHaplotypeLikelihoods(HLC[id_worker], min_gl);
	else
	{
		if (ploidy > 1) g->makeHaplotypeLikelihoods(HLC[id_worker], true, min_gl);
		else g->initHaplotypeLikelihoods(HLC[id_worker], min_gl);
	}
	HMM[id_worker]->computePosteriors(HLC[id_worker], g->flat, HP0[id_worker]);
	g->sampleHaplotypeH0(HP0[id_worker], lrng);
	if (ploidy > 1)
	{
		g->makeHaplotypeLikelihoods(HLC[id_worker], false, min_gl);
		HMM[id_worker]->computePosteriors(HLC[id_worker], g->flat, HP1[id_worker]);
		g->sampleHaplotypeH1(HP1[id_worker], lrng);
		DMM[id_worker]->rephaseHaplotypes(g->H0, g->H1, g->flat, lrng);
	}

	if (current_stage == STAGE_MAIN)
	{
		if (ploidy > 1) g->storeGenotypePosteriorsAndHaplotypes(HP0[id_worker], HP1[id_worker]);
		else g->storeGenotypePosteriorsAndHaplotypes(HP0[id_worker]);
	}

	if (!use_local_rng) {
		statH.push(COND[id_worker]->n_states*1.0);
		statC.push(COND[id_worker]->polymorphic_sites.size() * 100.0/COND[id_worker]->n_tot_sites);
	}
}

void caller::phase_iteration() {
	int n_thread = pool_nthreads;
	auto run_par = [this](const std::function<void(int)> & fn) { this->run_parallel(fn); };

	if (current_stage == STAGE_INIT) {
		vrb.title("Initializing iteration");

		H.initRareTarParallel(G, V, run_par, n_thread);
		// P5b/P10: build shared top-255 lossless GL dictionary & compress only if any sample is still dense (gl_mode==0)
		bool need_gl_compact = false;
		for (int i = 0; i < G.n_ind; ++i) {
			if (G.vecG[i]->gl_mode == 0 && !G.vecG[i]->GL.empty()) { need_gl_compact = true; break; }
		}
		if (need_gl_compact) {
			if (H.max_ploidy > 1 && G.n_ind > 0) {
				std::unordered_map<uint32_t, uint64_t> freq;
				const int n_samp = std::min(G.n_ind, 64);
				for (int s = 0; s < n_samp; ++s) {
					const int i = (int)((long long)s * G.n_ind / n_samp);
					const genotype * gi = G.vecG[i];
					if (gi->ploidy != 2 || gi->gl_mode != 0 || gi->GL.empty()) continue;
					const unsigned char * gl = gi->GL.data();
					for (int l = 0; l < gi->n_variants; ++l) {
						if (!gi->flat[l]) {
							const unsigned char * g = gl + (size_t)3 * l;
							const uint32_t k = (uint32_t)g[0] | ((uint32_t)g[1] << 8) | ((uint32_t)g[2] << 16);
							++freq[k];
						}
					}
				}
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
			}
			run_par([&](int tid) {
				const int n_ind = G.n_ind;
				const int i_beg = (int)((long long)tid * n_ind / n_thread);
				const int i_end = (int)((long long)(tid + 1) * n_ind / n_thread);
				const GLCodec * codec = (G.gl_codec.n_entries > 0) ? &G.gl_codec : nullptr;
				for (int i = i_beg; i < i_end; ++i) G.vecG[i]->compactGL(codec);
			});
#ifdef __GLIBC__
			malloc_trim(0);
#endif
		}
		if (n_thread <= 1) {
			H.performSelection_RARE_INIT_GL(V);
		} else if (H.Kinit == 0) {
			vrb.bullet("No init selection (Kinit=0)");
		}
	} else {
		vrb.title(stb.str(stage_names[current_stage]) + " iteration [" + stb.str(current_iteration+1) + "/" + stb.str(iterations_per_stage[current_stage]) + "]");
		H.updateHaplotypesParallel(G, run_par, n_thread);
		H.transposeRareTar();
		H.matchHapsFromCompressedPBWTSmallParallel(V, current_stage == STAGE_MAIN, run_par, n_thread);
	}
	//SvarRef is only read to build the sparse PBWT and by the initial state selection.
	//When n_thread > 1, initial state selection runs on-the-fly during STAGE_INIT HMM, so keep SvarRef until after STAGE_INIT.
	if ((current_stage != STAGE_INIT || n_thread <= 1) && !H.SvarRef.empty()) {
		H.SvarRef.clear();
		H.SvarRef.shrink_to_fit();
#ifdef __GLIBC__
		malloc_trim(0);
#endif
	}

	tac.clock();
	i_workers = 0; i_jobs = 0;
	statH.clear();
	statC.clear();

	float prog_step = 1.0/G.n_ind;
	float prog_bar = 0.0;

	if (n_thread > 1) {
		std::atomic<int> next_job(0);
		std::vector<double> local_H_sum(n_thread, 0.0), local_C_sum(n_thread, 0.0);
		std::vector<int> local_cnt(n_thread, 0);
		const int n_ind = G.n_ind;
		run_parallel([&](int id_worker) {
			double h_sum = 0.0, c_sum = 0.0;
			int cnt = 0;
			for (;;) {
				const int id_job = next_job.fetch_add(1, std::memory_order_relaxed);
				if (id_job >= n_ind) break;
				phase_individual(id_worker, id_job);
				h_sum += COND[id_worker]->n_states * 1.0;
				c_sum += COND[id_worker]->polymorphic_sites.size() * 100.0 / COND[id_worker]->n_tot_sites;
				++cnt;
			}
			local_H_sum[id_worker] = h_sum;
			local_C_sum[id_worker] = c_sum;
			local_cnt[id_worker] = cnt;
		});
		for (int t = 0; t < n_thread; ++t) {
			if (local_cnt[t] > 0) {
				// Push per-worker mean weighted by count so overall statH.mean()/statC.mean() are exact
				statH.push(local_H_sum[t] / local_cnt[t]);
				statC.push(local_C_sum[t] / local_cnt[t]);
			}
		}
		// Recompute exact overall mean across all individuals
		double tot_h = 0.0, tot_c = 0.0;
		int tot_n = 0;
		for (int t = 0; t < n_thread; ++t) { tot_h += local_H_sum[t]; tot_c += local_C_sum[t]; tot_n += local_cnt[t]; }
		statH.clear(); statC.clear();
		if (tot_n > 0) { statH.push(tot_h / tot_n); statC.push(tot_c / tot_n); }
	} else for (int i = 0 ; i < G.n_ind ; i ++)
	{
		phase_individual(0, i);
		prog_bar+=prog_step;
		vrb.progress("  * HMM imputation", prog_bar);
	}
	vrb.bullet("HMM imputation [#states=" + stb.str(statH.mean(), 1) + " / %poly=" + stb.str(statC.mean(), 1) + "%] (" + stb.str(tac.rel_time()*1.0/1000, 2) + "s)");


	write_checkpoint();

	if (current_stage == STAGE_INIT) {
		H.init_states_flat.clear();
		H.init_states_flat.shrink_to_fit();
		H.init_states_off.clear();
		H.init_states_off.shrink_to_fit();
		H.SindTarGL.clear();
		H.SindTarGL.shrink_to_fit();
		if (!H.SvarRef.empty()) {
			H.SvarRef.clear();
			H.SvarRef.shrink_to_fit();
		}
#ifdef __GLIBC__
		malloc_trim(0);
#endif
	}
}

void caller::increment_iteration() {
	current_iteration++;
	while (current_iteration >= iterations_per_stage[current_stage] && current_stage<=STAGE_MAIN) {
		current_stage++;
		current_iteration = 0;
	}
}

void caller::write_checkpoint() {
	if (options.count("checkpoint-file-out")) {
		
		vrb.bullet("writing out checkpoint");
		std::string cp_filename = options["checkpoint-file-out"].as < std::string > ();
		std::string tmp_cp_filename = cp_filename + ".tmp";
		std::ofstream ofs(tmp_cp_filename, std::ios::binary | std::ios_base::out);
		boost::archive::binary_oarchive oa(ofs);
		tac.clock();
		oa << crc.get_value();
		oa << current_stage;
		oa << current_iteration;
		oa << iterations_per_stage[STAGE_BURN];
		oa << options["ne"].as<int>();
		oa << options["min-gl"].as<float>();
		oa << options["err-imp"].as<float>();
		oa << options["err-phase"].as<float>();
		oa << options["pbwt-depth"].as<int>();
		oa << options["pbwt-modulo-cm"].as<float>();
		oa << options["Kinit"].as<int>();
		oa << options["Kpbwt"].as<int>();

		// Serialize RNG state (for deterministic checkpointing)
		std::stringstream rng_state;
		rng_state << rng.getEngine();
		std::string rng_state_str = rng_state.str();
		oa << rng_state_str;

		G.serialize_checkpoint_data(oa);
		std::filesystem::rename(tmp_cp_filename.c_str(), cp_filename.c_str());
		vrb.bullet("checkpoint completed (" + stb.str(tac.rel_time(), 2) + "ms)");
	}
}

void caller::read_checkpoint_if_available() {
	if (options.count("checkpoint-file-in")) {
		vrb.bullet("reading checkpoint");
		std::string cp_filename = options["checkpoint-file-in"].as < std::string > ();
		std::ifstream ifs(cp_filename, std::ios::binary | std::ios_base::in);
		boost::archive::binary_iarchive ia(ifs);
		unsigned long long checkpoint_crc;
		ia >> checkpoint_crc;
		if (checkpoint_crc != crc.get_value()) {
			vrb.error("Input data checksum in checkpoint file does not match "
			"checksum of input data for this run.");
		}
		ia >> current_stage;
		ia >> current_iteration;
		int checkpoint_burnin_iterations;
		ia >> checkpoint_burnin_iterations;
		if (current_iteration >= iterations_per_stage[current_stage]) {
			std::stringstream err_str;
			err_str<<"Checkpoint file has already run "<<current_iteration + 1<<" iterations "
			"for stage"<<stage_names[current_stage]<<", and this run only calls for "<<iterations_per_stage[current_stage]<< 
			". This run must call for at least a many iterations as the checkpoint file already ran in order "
			"to use this checkpoint file.";
			vrb.error(err_str.str());
		}
		if (current_stage == STAGE_MAIN && checkpoint_burnin_iterations != iterations_per_stage[STAGE_BURN]) {
			std::stringstream err_str;
			err_str<<"Checkpoint file is in Main stage, and ran "<<checkpoint_burnin_iterations<<" burn-in iterations, while "
			"this run calls for "<<iterations_per_stage[STAGE_BURN]<<" burn-in iterations.  These values must be "
			"equal to use this checkpoint file.";
			vrb.error(err_str.str());
		}
		confirm_checkpoint_param<int>(ia, "ne");
		confirm_checkpoint_param<float>(ia, "min-gl");
		confirm_checkpoint_param<float>(ia, "err-imp");
		confirm_checkpoint_param<float>(ia, "err-phase");
		confirm_checkpoint_param<int>(ia, "pbwt-depth");
		confirm_checkpoint_param<float>(ia, "pbwt-modulo-cm");
		confirm_checkpoint_param<int>(ia, "Kinit");
		confirm_checkpoint_param<int>(ia, "Kpbwt");

		// Deserialize full RNG engine state (for deterministic checkpointing)
		std::string rng_state_str;
		ia >> rng_state_str;
		std::stringstream rng_state(rng_state_str);
		rng_state >> rng.getEngine();
		std::stringstream rng_state_verify;
		rng_state_verify << rng.getEngine();

		G.serialize_checkpoint_data(ia);
		vrb.bullet("checkpoint read");
	}
}

void caller::phase_loop() {
	//steup iteration counters
	current_stage = STAGE_INIT;
	current_iteration = -1; //increment will make current_iteration 0 if no checkpoint loaded

	read_checkpoint_if_available();

	increment_iteration();

	while (current_stage <= STAGE_MAIN) {
		phase_iteration();
		increment_iteration();
	}

	//Finalization (parallel across individuals, P4)
	const int n_ind = (int)G.vecG.size();
	if (pool_nthreads > 1 && n_ind >= 8) {
		std::atomic<int> next_ind(0);
		run_parallel([&](int) {
			for (;;) {
				const int i = next_ind.fetch_add(1, std::memory_order_relaxed);
				if (i >= n_ind) break;
				G.vecG[i]->sortAndNormAndInferGenotype();
			}
		});
	} else {
		for (int i = 0 ; i < n_ind ; i ++)
			G.vecG[i]->sortAndNormAndInferGenotype();
	}

	//vrb.bullet("done");
}

