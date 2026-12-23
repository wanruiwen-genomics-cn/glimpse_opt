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

#include <io/genotype_writer.h>
#include <cstdlib>
#ifdef __GLIBC__
#include <malloc.h>
#endif

static void free_bitmatrix(bitmatrix & bm) {
	if (bm.bytes) {
		std::free(bm.bytes);
		bm.bytes = nullptr;
	}
	bm.n_bytes = 0;
	bm.n_rows = 0;
	bm.n_cols = 0;
}

template <typename Vec>
static inline void release_vec(Vec & v) {
	Vec().swap(v);
}

void caller::write_files_and_finalise() {
	vrb.title("Finalization:");

	// P10 stage isolation: release all compute-only state before genotype_writer allocates output buffers.
	// writeGenotypes() / writeGenotypesBgen() only read G.vecG[i]->{name,ploidy,stored_data},
	// H.{fploidy,max_ploidy,n_tar_haps}, and V.{chrid,vec_pos}.
	{
		const int n_ind = (int)G.vecG.size();
		const int n_pbwt = (int)H.pbwt_states.size();
		const int n_pbwt16 = (int)H.pbwt_states16.size();
		const int n_work = std::max(1, pool_nthreads);
		run_parallel([&](int tid) {
			const int i_beg = (int)((long long)tid * n_ind / n_work);
			const int i_end = (int)((long long)(tid + 1) * n_ind / n_work);
			for (int i = i_beg; i < i_end; ++i) {
				genotype * gi = G.vecG[i];
				release_vec(gi->GL);
				release_vec(gi->GL_esc);
				release_vec(gi->flat);
				release_vec(gi->H0);
				release_vec(gi->H1);
			}
			if (n_pbwt == n_ind) {
				for (int i = i_beg; i < i_end; ++i) release_vec(H.pbwt_states[i]);
			}
			if (n_pbwt16 == n_ind) {
				for (int i = i_beg; i < i_end; ++i) release_vec(H.pbwt_states16[i]);
			}
		});
		for (auto * p : HMM) delete p;
		HMM.clear();
		for (auto * p : DMM) delete p;
		DMM.clear();
		for (auto * p : COND) delete p;
		COND.clear();
		release_vec(HP0);
		release_vec(HP1);
		release_vec(HLC);
		free_bitmatrix(H.HvarRef);
		free_bitmatrix(H.HvarTar);
		release_vec(H.HvarRefT);
		release_vec(H.ShapRef);
		release_vec(H.SvarRef);
		release_vec(H.ShapTar);
		release_vec(H.SvarTar);
		release_vec(H.SindTarGL);
		release_vec(H.Ypacked);
		release_vec(H.A_small_idx);
		release_vec(H.pbwt_states);
		release_vec(H.pbwt_states16);
		release_vec(H.pbwt_array_A);
		release_vec(H.pbwt_array_B);
		release_vec(H.pbwt_array_A16);
		release_vec(H.pbwt_array_B16);
		release_vec(H.pbwt_col_bits);
		release_vec(H.pbwt_col_prefix);
		release_vec(H.pbwt_small_A);
		release_vec(H.pbwt_small_B);
		release_vec(H.pbwt_small_V);
		release_vec(H.pbwt_index);
		release_vec(H.pbwt_small_index);
		release_vec(H.f_k);
		release_vec(H.g_k);
		release_vec(H.f_k_small);
		release_vec(H.g_k_small);
		release_vec(H.last_reset);
		release_vec(H.last_rare);
		release_vec(H.tar_hap);
		release_vec(H.pbwt_stored);
		release_vec(H.pbwt_grp);
		release_vec(H.init_states_flat);
		release_vec(H.init_states_off);
		release_vec(H.list_states);
	}

	//step0: multi-threading
	shutdown_thread_pool();
	if (options["threads"].as < int > () > 1) pthread_mutex_destroy(&mutex_workers);
#ifdef __GLIBC__
	malloc_trim(0);
#endif

	std::string out_file = options["output"].as < std::string > ();
	//step1: writing best guess haplotypes in VCF/BCF file
	if (output_fmt != OutputFormat::BGEN)
		genotype_writer(H, G, V, *this).writeGenotypes(options["output"].as < std::string > (), output_fmt, output_compr, 0, options["main"].as < int > (), options["threads"].as < int > (), options.count("contigs-fai")?options["contigs-fai"].as <std::string> () : "", options["compression-level"].as < int > ());
	else
	{
		#ifdef __BGEN__
			genotype_writer(H, G, V, *this).writeGenotypesBgen(options["output"].as < std::string > (), output_fmt, output_compr, bgen_bits, options["main"].as < int > (), options["threads"].as < int > ());
		#else
			//should have already thrown an error at the beginning. But ok let's not waste computation in the we arrive here
			vrb.warning("Output in bgen format but the program seems to not support BGEN output. Switching to BCF (extension .bcf will added to output file)");
			genotype_writer(H, G, V, *this).writeGenotypes(options["output"].as < std::string > () + ".bcf", OutputFormat::BCF, OutputCompression::ZLIB, 0, options["main"].as < int > (), options["threads"].as < int > (),options.count("contigs-fai")?options["contigs-fai"].as <std::string> () : "", options["compression-level"].as < int > ());
			out_file += ".bcf";
		#endif
	}
	vrb.print("");
	vrb.bullet("Output file [" + out_file + "]");

	//step2: Measure overall running time
	vrb.bullet("Total running time [" + stb.str(tac.abs_time_display()) + "] (" + stb.str(tac.abs_time()) + "s)");
}
