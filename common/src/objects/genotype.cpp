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

#include <objects/genotype.h>

genotype::genotype(const std::string _name, const int _index, const int _n_variants, const int _ploidy, const int _hapid) :
		name(_name),
		index(_index),
		n_variants(_n_variants),
		ploidy(_ploidy),
		hapid(_hapid),
		stored_cnt(0),
		gl_mode(0),
		gl_codec(nullptr)
{
}

genotype::~genotype() {
	free();
}

void genotype::free() {
	GL.clear();
	GL_esc.clear();
	gl_mode = 0;
	gl_codec = nullptr;
	stored_data.clear();
	H0.clear();
	H1.clear();
}

void genotype::allocate() {
	GL = std::vector < unsigned char > ((ploidy+1) * n_variants, (unsigned char) 0);
	GL_esc.clear();
	gl_mode = 0;
	gl_codec = nullptr;
	flat = std::vector < bool > (n_variants, true);
	H0 = std::vector < bool > (n_variants, false);
	if (ploidy > 1) H1 = std::vector < bool > (n_variants, false);
}

void genotype::allocate_no_gl() {
	GL.clear();
	GL_esc.clear();
	gl_mode = 0;
	gl_codec = nullptr;
	flat = std::vector < bool > (n_variants, true);
	H0 = std::vector < bool > (n_variants, false);
	if (ploidy > 1) H1 = std::vector < bool > (n_variants, false);
}

void genotype::compactGL(const GLCodec * codec) {
	if (gl_mode != 0 || GL.empty()) return;
	const int ploidyP1 = ploidy + 1;
	const unsigned char * __restrict__ gl = GL.data();

	// Count non-flat sites once so exact-sized buffers allocate with zero slack
	size_t n_nf = 0;
	for (int l = 0; l < n_variants; ++l) if (!flat[l]) ++n_nf;
	if (n_nf == 0) {
		std::vector<unsigned char>().swap(GL);
		std::vector<unsigned char>().swap(GL_esc);
		gl_mode = 1;
		return;
	}

	if (ploidy == 2 && codec && codec->n_entries > 0) {
		size_t n_esc = 0;
		for (int l = 0; l < n_variants; ++l) {
			if (!flat[l]) {
				const unsigned char * g = gl + (size_t)3 * l;
				if (codec->encode(g[0], g[1], g[2]) == 255u) ++n_esc;
			}
		}
		if (n_nf + n_esc * 3 < n_nf * 3) {
			std::vector<unsigned char> codes;
			codes.reserve(n_nf);
			std::vector<unsigned char> esc;
			if (n_esc) esc.reserve(n_esc * 3);
			for (int l = 0; l < n_variants; ++l) {
				if (!flat[l]) {
					const unsigned char * g = gl + (size_t)3 * l;
					const uint8_t c = codec->encode(g[0], g[1], g[2]);
					codes.push_back(c);
					if (c == 255u) {
						esc.push_back(g[0]);
						esc.push_back(g[1]);
						esc.push_back(g[2]);
					}
				}
			}
			GL.swap(codes);
			GL_esc.swap(esc);
			gl_codec = codec;
			gl_mode = 2;
			return;
		}
	}

	// Fallback: exact raw non-flat byte compaction (haploid or high-depth BAM)
	std::vector<unsigned char> raw;
	raw.reserve(n_nf * ploidyP1);
	for (int l = 0; l < n_variants; ++l) {
		if (!flat[l]) {
			const unsigned char * g = gl + (size_t)ploidyP1 * l;
			for (int k = 0; k < ploidyP1; ++k) raw.push_back(g[k]);
		}
	}
	GL.swap(raw);
	std::vector<unsigned char>().swap(GL_esc);
	gl_mode = 1;
}

void genotype::initHaplotypeLikelihoods(std::vector < float > & HL, const float min_gl) {
	std::array<float,3> tmp = {0.0f, 0.0f, 0.0f};
	float sum;
	const int ploidyP1 = ploidy+1;
	const unsigned char * __restrict__ gl = GL.data();
	const unsigned char * __restrict__ gl_esc = GL_esc.data();
	size_t gptr = 0, eptr = 0;

	for (int l = 0 ; l < n_variants ; l ++) {
		if (!flat[l]) {
			const unsigned char * g;
			if (gl_mode == 2) {
				const uint8_t c = gl[gptr++];
				if (__builtin_expect(c < 255u, 1)) g = gl_codec->tbl[c];
				else { g = gl_esc + eptr; eptr += 3; }
			} else if (gl_mode == 1) {
				g = gl + gptr;
				gptr += ploidyP1;
			} else {
				g = gl + (size_t)ploidyP1 * l;
			}
			tmp[0]=unphred[g[0]];
			tmp[1]=unphred[g[1]];
			tmp[2]=ploidy > 1? unphred[g[2]] : 0.0f;

			sum = tmp[0] + tmp[1] + tmp[2];
			tmp[0] /= sum;
			tmp[1] /= sum;
			tmp[2] /= sum;

			//for ploidy==1 this is it
			HL[2*l+0] = tmp[0];
			HL[2*l+1] = tmp[1];

			//if ploidy ==2 we need to consider tmp[2]
			if (ploidy > 1)
			{
				HL[2*l+0] += 0.5 * tmp[1];
				HL[2*l+1] = 0.5 * tmp[1] + tmp[2];
			}
		}
		else
		{
			HL[2*l+0] = .5;
			HL[2*l+1] = .5;
		}
		if (HL[2*l+0] < min_gl) {HL[2*l+0]=min_gl; HL[2*l+1]=1.0f-min_gl;}
		if (HL[2*l+1] < min_gl) {HL[2*l+0]=1.0f-min_gl; HL[2*l+1]=min_gl;}
	}
}

//Assumes diploid
void genotype::makeHaplotypeLikelihoods(std::vector < float > & HL, const bool first,const float min_gl) const {
	const unsigned char * __restrict__ gl = GL.data();
	const unsigned char * __restrict__ gl_esc = GL_esc.data();
	float * __restrict__ hl = HL.data();
	const float one_minus_min = 1.0f - min_gl;
	size_t gptr = 0, eptr = 0;
	if (gl_mode == 2) {
		const GLCodec * codec = gl_codec;
		for (int l = 0 ; l < n_variants ; l ++) {
			if (!flat[l]) {
				const uint8_t c = gl[gptr++];
				const unsigned char * g;
				if (__builtin_expect(c < 255u, 1)) g = codec->tbl[c];
				else { g = gl_esc + eptr; eptr += 3; }
				const int condAllele = first ? (int)H1[l] : (int)H0[l];
				const float a = unphred[g[condAllele]];
				const float b = unphred[g[condAllele + 1]];
				const float inv = 1.0f / (a + b);
				float h0 = a * inv;
				float h1 = b * inv;
				if (h0 < min_gl) { h0 = min_gl; h1 = one_minus_min; }
				else if (h1 < min_gl) { h0 = one_minus_min; h1 = min_gl; }
				hl[2 * l + 0] = h0;
				hl[2 * l + 1] = h1;
			}
		}
		return;
	}
	for (int l = 0 ; l < n_variants ; l ++) {
		if (!flat[l]) {
			const unsigned char * g = (gl_mode == 1) ? (gl + gptr) : (gl + (size_t)3 * l);
			gptr += 3;
			const int condAllele = first ? (int)H1[l] : (int)H0[l];
			const float a = unphred[g[condAllele]];
			const float b = unphred[g[condAllele + 1]];
			const float inv = 1.0f / (a + b);
			float h0 = a * inv;
			float h1 = b * inv;
			if (h0 < min_gl) { h0 = min_gl; h1 = one_minus_min; }
			else if (h1 < min_gl) { h0 = one_minus_min; h1 = min_gl; }
			hl[2 * l + 0] = h0;
			hl[2 * l + 1] = h1;
		}
	}
}

void genotype::sampleHaplotypeH0(const std::vector < float > & HP0, fast_local_rng * local_rng) {
	if (local_rng) {
		for (int l = 0 ; l < n_variants ; l ++) H0[l] = (local_rng->getFloat() > HP0[2*l]);
	} else {
		for (int l = 0 ; l < n_variants ; l ++) H0[l] = (rng.getFloat() > HP0[2*l]);
	}
}

//Assumes diploid, HP1 exists.
void genotype::sampleHaplotypeH1(const std::vector < float > & HP1, fast_local_rng * local_rng) {
	if (local_rng) {
		for (int l = 0 ; l < n_variants ; l ++) H1[l] = (local_rng->getFloat() > HP1[2*l]);
	} else {
		for (int l = 0 ; l < n_variants ; l ++) H1[l] = (rng.getFloat() > HP1[2*l]);
	}
}

void genotype::storeGenotypePosteriorsAndHaplotypes(const std::vector < float > & HP0)
{
	//haploid case — P10: reusable thread_local flag/scratch + exact reserve (zero 2x vector waste)
	thread_local std::vector < uint8_t > tl_flag;
	thread_local std::vector < inferred_genotype > tl_new;
	if ((int)tl_flag.size() < n_variants) tl_flag.assign(n_variants, 0);
	uint8_t * __restrict__ flag = tl_flag.data();
	tl_new.clear();

	const size_t old_sz = stored_data.size();
	// Push already variants at which storage already occured in previous iterations
	for (size_t e = 0 ; e < old_sz ; e ++) {
		const int var_idx = stored_data[e].getIdx();
		float p0 = HP0[2*var_idx+0];
		float p1 = HP0[2*var_idx+1];

		float sc = 1.0f/(p0+p1);
		// Store GP
		stored_data[e].gp0 += p0*sc;
		stored_data[e].gp1 += p1*sc;
		// Store HS
		stored_data[e].setHds(false);
		//Flag variant as already stored GP/HS
		flag[var_idx] = 1;
	}
	// Collect variants that have never been pushed in previous iterations
	for (int l = 0 ; l < n_variants ; l ++) {
		if (!flag[l]) {
			float p0 = HP0[2*l+0];
			float p1 = HP0[2*l+1];
			float sc = 1.0f/(p0+p1);

			// Trigger storage
			if (p0*sc < 0.99999f) {
				tl_new.emplace_back(l, p0*sc + stored_cnt*1.0f, p1*sc, false);
			}
		}
	}
	for (size_t e = 0 ; e < old_sz ; e ++) flag[stored_data[e].getIdx()] = 0;
	if (!tl_new.empty()) {
		const size_t needed = old_sz + tl_new.size();
		if (needed > stored_data.capacity()) {
			const size_t cap = stored_data.capacity();
			const size_t target = (cap == 0)
				? (needed + (needed >> 2) + 16)
				: std::max(needed, cap + (cap >> 2) + 32);
			stored_data.reserve(target);
		}
		stored_data.insert(stored_data.end(), tl_new.begin(), tl_new.end());
	}
	stored_cnt ++;
}

void genotype::storeGenotypePosteriorsAndHaplotypes(const std::vector < float > & HP0, const std::vector < float > & HP1) {
	//diploid case — P10: reusable thread_local flag/scratch + exact reserve (zero 2x vector waste)
	thread_local std::vector < uint8_t > tl_flag;
	thread_local std::vector < inferred_genotype > tl_new;
	if ((int)tl_flag.size() < n_variants) tl_flag.assign(n_variants, 0);
	uint8_t * __restrict__ flag = tl_flag.data();
	tl_new.clear();

	const size_t old_sz = stored_data.size();
	// Push already variants at which storage already occured in previous iterations
	for (size_t e = 0 ; e < old_sz ; e ++)
	{
		const int var_idx = stored_data[e].getIdx();
		float p0 = std::clamp(HP0[2*var_idx+0] * HP1[2*var_idx+0],0.0f,1.0f);
		float p1 = std::clamp(HP0[2*var_idx+0] * HP1[2*var_idx+1] + HP0[2*var_idx+1] * HP1[2*var_idx+0],0.0f,1.0f);
		float p2 = std::clamp(HP0[2*var_idx+1] * HP1[2*var_idx+1],0.0f,1.0f);
		// Store GP
		stored_data[e].gp0 += p0/(p0+p1+p2);
		stored_data[e].gp1 += p1/(p0+p1+p2);
		// Store HS
		stored_data[e].setHds(HP0[2*var_idx+1] < HP1[2*var_idx+1]);
		//Flag variant as already stored GP/HS
		flag[var_idx] = 1;
	}
	// Collect variants that have never been pushed in previous iterations
	for (int l = 0 ; l < n_variants ; l ++) {
		if (!flag[l])
		{
			float p0 = std::clamp(HP0[2*l+0] * HP1[2*l+0],0.0f,1.0f);
			float p1 = std::clamp(HP0[2*l+0] * HP1[2*l+1] + HP0[2*l+1] * HP1[2*l+0],0.0f,1.0f);
			float p2 = std::clamp(HP0[2*l+1] * HP1[2*l+1],0.0f,1.0f);

			// Trigger storage
			if (p0/(p0+p1+p2) < 0.99999f) {
				tl_new.emplace_back(l, p0/(p0+p1+p2) + stored_cnt*1.0f, p1/(p0+p1+p2), HP0[2*l+1] < HP1[2*l+1]);
			}
		}
	}
	for (size_t e = 0 ; e < old_sz ; e ++) flag[stored_data[e].getIdx()] = 0;
	if (!tl_new.empty()) {
		const size_t needed = old_sz + tl_new.size();
		if (needed > stored_data.capacity()) {
			const size_t cap = stored_data.capacity();
			const size_t target = (cap == 0)
				? (needed + (needed >> 2) + 16)
				: std::max(needed, cap + (cap >> 2) + 32);
			stored_data.reserve(target);
		}
		stored_data.insert(stored_data.end(), tl_new.begin(), tl_new.end());
	}
	stored_cnt ++;
}

void genotype::sortAndNormAndInferGenotype() {
	//float scale = 1.0f / stored_cnt;

	// Sorting by variant index
	sort(stored_data.begin(), stored_data.end());

	// Normalizing
	for (int e = 0 ; e < stored_data.size() ; e ++) {
		stored_data[e].gp0 /= stored_cnt;
		stored_data[e].gp1 /= stored_cnt;
	}

	// Infer most likely genotypes
	for (int l = 0, e = 0 ; l < n_variants ; ++l) {
		if ((e==stored_data.size()) || (stored_data[e].getIdx()>l)) {		// No storage happened there => GP=(1.0,0.0,0.0)
			H0[l] = false;
			if (ploidy > 1) H1[l] = false;
		} else {
			// Storage happened there => GP !=(1.0, 0.0,0.0)
			if (ploidy > 1)
			{
				switch (stored_data[e].infer())
				{
					case 0: 	H0[l] = false; H1[l] = false; break;
					case 1: 	H0[l] = false; H1[l] = true;  break;
					case 2:		H0[l] = true;  H1[l] = true;  break;
					default: 	H0[l] = false; H1[l] = false; break;
				}
			}
			else H0[l] = stored_data[e].infer_haploid();
			e++;
		}
	}
}
