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

#ifndef _GENOTYPE_H
#define _GENOTYPE_H

#include <utils/otools.h>
#include <utils/checksum_utils.h>
#include "boost/serialization/serialization.hpp"

#define _SET32(n,i)	((n) |= 1U << (i))
#define _CLR32(n,i)	((n) &= ~(1U << (i)));
#define _GET32(n,i)	(((n) >> (i)) & 1U);

// P5b: 12 bytes per sparse genotype (down from 16 B with padding); exact FP32 gp0/gp1 (0-diff)
struct inferred_genotype {
	float gp0, gp1;
	uint32_t idx_hds; // bits [31:1] = variant idx (up to 2^31-1 sites), bit [0] = hds

	inferred_genotype() : gp0(0), gp1(0), idx_hds(0)
	{
	}

	inferred_genotype(const int _idx, const float _gp0, const float _gp1, const bool _hds)
		: gp0(_gp0), gp1(_gp1), idx_hds(((uint32_t)_idx << 1) | (uint32_t)(_hds ? 1u : 0u)) {
	}

	inline int32_t getIdx() const { return (int32_t)(idx_hds >> 1); }
	inline bool getHds() const { return (idx_hds & 1u) != 0u; }
	inline void setHds(const bool h) { idx_hds = (idx_hds & ~1u) | (uint32_t)(h ? 1u : 0u); }

	bool operator<(const inferred_genotype & g) const {
		return getIdx() < g.getIdx();
	}

	int infer() const {
		const float gp2 = 1.0f - gp1 - gp0;
		if (gp0 > gp1 && gp0 > gp2) return 0;
		if (gp1 > gp0 && gp1 > gp2) return 1;
		if (gp2 > gp0 && gp2 > gp1) return 2;
		return 0;
	}

	float getGp2() const {
		return std::clamp(1.0f - gp1 - gp0, 0.0f, 1.0f);
	}

	bool infer_haploid() const {
		return gp1 > gp0;
	}

	template<class Archive>
	void serialize(Archive & ar, const unsigned int version)
	{
		if (Archive::is_saving::value) {
			bool h = getHds();
			int32_t id = getIdx();
			ar & gp0;
			ar & gp1;
			ar & h;
			ar & id;
		} else {
			bool h = false;
			int32_t id = 0;
			ar & gp0;
			ar & gp1;
			ar & h;
			ar & id;
			idx_hds = ((uint32_t)id << 1) | (uint32_t)(h ? 1u : 0u);
		}
	}
};
static_assert(sizeof(inferred_genotype) == 12, "inferred_genotype should be packed to 12 bytes");


// P5b/P10: lossless 1-byte dictionary + exact escape codec for non-flat diploid (GL0,GL1,GL2) triples.
// Fits 100% in L1d (~9 KB shared read-only across all samples); reduces 1.0x GL RAM by ~79%.
struct GLCodec {
	unsigned char tbl[255][3];
	uint16_t lut[4096];
	int n_entries;

	GLCodec() : n_entries(0) {
		std::fill_n(lut, 4096, (uint16_t)0xFFFFu);
	}

	static inline uint32_t hash3(const unsigned char g0, const unsigned char g1, const unsigned char g2) {
		const uint32_t k = (uint32_t)g0 | ((uint32_t)g1 << 8) | ((uint32_t)g2 << 16);
		return (k * 2654435761u) >> 20;
	}

	inline uint8_t encode(const unsigned char g0, const unsigned char g1, const unsigned char g2) const {
		uint32_t s = hash3(g0, g1, g2) & 4095u;
		for (;;) {
			const uint16_t idx = lut[s];
			if (idx == 0xFFFFu) return 255u;
			const unsigned char * e = tbl[idx];
			if (e[0] == g0 && e[1] == g1 && e[2] == g2) return (uint8_t)idx;
			s = (s + 1u) & 4095u;
		}
	}
};

class genotype {
public:
	// INTERNAL DATA
	const std::string name;
	const int index;					// Index in containers
	const int n_variants;			// Number of variants	(to iterate over Variants)
	const int ploidy;				//ploidy can be 1,2 (2 is default)
	const int hapid;
	int stored_cnt;
	uint8_t gl_mode;				// 0=dense raw, 1=compact non-flat raw, 2=compact non-flat 1B dict + escape
	const GLCodec * gl_codec;

	std::vector < unsigned char > GL;		// Original Genotype Likelihoods (compacted after STAGE_INIT)
	std::vector < unsigned char > GL_esc;	// Exact 3-byte fallback triples when gl_mode==2 and code==255
	std::vector <bool> flat;

	// Sparse storage for GPs and HSs
	std::vector < inferred_genotype > stored_data;

	// This should be removed as it is already stored in haplotype_set
	std::vector < bool > H0;					// First haplotype
	std::vector < bool > H1;					// Second haplotype


	//CORE METHODS
	genotype(const std::string _name, const int _index, const int _n_variants, const int _ploidy, const int _hapid);
	~genotype();
	void allocate();
	void allocate_no_gl();
	void compactGL(const GLCodec * codec = nullptr);
	void free();

	//PROB METHODS
	void initHaplotypeLikelihoods(std::vector < float > &,const float min_gl);
	void sampleHaplotypeH0(const std::vector < float > &, fast_local_rng * local_rng = nullptr);
	void sampleHaplotypeH1(const std::vector < float > &, fast_local_rng * local_rng = nullptr);
	void makeHaplotypeLikelihoods(std::vector < float > &, bool,const float min_gl) const;
	void storeGenotypePosteriorsAndHaplotypes(const std::vector < float > &);
	void storeGenotypePosteriorsAndHaplotypes(const std::vector < float > &, const std::vector < float > &);
	void sortAndNormAndInferGenotype();

	template<class Archive>
	void serialize_checkpoint_data(Archive &ar)
	{
		ar & stored_cnt;
		ar & stored_data;
		ar & H0;
		ar & H1;
	}

	void update_checksum(checksum &crc) const
	{
		crc.process_data(name);
		crc.process_data(index);
		crc.process_data(n_variants);
		crc.process_data(ploidy);
		crc.process_data(hapid);
		if (gl_mode == 0) {
			crc.process_data(GL);
		} else {
			// Reconstruct exact dense (ploidy+1)*n_variants byte stream on the fly so checkpoint
			// checksums are 100% identical across 1T / MT and upstream GLIMPSE2.
			const int ploidyP1 = ploidy + 1;
			unsigned char buf[4096];
			size_t bpos = 0, gptr = 0, eptr = 0;
			const unsigned char * gl = GL.data();
			const unsigned char * esc = GL_esc.data();
			for (int l = 0; l < n_variants; ++l) {
				if (bpos + (size_t)ploidyP1 > sizeof(buf)) {
					crc.process_data(buf, (unsigned int)bpos);
					bpos = 0;
				}
				if (flat[l]) {
					for (int k = 0; k < ploidyP1; ++k) buf[bpos++] = 0;
				} else if (gl_mode == 2) {
					const uint8_t c = gl[gptr++];
					const unsigned char * g = (c < 255u) ? gl_codec->tbl[c] : (esc + eptr);
					if (c == 255u) eptr += 3;
					buf[bpos++] = g[0];
					buf[bpos++] = g[1];
					buf[bpos++] = g[2];
				} else {
					for (int k = 0; k < ploidyP1; ++k) buf[bpos++] = gl[gptr++];
				}
			}
			if (bpos > 0) crc.process_data(buf, (unsigned int)bpos);
		}
		crc.process_data(flat);
	}
};

#endif
