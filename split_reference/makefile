include ../common.mk

# P9 compile isolation: enable AVX2 + BMI2 only for the VCF GT parsing hot kernel.
obj/ref_genotype_reader.o: src/io/ref_genotype_reader.cpp $(HFILE)
	$(CXX) $(CXXFLAG) -mavx2 -mbmi2 -c $< -o $@ -Isrc -I$(HTSLIB_INC) -I$(BOOST_INC)
