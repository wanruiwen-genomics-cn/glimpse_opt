include ../common.mk

# P9 compile isolation: enable AVX-512 / BMI2 only for vectorized hot kernel TUs
ifeq ($(shell uname -m),x86_64)
obj/imputation_hmm.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512bf16
obj/phasing_hmm.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512bf16
obj/conditioning_set.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl -mbmi2 -mgfni
obj/haplotype_set.o: CXXFLAG += -mavx512f -mavx512bw -mavx512vl
endif

