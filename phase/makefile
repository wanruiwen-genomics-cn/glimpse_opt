include ../common.mk

# P9 compile isolation: enable AVX-512 / BMI2 only for vectorized hot kernel TUs
# Auto-detect AVX-512 BF16 (override with USE_BF16=0 for Skylake/Cascade/Ice Lake or USE_BF16=1).
ifeq ($(shell uname -m),x86_64)
USE_BF16 ?= $(shell grep -qw avx512_bf16 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
AVX512_BF16_FLAG := $(if $(filter 1,$(USE_BF16)),-mavx512bf16,)
obj/imputation_hmm.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl $(AVX512_BF16_FLAG)
obj/phasing_hmm.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl $(AVX512_BF16_FLAG)
obj/conditioning_set.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl -mbmi2
obj/haplotype_set.o: CXXFLAG += -mavx512f -mavx512bw -mavx512vl
endif

