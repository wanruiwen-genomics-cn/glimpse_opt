include ../common.mk

# P9 compile isolation: select ISA tier for vectorized hot kernel TUs
#   USE_AVX512=0              -> AVX2 + FMA + BMI2 (x86-64-v3: Haswell / Zen 1+)
#   USE_AVX512=1 USE_BF16=0   -> AVX-512F/DQ/BW/VL + BMI2 (Skylake / Cascade / Ice Lake)
#   USE_AVX512=1 USE_BF16=1   -> AVX-512 + BF16 + BMI2 (Sapphire Rapids / Zen 4+)
ifeq ($(shell uname -m),x86_64)
USE_AVX512 ?= 1
ifeq ($(USE_AVX512),1)
USE_BF16 ?= $(shell grep -qw avx512_bf16 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
AVX512_BF16_FLAG := $(if $(filter 1,$(USE_BF16)),-mavx512bf16,)
obj/imputation_hmm.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl $(AVX512_BF16_FLAG)
obj/phasing_hmm.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl $(AVX512_BF16_FLAG)
obj/conditioning_set.o: CXXFLAG += -mavx512f -mavx512dq -mavx512bw -mavx512vl -mbmi2
obj/haplotype_set.o: CXXFLAG += -mavx512f -mavx512bw -mavx512vl
else
obj/conditioning_set.o: CXXFLAG += -mbmi2
endif
endif

