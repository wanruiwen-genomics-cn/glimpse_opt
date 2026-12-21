<p align="center">
  <a href="https://odelaneau.github.io/GLIMPSE/">
    <img height="150" src="docs/assets/images/branding/glimpse_logo_400x171.png">
  </a>
  <h1 align="center">GLIMPSE2</h1>
  <p align="center">Phasing and imputation of low-coverage whole-genome sequencing data, designed for reference panels with hundreds of thousands of samples.</p>
</p>

[![GitHub Releases](https://img.shields.io/github/v/release/odelaneau/GLIMPSE?label=release)](https://github.com/odelaneau/GLIMPSE/releases)
[![Release date](https://img.shields.io/github/release-date/odelaneau/GLIMPSE?label=released)](https://github.com/odelaneau/GLIMPSE/releases)
[![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg?style=flat-square)](http://bioconda.github.io/recipes/glimpse-bio/README.html)
[![Anaconda-Server Badge](https://anaconda.org/bioconda/glimpse-bio/badges/downloads.svg)](https://anaconda.org/bioconda/glimpse-bio)
[![Docker hub](https://img.shields.io/docker/pulls/simrub/glimpse)](https://hub.docker.com/r/simrub/glimpse/)
[![GitHub license](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/odelaneau/GLIMPSE/blob/master/LICENSE)

**[Website](https://odelaneau.github.io/GLIMPSE/)** · **[Install](https://odelaneau.github.io/GLIMPSE/install/)** · **[Tutorial](https://odelaneau.github.io/GLIMPSE/tutorial/getting-started/)** · **[Documentation](https://odelaneau.github.io/GLIMPSE/tools/)** · **[Changelog](https://odelaneau.github.io/GLIMPSE/changelog/)** · **[性能优化报告](bench/GLIMPSE2_Optimization_Report.md)**

---

### Optimization Fork (`glimpse_opt`)

本仓库是基于官方 **GLIMPSE2 v2.1.0**（基线提交 `98da8f8`）的性能优化版本，命令行接口与输入输出格式完全兼容官方原版，并保留完整上游提交历史便于对比 `git diff 98da8f8..HEAD`。

- **性能与精度报告**：[`bench/GLIMPSE2_Optimization_Report.md`](bench/GLIMPSE2_Optimization_Report.md)（基准汇总见 [`bench/benchmark_summary.tsv`](bench/benchmark_summary.tsv)）
- **实测亮点**（双路 x86_64，48 物理核，376 GB 内存，同输入同默认参数对比官方静态发布版）：
  - **端到端提速**：2.7× – 11.9×（常规 4 Mb 窗口 4.2× – 4.5×，16.3 万真实人群队列 6.56×，全染色体 `chr1` 切分 11.85×）
  - **峰值内存下降**：常规场景降低 32% – 38%，50 万模拟样本全量场景降低 93.2%（24.0 GB → 1.62 GB）
  - **确定性与一致性**：`chunk` / `split_reference` / `ligate` 输出逐字节一致，`phase` 多线程结果跨线程 100% 可复现，留出验证精度与原版等价

---

### What is GLIMPSE2?

GLIMPSE2 phases and imputes genotypes from low-coverage whole-genome sequencing, using a reference panel of phased haplotypes. It builds on the [GLIMPSE model](https://www.nature.com/articles/s41588-020-00756-0), with an emphasis on rare variants and on reference panels with hundreds of thousands of samples.

- **Input:** low-coverage BAM/CRAM files or genotype likelihoods, and a phased reference panel.
- **Output:** phased and imputed genotypes for every sample.
- **Scale:** the chromosome is cut into chunks that are processed independently, so the one expensive step, `phase`, runs on all of them in parallel.

### How it works

`chunk` → `split_reference` (optional, once per panel) → `phase` (for each chunk, in parallel) → `ligate`

1. **`GLIMPSE2_chunk`** cuts the chromosome into chunks.
2. **`GLIMPSE2_split_reference`** converts the reference panel to the binary format. This step is optional: `phase` also reads a VCF/BCF panel directly, but the binary format gives major speedups on large panels. It is done once per panel and reused for any sample.
3. **`GLIMPSE2_phase`** imputes and phases your samples, once per chunk.
4. **`GLIMPSE2_ligate`** joins the imputed chunks into a chromosome.

Two more tools: **`GLIMPSE2_concordance`** measures imputation accuracy against high-coverage genomes, and **`GLIMPSE2_inspect`** summarises a binary reference panel.

Tutorials, documentation and installation instructions are on the [website](https://odelaneau.github.io/GLIMPSE/). The release history is in the [changelog](https://odelaneau.github.io/GLIMPSE/changelog/).

### GLIMPSE1 or GLIMPSE2?

For most applications, use GLIMPSE2. It is faster, handles much larger reference panels, and is the version we maintain.

[GLIMPSE1](https://odelaneau.github.io/GLIMPSE/glimpse1/index.html) has not been updated for a while, and we would not recommend it in general. It is only worth a look for its joint model, which helps with many samples at higher coverage (above 0.5x) and small reference panels, and which GLIMPSE2 does not have: GLIMPSE2 imputes from a reference panel only. The code is on the [GLIMPSE1 branch](https://github.com/odelaneau/GLIMPSE/tree/glimpse1).

### Related software

- [SHAPEIT5](https://odelaneau.github.io/shapeit5/) phases large sequencing cohorts, with a focus on rare variants. Use it to build the phased reference panel that GLIMPSE2 imputes from.
- [IMPUTE5](https://jmarchini.org/software/) imputes SNP array data against large reference panels.

### Building from source（编译与使用）

#### 1. 环境与硬件要求

- **操作系统 / 架构**：目前仅支持 **Linux `x86_64`**。
- **CPU 指令集（重要）**：
  - `phase/makefile` 在 `x86_64` 下默认启用 `-mavx512f -mavx512dq -mavx512bw -mavx512vl`（`obj/conditioning_set.o` 另启用 `-mbmi2`，已移除未使用的 `-mgfni`）。
  - `AVX-512 BF16`（`-mavx512bf16`）默认根据构建机 `/proc/cpuinfo` 的 `avx512_bf16` 自动检测，也可用 `USE_BF16=0` / `USE_BF16=1` 显式覆盖；关闭时自动回退到标量 round-to-nearest-even 实现，可兼容 **Intel Skylake-SP / Cascade Lake / Ice Lake-SP** 等不含 BF16 的 AVX-512 服务器。
  - `split_reference/makefile` 对 `obj/ref_genotype_reader.o` 启用 `-mavx2 -mbmi2`。
  - 当前代码**不包含运行时 CPUID 动态分发**，构建产物需在支持对应指令集的 CPU 上运行（否则会触发 `SIGILL`）；在不支持 AVX-512 的机器上仍无法直接运行 `phase`。
- **编译器**：支持 C++17 即可；启用 `USE_BF16=1` 时需支持 `-mavx512bf16`（建议 GCC ≥ 10；已验证环境为 GCC 11.4 + Intel Xeon Gold 6442Y）。
- **系统依赖（Debian / Ubuntu）**：

```bash
sudo apt install -y build-essential pkg-config \
  libboost-iostreams-dev libboost-program-options-dev libboost-serialization-dev \
  libhts-dev libdeflate-dev libbz2-dev liblzma-dev \
  libcurl4-openssl-dev libssl-dev zlib1g-dev
```

> 注：`Dockerfile` 注释提示 HTSlib 1.22 / 1.23 可能导致 `GLIMPSE2_concordance` 崩溃；本仓库优化验证使用自编译 HTSlib 1.24。

#### 2. 克隆与编译

```bash
git clone https://github.com/wanruiwen-genomics-cn/glimpse_opt.git
cd glimpse_opt
make system -j"$(nproc)"
```

编译注意点：
- **必须使用 `make system`**，不要直接执行 `make`（`common.mk` 默认目标 `all: desktop` 硬编码了上游作者路径 `/home/srubinac/git`）。
- 仓库已内置 `third_party/simde/simde/x86/{avx2,fma}.h` 占位头，**无需**执行 `git submodule update --init`。
- 若 HTSlib 安装在自定义目录，可通过 `pkg-config` 指定：
  ```bash
  PKG_CONFIG_PATH=/path/to/htslib-install/lib/pkgconfig make system -j"$(nproc)"
  ```
- 按子目录单独编译示例：
  ```bash
  make -C phase system -j"$(nproc)"
  ```
- 若在支持 BF16 的构建机上为 Skylake-SP / Cascade Lake / Ice Lake-SP 等无 BF16 的 AVX-512 服务器交叉打包，可显式关闭 BF16（切换参数前先 `clean`）：
  ```bash
  make -C phase clean && make system USE_BF16=0 -j"$(nproc)"
  ```

编译产物位于各子目录 `bin/` 下：
- `chunk/bin/GLIMPSE2_chunk`
- `split_reference/bin/GLIMPSE2_split_reference`
- `phase/bin/GLIMPSE2_phase`
- `ligate/bin/GLIMPSE2_ligate`
- `concordance/bin/GLIMPSE2_concordance`
- `inspect/bin/GLIMPSE2_inspect`

可选安装到 `PATH`：

```bash
mkdir -p ~/.local/bin
cp */bin/GLIMPSE2_* ~/.local/bin/
```

#### 3. 快速使用（4 步标准流程）

仓库自带遗传图谱（`maps/genetic_maps.b38/`、`maps/genetic_maps.b37/`）和示例脚本（`tutorial/step3_script_chunk.sh` ~ `tutorial/step6_script_ligate.sh`）：

```bash
# 1) 切分染色体区域（以 chr22 为例）
chunk/bin/GLIMPSE2_chunk \
  --input reference_sites.vcf.gz \
  --region chr22 \
  --map maps/genetic_maps.b38/chr22.b38.gmap.gz \
  --sequential \
  --output chunks.chr22.txt \
  --threads 8

# 2) 拆分参考面板为二进制 .bin（每个参考面板只需执行一次）
split_reference/bin/GLIMPSE2_split_reference \
  --reference reference_panel.bcf \
  --map maps/genetic_maps.b38/chr22.b38.gmap.gz \
  --input-region "${IRG}" \
  --output-region "${ORG}" \
  --output ref_split/panel \
  --threads 8

# 3) 对每个 chunk 进行定相与插补（支持 --bam-file / --bam-list / --input-gl）
phase/bin/GLIMPSE2_phase \
  --bam-file sample.bam \
  --reference "ref_split/panel_${CHR}_${START}_${END}.bin" \
  --output "imputed_${CHR}_${START}_${END}.bcf" \
  --threads 16

# 4) 按顺序拼接各 chunk
ls -1v imputed_*.bcf > list.chr22.txt
ligate/bin/GLIMPSE2_ligate \
  --input list.chr22.txt \
  --output chr22_ligated.bcf \
  --threads 8
```

#### 4. 已知限制

- **暂不支持 `aarch64` / macOS Apple Silicon 开箱编译**：`third_party/simde/simde/x86/{avx2,fma}.h` 当前仅包含 x86 `#include <immintrin.h>` 占位实现，且 `split_reference/makefile` 无条件启用 `-mavx2 -mbmi2`。
- **无非 AVX-512 编译开关**：虽然已支持 `USE_BF16=0` 兼容不含 BF16 的 AVX-512 CPU，但目前 `phase/makefile` 仍依赖 `AVX-512 F/DQ/BW/VL` 与 `BMI2`（`conditioning_set.cpp` 直接调用 `_pext_u64`），尚无纯 AVX2 / 标量回退开关。
- **上游 `Dockerfile`**：`Dockerfile` 与 `docker-build.sh` 保留自官方 GLIMPSE 2.1.0，尚未针对本仓库的 AVX-512BF16 / GFNI 编译要求调整；如需运行官方原版镜像，可使用 `docker pull simrub/glimpse:2.1.0`。

### Citation

If you use GLIMPSE2, please cite:

> Rubinacci S, Hofmeister RJ, Sousa da Mota B, Delaneau O. **Imputation of low-coverage sequencing data from 150,119 UK Biobank genomes.** *Nature Genetics* 55, 1088-1090 (2023). [doi:10.1038/s41588-023-01438-3](https://doi.org/10.1038/s41588-023-01438-3)

and the original method:

> Rubinacci S, Ribeiro DM, Hofmeister RJ, Delaneau O. **Efficient phasing and imputation of low-coverage sequencing data using large reference panels.** *Nature Genetics* 53, 120-126 (2021). [doi:10.1038/s41588-020-00756-0](https://doi.org/10.1038/s41588-020-00756-0)

### Acknowledgements

GLIMPSE is developed and maintained by Simone Rubinacci (University of Helsinki) and Olivier Delaneau (Regeneron).

We thank Tim Fennell and Fulcrum Genomics for the performance, memory, build and Docker work in 2.1, and Chris Kachulis and Michael Gatzen (Broad Institute) for improving cloud-computing support (checkpointing and retries) and bug fixes.

### License

GLIMPSE is available under the MIT license. For more information please see the [LICENSE](LICENSE).
