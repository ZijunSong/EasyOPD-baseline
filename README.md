# EasyOPD OPSD 10-Methods Unified Reproduction Suite

基于 [EasyOPD](https://github.com/lds-ustc/EasyOPD) 在统一 setting 下复现 10 个近期 OPSD / Skill-Internalization 方法。

> 更多文档见 [docs/index.md](docs/index.md)。

## 方法列表

| Registry | 论文 | arXiv |
|---|---|---|
| `opsd` | Self-Distilled Reasoner | 2601.18734 |
| `opcd` | On-Policy Context Distillation | 2602.12275 |
| `sdpo` | RL via Self-Distillation | 2601.20802 |
| `skill_sd` | Skill-SD | 2604.10674 |
| `ophsd` | On-Policy Harness Self-Distillation | 2605.08741 |
| `ps_opsd` | Problem-Solving Structure OPSD | 2608.01589 |
| `u_opsd` | OPSD without Supervision | 2608.06296 |
| `sds` | Adaptive Supervised Anchoring | 2608.07935 |
| `sr_opsd` | Self-Referenced OPSD | 2608.09745 |
| `skald` | Distill Skills into Weights | 2608.09826 |

**Baseline（不参与 10 方法对比训练）**

| Registry | 说明 |
|---|---|
| `top_16` | 未训练的 Qwen3-4B-Base，每题采样 16 次，报告 avg@16（OPSD 论文评测协议） |

---

## 1. 环境配置

### 1.1 一键安装（推荐）

```bash
cd EasyOPD-baseline
bash scripts/install_easyopd_env.sh
```

安装脚本会创建 conda 环境（默认 `OpenAgentRL-sj`），安装 PyTorch、vLLM、flash-attn 等依赖。若环境已存在，使用 `--force` 重建。

若本机已有可用的 conda 环境（含 PyTorch），可跳过完整安装，仅设置路径：

```bash
source scripts/opsd_suite/setup_env.sh
```

### 1.2 手动配置

```bash
export EASYOPD_ROOT="$(pwd)"
export PYTHONPATH="${EASYOPD_ROOT}:${PYTHONPATH}"
```

验证安装：

```bash
python scripts/opsd_suite/run.py --list-methods
python scripts/run_easyopd.py --list-methods
```

---

## 2. 数据准备

```bash
# 下载/生成训练数据（HF 不可用时自动 fallback 到 synthetic）
python scripts/opsd_suite/prepare_data.py \
  --dataset Ashkchamp/Openthoughts_math_filtered_30K \
  --train-size 10000 \
  --seed 42

# 污染检测，生成 train_clean.parquet
python scripts/opsd_suite/check_contamination.py \
  --train data/opsd_suite/train_raw.parquet

# 离线构建 privileged signals
python scripts/opsd_suite/build_privileged_signals.py \
  --types context_card,problem_space_card,skill_card \
  --input data/opsd_suite/train_clean.parquet \
  --output data/opsd_suite/train_with_pi.parquet
```

---

## 3. Smoke Test

```bash
bash scripts/opsd_suite/smoke_all.sh
```

10/10 方法通过条件：loss 非 NaN、student 有梯度、无 exception。

---

## 4. 单方法训练

```bash
# Screen profile（Qwen3-4B-Base，默认）
python scripts/opsd_suite/run.py --method opsd --profile screen --seed 42

# Smoke profile（Qwen3-0.6B-Base，5 steps）
python scripts/opsd_suite/run.py --method skald --profile smoke --seed 42

# 覆盖超参
python scripts/opsd_suite/run.py --method sr_opsd --profile screen --seed 42 \
  training.lr=1e-6 rollout.group_size=8
```

### 可修改参数

| 参数 | 位置 | 说明 |
|---|---|---|
| `PROFILE` | `run_all.sh` 环境变量 | `smoke` / `debug` / `screen` / `full` |
| `SEEDS` | `run_all.sh` 环境变量 | 逗号分隔，默认 `42,43,44` |
| `BASELINES` | `run_all.sh` 环境变量 | 评测基线，默认 `top_16` |
| `METHODS` | `run_all.sh` 环境变量 | OPSD 方法列表 |
| `--method` | CLI | 单方法名称 |
| `--seed` | CLI | 随机种子 |
| `--profile` | CLI | 训练规模 profile |
| `model.name_or_path` | YAML override | 基座模型 |
| `training.total_training_steps` | YAML override | 训练步数 |
| `rollout.group_size` | YAML override | on-policy group 大小 |
| `sr_opsd.lambda_mix` | method YAML | SR-OPSD 插值系数 |
| `skald.initial_tilt` | method YAML | SKALD tilt 退火 |

配置文件目录：`easyopd/config/opsd_suite/`

---

## 5. 一键运行全部 Baseline

默认运行 **baseline top_16 + 10 个方法 × 3 个 seed（42, 43, 44）**：

```bash
bash scripts/opsd_suite/run_all.sh
```

常用变体：

```bash
# 仅 smoke
PROFILE=smoke SEEDS=42 bash scripts/opsd_suite/run_all.sh

# 仅部分方法
METHODS=opsd,skald,sr_opsd bash scripts/opsd_suite/run_all.sh

# 单 seed screen
SEEDS=42 bash scripts/opsd_suite/run_all.sh
```

---

## 6. 评测与结果聚合

```bash
python scripts/opsd_suite/eval.py --method opsd --seed 42
python scripts/opsd_suite/aggregate_results.py --root outputs/opsd_suite --seeds 42,43,44
```

---

## 7. 单元测试

```bash
pytest -q tests/opsd_suite
```

---

## 8. 统一 Setting 复现结果

**Setting**：Qwen3-4B-Base · 10K prompts (seed=42 split) · 统一 rollout/eval · seeds 42/43/44 均值

**Benchmark**：AIME24 · AIME25 · HMMT25 · MATH-500 · AMC23 · pass@1 (%)

**状态**：全部待测（尚无正式 benchmark 评测结果）

| method | AIME24 | AIME25 | HMMT25 | MATH500 | AMC23 | macro_avg | avg_tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| top_16 (baseline) | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| opsd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| opcd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| sdpo | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| skill_sd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| ophsd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| ps_opsd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| u_opsd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| sds | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| sr_opsd | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |
| skald | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

> 烟测（`smoke_all.sh`）仅验证 pipeline，不产生上表数值。正式结果需在 GPU 上跑完 `PROFILE=screen bash scripts/opsd_suite/run_all.sh` 后，由 checkpoint 评测 + `aggregate_results.py` 更新。

---

## 9. 仓库结构

```
README.md                   # 本页：OPSD suite 快速上手
docs/
  index.md                  # 文档总索引
  opsd_suite.md             # OPSD suite 详细说明
  opsd_10methods_reproduction.md  # 实现规范
  scape/ acceptance/ audits/ contracts/  # 架构、验收、审计文档
easyopd/methods/
  self_distill_common/      # 共享抽象
  opsd/ opcd/ sdpo/ ...     # 10 方法 + top_16 baseline
easyopd/config/opsd_suite/  # 每方法 YAML
scripts/opsd_suite/         # 数据、训练、评测脚本
tests/opsd_suite/           # 单元测试
```

---

## 10. 引用

- EasyOPD: https://arxiv.org/abs/2607.11012
- 各方法论文见上表 arXiv 链接
