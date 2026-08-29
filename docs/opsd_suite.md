# OPSD Suite 详细文档

参见 [opsd_10methods_reproduction.md](opsd_10methods_reproduction.md) 获取完整实现规范。

## 快速命令

```bash
bash scripts/install_easyopd_env.sh
source scripts/opsd_suite/setup_env.sh

python scripts/opsd_suite/prepare_data.py --train-size 10000 --seed 42
python scripts/opsd_suite/check_contamination.py
python scripts/opsd_suite/build_privileged_signals.py

bash scripts/opsd_suite/smoke_all.sh
python scripts/opsd_suite/run.py --method opsd --profile screen --seed 42
bash scripts/opsd_suite/run_method.sh --method opsd --model_name Qwen/Qwen3-4B-Instruct-2507
bash scripts/opsd_suite/run_all.sh --profile screen --seed 42
python scripts/opsd_suite/summarize_method.py --method opsd --model_name Qwen/Qwen3-4B-Instruct-2507
python scripts/opsd_suite/aggregate_results.py --root outputs/opsd_suite
```

## 方法公式实现位置

| Method | Core loss | Prompt builder |
|---|---|---|
| opsd | `easyopd/methods/self_distill_common/distill_losses.py::forward_kl` | `prompt_builders.py` |
| opcd | `distill_losses.py::reverse_kl` | `prompt_builders.py` |
| sdpo | `distill_losses.py::generalized_jsd` | EasyOPD `sdpo/core.py` |
| skill_sd | `distill_losses.py::importance_weighted_reverse_kl` | `skill_sd/core.py` |
| ophsd | `ophsd/core.py` | `prompt_builders.py` |
| ps_opsd | `forward_kl` | `prompt_builders.py` |
| u_opsd | `u_opsd/core.py` + `rollout_groups.py` | `prompt_builders.py` |
| sds | `sds/core.py` | `prompt_builders.py` |
| sr_opsd | `sr_opsd/core.py` + `renyi_projection_loss` | `prompt_builders.py` |
| skald | `skald/core.py` + `tilted_distillation_loss` | `prompt_builders.py` |
