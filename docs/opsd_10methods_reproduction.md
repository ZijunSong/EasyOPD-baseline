# EasyOPD：10 个近期 OPSD / Skill-Internalization 方法统一复现执行指令

> 目标：基于 EasyOPD，在**尽可能统一的模型、数据、rollout、评测和算力预算**下，实现并复现 10 个近期的 on-policy self-distillation（OPSD）及其改造方法。  
> 本任务追求的是 **controlled reimplementation / unified-setting reproduction**，不是逐篇论文完全复刻其原始 headline number。  
> 所有方法必须能够通过统一 CLI 启动训练、评测和结果聚合，不允许使用 mock、伪结果或只搭接口不实现核心算法。

---

## 0. 你的角色

你是负责完整实现和复现实验的 coding/research agent。请直接操作代码仓库，逐步完成实现、测试、smoke run 和正式运行入口。

必须遵守：

1. 不要只写伪代码。
2. 不要用 mock loss、mock rollout、固定假输出代替算法。
3. 不要为了方便而修改方法的核心定义。
4. 不要把 method-specific 分支硬编码进 verl 主训练循环；优先使用 EasyOPD 的 method registry / hook 机制。
5. 对论文中无法从摘要确定的公式、超参数或 gating 细节，必须先阅读论文 HTML/PDF/source 或官方代码，再实现。
6. 在实现核心公式的位置，用代码注释标明对应论文标题、arXiv ID、公式编号/章节。
7. 所有方法最终必须有：
   - 独立配置文件；
   - 可运行训练入口；
   - 可运行评测入口；
   - 单元测试；
   - smoke test；
   - 日志与结果文件；
   - README 中的复现命令。
8. 所有 student evaluation 时都必须是 **privileged-information free**：不能把 reference solution、skill card、plan、feedback、problem-space card 等 teacher-only 信息泄漏给 student。

---

# 1. 基础仓库

使用官方 EasyOPD：

- Paper: **EasyOPD: An Easy-to-use On-Policy Distillation Framework for Large Language Models**
- arXiv: https://arxiv.org/abs/2607.11012
- GitHub: https://github.com/lds-ustc/EasyOPD

先执行：

```bash
git clone https://github.com/lds-ustc/EasyOPD.git
cd EasyOPD

git checkout -b repro/opsd-10methods

bash scripts/install_easyopd_env.sh
export PYTHONPATH="$(pwd):${PYTHONPATH}"

python scripts/run_easyopd.py --list-methods
```

先阅读：

```text
README.md
easyopd/methods/
easyopd/config/
scripts/run_easyopd.py
experiments/
```

重点理解 EasyOPD 的：

- method registry；
- loss hook；
- rollout hook；
- reward hook；
- alignment hook；
- teacher-side computation / sidecar；
- 配置继承方式；
- trainer 与 method-specific logic 的解耦方式。

EasyOPD 当前已经包含 `opcd`、`sdpo` 等实现。**能复用就复用，不要无意义重写**；但必须把它们接入本文统一实验 suite，并核查是否与原论文一致。

---

# 2. 最终实现的 10 个方法

按以下 registry 名称实现。

| Registry name | 方法 / 论文 | arXiv | 核心变化 | 主要内化对象 | 实现难度 |
|---|---|---:|---|---|---|
| `opsd` | **Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models** | 2601.18734 | full solution privileged context + token-level self-distillation | 解题能力 / reasoning procedure | 低 |
| `opcd` | **On-Policy Context Distillation for Language Models** | 2602.12275 | context-conditioned teacher → question-only student | context / experience / prompt knowledge | 低-中 |
| `sdpo` | **Reinforcement Learning via Self-Distillation** | 2601.20802 | feedback-conditioned self-teacher | 从反馈修正行为的能力 | 中 |
| `skill_sd` | **Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents** | 2604.10674 | 将完成轨迹总结为动态 training-only skill，并蒸馏回 plain student | **trajectory skill / workflow → weights** | 中 |
| `ophsd` | **Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning** | 2605.08741 | harness-augmented teacher → plain student | plan/solve harness skill | 中 |
| `ps_opsd` | **Is More Privileged Information Better? From Solution Traces to Problem-Solving Structure in Self-Distilled Reasoning** | 2608.01589 | full trace → problem-space structure PI | 抽象 problem-solving structure | 低-中 |
| `u_opsd` | **On-Policy Self-Distillation without Any Supervision** | 2608.06296 | self-consistency 产生 pseudo privileged signal | 自举得到的 reasoning pattern | 中 |
| `sds` | **Adaptive Supervised Anchoring for On-Policy Self-Distillation** | 2608.07935 | distillation + adaptive canonical CE anchor | 稳定的目标解题能力 | 中 |
| `sr_opsd` | **SR-OPSD: Self-Referenced On-Policy Self-Distillation** | 2608.09745 | privileged teacher + reference policy 的 target interpolation / Rényi projection | 能力内化同时抑制 policy drift | 中 |
| `skald` | **Distill Skills into Weights, Not Prompts: Abstract Skills as Privileged Signals for On-Policy Self-Distillation** | 2608.09826 | answer-free abstract skill card + selective/tilted distillation | **显式 skill → weights** | 中 |

论文链接：

```text
https://arxiv.org/abs/2601.18734
https://arxiv.org/abs/2602.12275
https://arxiv.org/abs/2601.20802
https://arxiv.org/abs/2604.10674
https://arxiv.org/abs/2605.08741
https://arxiv.org/abs/2608.01589
https://arxiv.org/abs/2608.06296
https://arxiv.org/abs/2608.07935
https://arxiv.org/abs/2608.09745
https://arxiv.org/abs/2608.09826
```

其中 `opcd`、`ophsd`、`ps_opsd`、`skald` 是本 suite 中最重要的 **skill / context / procedure internalization** 主线；`opsd` 本身也可以视为 solution-conditioned capability internalization 的标准基线。

---

# 3. 不纳入核心 10 方法的方法

暂时不要把以下方法塞进核心 comparison：

- PACED
- SEED
- HINT-SD
- GATES
- ATESD

原因不是方法不重要，而是它们更依赖：

- 多轮 agent environment；
- AppWorld / Sokoban 等专用任务；
- trajectory-level environment state；
- learned controller；
- failure-span instrumentation；
- document-grounded asymmetric context。

这样会破坏“同一 single-turn reasoning setting 下比较 OPSD modification”的可控性。

如果核心 10 方法跑通后需要增加一个低成本、与 unified math setting 极其兼容的第 11 个方法，优先加：

> **PACED: Distillation and On-Policy Self-Distillation at the Frontier of Student Competence**  
> arXiv: https://arxiv.org/abs/2603.11178

PACED 只需要根据 student empirical pass rate 对 problem-level distillation loss 加权，几乎不引入新的环境或 teacher 结构，因此非常适合作为附加的“when to distill”轴。

---

# 4. 统一实验问题

整个项目要回答的不是：

> 谁最接近原论文数字？

而是：

> 当 student、数据、evaluation、rollout budget 和训练预算都尽量一致时，不同 OPSD 改造究竟通过什么 privileged signal、选择机制和 projection objective 带来增益？其中哪些方法真正能把外部 skill/context/harness 内化进参数？

将 10 个方法统一拆成三个轴：

## Axis A：Teacher 到底比 student 多看到什么？

- OPSD：完整 reference solution；
- OPCD：experience/context card；
- SDPO：feedback / successful peer information；
- OPHSD：harness-generated plan；
- Skill-SD：从自身完成轨迹总结出的动态 skill / workflow；
- PS-OPSD：problem-space structure；
- U-OPSD：self-consistency pseudo solution；
- SKALD：abstract skill card。

## Axis B：哪些 sample/token 值得蒸馏？

- Skill-SD：trajectory-derived skill usefulness / importance weighting；
- U-OPSD：self-consistency gate；
- SKALD：positive teacher-advantage / selective gate；
- SDS：alignment-dependent anchor weight。

## Axis C：student 如何逼近 teacher？

- OPSD：论文定义的 KL/JSD 类 objective；
- OPCD：reverse KL；
- SDS：distill + adaptive supervised anchor；
- SR-OPSD：reference-interpolated target + Rényi-family projection；
- SKALD：annealed exponentially tilted objective。

代码设计也必须围绕这三类组件拆分，而不是每个方法复制一整套 trainer。

---

# 5. 统一模型与实验规模

## 5.1 主模型

主实验统一使用：

```text
Qwen/Qwen3-4B-Instruct-2507
```

所有方法从完全相同的 initial checkpoint 启动。

原因：

- 足够体现 reasoning 学习；
- 相比 8B，做 10-method study 成本可控；
- 近期 OPSD 工作大量使用 Qwen3/Qwen 系模型；
- 同 tokenizer、自蒸馏逻辑最清晰。

## 5.2 Smoke model

为了快速检查 pipeline：

```text
Qwen/Qwen3-0.6B-Base
```

或者 EasyOPD 当前环境中可正常运行的最小 Qwen3 Base checkpoint。

Smoke run 只验证：

- rollout 能生成；
- teacher-side forward 能跑；
- loss 非 NaN；
- backward 有梯度；
- checkpoint 能保存；
- eval 能读取；
- result JSON 能生成。

Smoke 结果不能当论文实验结果。

## 5.3 Scale-up

统一 10-method screen 完成后，仅对 top-3 / top-4 方法再做：

```text
Qwen/Qwen3-8B-Base
```

不要一开始就 10 × 8B。

---

# 6. 统一训练数据

首选：

```text
Ashkchamp/Openthoughts_math_filtered_30K
```

用途：

- problem；
- reference reasoning/solution；
- final answer；
- 为 OPSD / PS-OPSD / SKALD 等构造 privileged signal。

## 6.1 两阶段实验预算

### Phase A：统一 10 方法 screening

从去重后的训练集固定抽取：

```text
10,000 prompts
seed = 42
```

所有 10 方法使用完全相同的 prompt IDs。

### Phase B：scale study

对 top 方法使用：

```text
full cleaned 30K
```

这样避免一上来做 10 个 30K-scale run。

---

# 7. 严格防止 evaluation contamination

在训练前实现：

```text
scripts/opsd_suite/prepare_data.py
scripts/opsd_suite/check_contamination.py
```

对训练 problem 与以下 eval 数据做：

1. exact normalized match；
2. whitespace/punctuation normalized match；
3. high-overlap fuzzy match；
4. 数学表达式标准化后的 near duplicate 检查。

发现疑似重复：

```text
直接从 train pool 删除。
```

必须输出：

```text
data/opsd_suite/contamination_report.json
data/opsd_suite/train_ids_10k.json
data/opsd_suite/train_clean.parquet
```

---

# 8. 统一数据 schema

预处理后的每条样本至少支持：

```json
{
  "id": "...",
  "problem": "...",
  "reference_solution": "...",
  "reference_answer": "...",
  "context_card": null,
  "problem_space_card": null,
  "skill_card": null,
  "metadata": {}
}
```

其中：

- `reference_solution`：仅 teacher-side / preprocessing 可见；
- `reference_answer`：reward verifier 可见；
- `context_card`：OPCD teacher-only；
- `problem_space_card`：PS-OPSD teacher-only；
- `skill_card`：SKALD teacher-only。

这些字段**绝不能进入普通 student prompt**。

---

# 9. Privileged-signal 预处理

实现：

```text
scripts/opsd_suite/build_privileged_signals.py
```

支持：

```bash
python scripts/opsd_suite/build_privileged_signals.py \
  --types context_card,problem_space_card,skill_card \
  --input data/opsd_suite/train_clean.parquet \
  --output data/opsd_suite/train_with_pi.parquet
```

## 9.1 固定 extractor

为了避免不同方法使用不同强度的额外大模型，统一使用一个 frozen extractor。

默认优先：

```text
同一个 Qwen3-4B-Instruct-2507 初始 checkpoint
```

如果 4B 无法稳定生成结构化 card，可允许统一使用一个固定的 Qwen3-8B-Instruct extractor，但：

- 三类 card 必须共享同一个 extractor；
- extractor checkpoint 必须记录；
- card 必须预先离线生成并缓存；
- 所有方法都只能使用预先定义的 PI 类型；
- 不允许某一个方法临时换更强模型。

---

# 10. Answer leakage filter

这是整个 suite 的硬性 requirement。

实现：

```text
easyopd/opsd_suite/pi_filters.py
```

至少检查：

- reference final answer 的 literal occurrence；
- normalized number occurrence；
- LaTeX normalized answer；
- boxed answer；
- choice label；
- 尾部结论句；
- 与 reference solution 最后若干句高度重合。

任何 `skill_card` / `problem_space_card` 若泄漏 final answer：

```text
reject -> regenerate -> reject after N retries -> mark unusable
```

训练时默认跳过 unusable PI。

同时写单元测试：

```text
tests/opsd_suite/test_no_answer_leakage.py
```

---

# 11. 推荐仓库结构

不要破坏 EasyOPD 原有结构。

增加：

```text
EasyOPD/
├── easyopd/
│   ├── methods/
│   │   ├── opsd/
│   │   ├── skill_sd/
│   │   ├── ophsd/
│   │   ├── ps_opsd/
│   │   ├── u_opsd/
│   │   ├── sds/
│   │   ├── sr_opsd/
│   │   ├── skald/
│   │   ├── opcd/              # reuse existing
│   │   ├── sdpo/              # reuse existing
│   │   └── self_distill_common/
│   │       ├── __init__.py
│   │       ├── types.py
│   │       ├── teacher.py
│   │       ├── prompt_builders.py
│   │       ├── distill_losses.py
│   │       ├── rollout_groups.py
│   │       ├── verifier.py
│   │       ├── pi.py
│   │       └── logging.py
│   ├── config/
│   │   └── opsd_suite/
│   │       ├── base.yaml
│   │       ├── opsd.yaml
│   │       ├── opcd.yaml
│   │       ├── sdpo.yaml
│   │       ├── skill_sd.yaml
│   │       ├── ophsd.yaml
│   │       ├── ps_opsd.yaml
│   │       ├── u_opsd.yaml
│   │       ├── sds.yaml
│   │       ├── sr_opsd.yaml
│   │       └── skald.yaml
├── scripts/
│   └── opsd_suite/
│       ├── prepare_data.py
│       ├── check_contamination.py
│       ├── build_privileged_signals.py
│       ├── run.py
│       ├── eval.py
│       ├── aggregate_results.py
│       ├── run_all.sh
│       └── smoke_all.sh
├── tests/
│   └── opsd_suite/
│       ├── test_registry.py
│       ├── test_student_prompt_is_clean.py
│       ├── test_teacher_context.py
│       ├── test_no_answer_leakage.py
│       ├── test_loss_finite.py
│       ├── test_skill_sd.py
│       ├── test_u_opsd.py
│       ├── test_sds.py
│       ├── test_sr_opsd.py
│       └── test_skald.py
└── docs/
    └── opsd_suite.md
```

---

# 12. Shared abstraction

在：

```text
easyopd/methods/self_distill_common/
```

定义统一抽象，避免 10 个方法复制代码。

建议至少包含：

```python
@dataclass
class PrivilegedSignal:
    kind: str
    text: str | None
    source: str
    metadata: dict

@dataclass
class RolloutGroupStats:
    answers: list[str]
    correctness: list[bool]
    pass_rate: float
    majority_answer: str | None
    confidence: float

@dataclass
class DistillBatch:
    student_input_ids: ...
    student_logprobs: ...
    teacher_logprobs: ...
    reference_logprobs: ... | None
    token_mask: ...
    sample_weight: ...
    metadata: dict
```

提供统一接口：

```python
build_student_prompt(sample)
build_teacher_context(sample, rollout, method_state)
prepare_teacher_logits(...)
compute_distill_loss(...)
compute_sample_weight(...)
should_distill(...)
```

必要时适配 EasyOPD 已有 hook signature，不要反向大改 EasyOPD trainer。

---

# 13. 统一 student rollout

除论文核心定义必须改变的部分外，默认：

```yaml
rollout:
  temperature: 0.7
  top_p: 0.95
  max_new_tokens: 2048
  group_size: 8
```

训练 student rollout 永远只看：

```text
problem
```

不能看 PI。

方法-specific teacher 可以看到 privileged context。

对于不需要 K=8 group 的方法，可以逻辑上只消费一个 rollout，但主实验要记录其实际 rollout / teacher compute 成本。

---

# 14. 统一 teacher policy 原则

默认 self-teacher 使用：

```text
frozen initial checkpoint
```

即：

```text
Qwen3-4B-Instruct-2507 initial policy
```

student 从同一个 checkpoint 初始化。

这样可以降低多个方法比较时因 teacher update 策略不同产生的 confounder。

但是：

- 如果方法定义本身要求 EMA teacher，例如 SDPO，则保留论文定义；
- 如果论文明确使用 online/current model teacher，必须实现该原始版本，并在 config 中记录；
- 不允许为了“统一”而抹掉方法核心机制。

所有 teacher parameters 默认：

```text
requires_grad = False
```

除非论文明确要求，否则 teacher 不参与 optimizer。

---

# 15. 方法 1：OPSD

Registry:

```text
opsd
```

论文：

> Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models  
> arXiv:2601.18734

## 核心逻辑

1. student 只根据 problem 生成 on-policy rollout `y_hat`；
2. teacher 与 student 是同源 policy；
3. teacher 在 scoring student rollout 时额外看到 reference solution；
4. 对相同 student-generated prefix 比较 student distribution 与 privileged teacher distribution；
5. 使用论文定义的 token-level distillation objective；
6. student update；
7. eval 时移除 reference solution。

结构：

```text
student:
P(. | x, y_hat_<t)

teacher:
P(. | x, reference_solution, y_hat_<t)
```

## 实现要求

创建：

```text
easyopd/methods/opsd/
```

至少：

```text
core.py
hooks.py
__init__.py
```

必须支持：

- fixed teacher；
- paper-compatible KL/JSD objective；
- top-k approximation；
- optional point-wise KL clipping（若官方实现使用）；
- completion mask；
- response token-only loss；
- privileged prompt template。

必须添加：

```yaml
method:
  name: opsd
  privileged_signal: reference_solution
  teacher_mode: frozen_initial
```

在正式实现前阅读官方 OPSD repo（若可访问）：

```text
https://github.com/siyan-zhao/OPSD
```

并将实际使用的 loss 公式与关键参数和论文/官方实现对齐。

---

# 16. 方法 2：OPCD

Registry:

```text
opcd
```

论文：

> On-Policy Context Distillation for Language Models  
> arXiv:2602.12275

EasyOPD 已经有 OPCD 实现，优先复用。

## 统一 setting 下的 operationalization

student：

```text
problem only
```

teacher：

```text
problem + context_card
```

`context_card` 应表达：

- 可迁移的策略；
- 经验；
- reasoning heuristic；
- failure-avoidance rule；

而不是：

- 当前问题 final answer；
- 当前问题完整 numerical derivation；
- reference solution 的直接复制。

## 核心 loss

按论文实现 reverse-KL / context distillation objective。

不要仅仅把 OPCD 变成“OPSD 换了 prompt”；保留其论文定义的 on-policy context-distillation 方式。

## 额外输出

记录：

```text
context_card_tokens
teacher_student_kl
student_correct
teacher_correct_if_sampled
```

---

# 17. 方法 3：SDPO

Registry:

```text
sdpo
```

论文：

> Reinforcement Learning via Self-Distillation  
> arXiv:2601.20802

EasyOPD 已有 `sdpo`，优先复用并审计。

## 核心逻辑

student 产生自己的 attempt。

teacher 是同源模型，但额外看到：

- rich feedback；或
- scalar-reward setting 下的 successful peer rollout / self-generated useful feedback。

teacher 为 student 的当前 on-policy attempt 提供 dense token-level learning signal。

## 统一 math setting

每个 problem rollout `K=8`。

如果 group 中存在 correct rollout：

- successful peer rollout 可以构成 teacher-side feedback/context；
- student attempt 仍然是 student 自己生成的 on-policy sequence。

如果全部失败：

- 严格按原论文 scalar-only fallback 实现；
- 不要擅自把 ground-truth solution 直接塞给 teacher，从而把 SDPO 退化成 OPSD。

teacher update / EMA：

```text
保留论文 / EasyOPD 当前 SDPO 实现。
```

---

# 18. 方法 4：Skill-SD

Registry:

```text
skill_sd
```

论文：

> Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents  
> arXiv:2604.10674

这是本 suite 中第二个非常重要的 explicit skill-internalization 方法。

## 原论文核心逻辑

Skill-SD 不使用固定 ground-truth solution 作为唯一 privileged information，而是：

1. 让当前 agent/model 完成自己的 on-policy trajectories；
2. 将 completed trajectories 总结成 compact natural-language skills；
3. skill 描述 successful behaviors、mistakes 和 workflows；
4. skill 只 conditioning teacher；
5. student 始终在 plain task prompt 下行动；
6. 通过 importance-weighted reverse-KL 将 skill-conditioned behavior 蒸馏回 student；
7. teacher 随 student 能力提升动态同步。

## 统一 math setting 下的 operationalization

原论文是 multi-turn agent task。为了保持本 suite 的统一 setting，不引入 AppWorld/Sokoban 环境，而是保留其**核心算法机制**并移植到同一数学 reasoning 数据上。

每个 problem 采样：

```text
K=8 on-policy rollouts
```

根据 verifier 标记：

```text
successful rollouts
failed rollouts
```

然后调用固定的 `SkillSummarizer`，从 rollout group 中提炼**不含当前题答案**的 skill card，例如：

```text
Useful strategy:
- recognize when a symmetric substitution reduces polynomial degree;
- verify the substitution domain before solving;
- common failure: accepting roots that violate the original denominator constraint.
```

skill 不能只是复述某条完整 solution。

## Teacher / student

student：

```text
problem + student rollout prefix
```

teacher：

```text
problem + trajectory-derived skill card + same student rollout prefix
```

只有 teacher 能看到 skill。

## Loss

严格实现论文的：

```text
importance-weighted reverse-KL
```

不要直接替换成普通 reverse-KL。

必须阅读论文正式公式，确认：

- importance ratio 的定义；
- stop-gradient 的位置；
- clipping / normalization（若有）；
- token mask；
- reduction；
- teacher synchronization rule。

## Dynamic teacher sync

按论文实现 teacher 与 improving student 的同步策略。

config 中明确记录：

```yaml
skill_sd:
  teacher_sync: paper_default
  skill_source: on_policy_trajectory_group
  skill_answer_filter: true
```

不得直接固定为一个外部更强模型 teacher。

## 与 SKALD 的关键区别

实现时必须保留这个差异：

```text
Skill-SD:
skill 来自模型自己已经完成的动态 trajectories，
强调成功/失败行为与 workflow，总结会随训练更新。

SKALD:
skill 是针对训练问题构造的 abstract privileged signal，
使用显式 answer filtering、teacher-advantage gate 和 tilted objective。
```

两者不能共享成完全相同的 skill-card pipeline。

可以共享：

```text
answer leakage filter
structured skill schema
cache/logging
```

但不能共享 skill source 与 loss。

## 测试

必须验证：

- skill 真正来自 on-policy trajectories；
- successful / failed evidence 被正确传给 summarizer；
- current problem final answer 不出现在 skill；
- student prompt 不含 skill；
- teacher prompt 含 skill；
- importance-weighted reverse-KL 与论文公式一致；
- teacher sync 在预期 step 更新；
- 无 usable trajectory 时按照论文 fallback/skip，不得偷偷使用 GT solution。

# 19. 方法 5：OPHSD

Registry:

```text
ophsd
```

论文：

> Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning  
> arXiv:2605.08741

这是本 suite 的重点之一。

## 目标

把临时 inference-time harness 的能力：

```text
plan -> solve
```

蒸馏进没有 harness 的 student 权重。

## 统一 math harness

只实现论文中与数学 reasoning 最接近、最轻量的：

```text
Plan-Solve Harness
```

teacher-side：

### Stage 1

生成 plan：

```text
Input: problem
Output: plan only
```

plan prompt 必须要求：

```text
不要给出最终答案。
```

### Stage 2

teacher 在：

```text
problem + generated plan + student rollout prefix
```

条件下为 student rollout 打 logits。

student 始终只看：

```text
problem + student rollout prefix
```

然后蒸馏 teacher → student。

## 不允许

- eval 时调用 plan harness；
- student prompt 中保留 teacher plan；
- 用 external stronger LLM 生成 plan；
- 把 plan-solve 改成普通 CoT SFT。

## 记录

每个 sample 输出：

```text
plan_tokens
plan_generation_latency
teacher_student_kl
distill_loss
correctness
```

---

# 20. 方法 6：PS-OPSD

Registry:

```text
ps_opsd
```

论文：

> Is More Privileged Information Better? From Solution Traces to Problem-Solving Structure in Self-Distilled Reasoning  
> arXiv:2608.01589

## 核心变化

OPSD teacher 不再直接读取 full reference trace，而是读取更抽象的 problem-space guidance。

预处理得到：

```json
{
  "initial_state": "...",
  "goal": "...",
  "constraints": ["..."],
  "selected_transition_path": ["...", "..."]
}
```

序列化为：

```text
problem_space_card
```

## 原则

card 应描述：

- 问题状态；
- 目标；
- 约束；
- 有用的状态转移 / reasoning skeleton；

不能包含：

- final answer；
- 最后一行 numerical result；
- `\boxed{...}`；
- reference solution 原文的大段复制。

## 蒸馏

保持 student rollout 与 OPSD 尽量相同：

```text
student: x + y_hat_prefix
teacher: x + problem_space_card + y_hat_prefix
```

这样才能把差异主要归因于：

```text
full trace PI vs structured PI
```

而非其他训练变化。

---

# 21. 方法 7：U-OPSD

Registry:

```text
u_opsd
```

论文：

> On-Policy Self-Distillation without Any Supervision  
> arXiv:2608.06296

## 核心目标

不用 ground-truth reasoning trace 构造 privileged teacher context。

## 实现流程

每个 prompt：

```text
sample K on-policy rollouts
```

默认：

```text
K=8
```

对 final answer 做 normalization：

```text
normalize_answer()
```

计算 self-consistency majority。

如果 majority confidence 低于论文 threshold：

```text
skip distillation for this prompt
```

如果存在高置信 majority：

1. 在 majority-answer 对应 rollout 中选论文规定的 privileged rollout；
2. 根据论文实现，优先检查“shortest pseudo-solution”规则；
3. 在 disagreement / incorrect rollout 中选择论文规定的 target trajectory；
4. teacher condition on pseudo privileged solution；
5. 在 student on-policy trajectory prefix 上打 teacher logits；
6. distill。

若论文确实定义为：

```text
shortest majority solution -> teacher PI
longest incorrect completion -> student target trajectory
```

则严格照做。

## 注意

U-OPSD 不能读取：

```text
reference_solution
```

它可以仅在 evaluation/reward verification 时读取 final answer，但不能使用 GT trace 形成 teacher context。

## 测试

- no consensus -> skip；
- majority tie -> 正确处理；
- answer normalization；
- pseudo solution 来自 student rollout；
- teacher prompt 不含 GT solution；
- target rollout selection 符合论文。

---

# 22. 方法 8：SDS / Adaptive Supervised Anchoring

Registry:

```text
sds
```

论文：

> Adaptive Supervised Anchoring for On-Policy Self-Distillation  
> arXiv:2608.07935

## 核心逻辑

OPSD branch：

```text
L_distill
```

额外 canonical supervised anchor：

```text
L_anchor = CE(student(reference_solution_prefix), reference_solution_token)
```

anchor 权重根据当前 on-policy rollout 与 canonical target 的 alignment 自适应变化。

概念形式：

```text
w_anchor = f(alignment(y_hat, y_star))
L_total = L_distill + alpha * w_anchor * L_anchor
```

实现时：

**必须以论文正式公式为准，不要只按本文件概念式实现。**

## 关键工程点

这需要两个 context：

### On-policy branch

```text
student rollout context
```

### Canonical branch

```text
reference solution teacher-forcing context
```

二者不能错误地拼成同一个 token sequence。

## 测试

- alignment weight 有界；
- 完全一致时与完全不一致时的权重符合论文；
- anchor branch 正确 mask prompt tokens；
- `alpha=0` 时退化成 base OPSD；
- 总 loss finite。

---

# 23. 方法 9：SR-OPSD

Registry:

```text
sr_opsd
```

论文：

> SR-OPSD: Self-Referenced On-Policy Self-Distillation  
> arXiv:2608.09745

## 核心目标

不要让 student 只追 privileged teacher，而完全忘记 initial/reference policy。

需要：

```text
pi_teacher
pi_ref
pi_student
```

其中：

```text
pi_ref = frozen initial Qwen3-4B-Instruct-2507
```

概念上先构造 teacher/reference 的 interpolated target distribution，再使用论文定义的 Rényi-family projection 将 student 投影到该 target。

可以把其概念写成：

```text
log q_target ∝ lambda * log pi_teacher
             + (1-lambda) * log pi_ref
```

但：

> **最终实现必须严格使用论文原公式、归一化方式、Rényi order、方向和参数定义。不要根据这段概念式猜公式。**

## 必须实现的 limiting-case tests

至少：

```text
lambda = 1
```

应退化到仅 privileged teacher target 的合理极限；

```text
lambda = 0
```

应退化到 reference target 的合理极限；

Rényi order 接近 KL 极限时：

```text
numerically approaches corresponding KL behavior
```

允许误差写 tolerance test。

## 内存优化

如果完整 vocab 三份 logits 开销太大：

- 优先复用 EasyOPD top-k logit distillation；
- 保留 tail mass；
- 确保 target normalization 正确；
- 写 numerical consistency test。

不要静默把公式改成普通 KL。

---

# 24. 方法 10：SKALD

Registry:

```text
skald
```

论文：

> Distill Skills into Weights, Not Prompts: Abstract Skills as Privileged Signals for On-Policy Self-Distillation  
> arXiv:2608.09826

这是整个 suite 最核心的 **explicit skill internalization** 方法。

## 24.1 Skill card

由 reference solution 抽象出：

```text
skill_card
```

skill card 应描述：

- 适用的问题模式；
- 判断条件；
- reasoning procedure；
- 关键 invariant；
- 常见失败模式；
- 可迁移操作。

绝对不能包含：

- 当前问题最终答案；
- 当前实例最后的数值；
- `boxed` result；
- 逐字照搬完整 solution。

示意：

```text
Skill:
When an expression is symmetric in x and 1/x, introduce t=x+1/x
and rewrite higher powers recursively. Check domain constraints before
solving the reduced polynomial.
```

而不是：

```text
For this problem, x = 3 and the answer is 7.
```

## 24.2 Student / teacher asymmetry

student：

```text
problem only
```

teacher：

```text
problem + skill_card
```

teacher scoring 的仍然是：

```text
student-generated on-policy prefixes
```

## 24.3 Selective distillation

实现论文的 teacher-advantage / usefulness gate。

只有当 empirical evidence 表明 skill-conditioned teacher 相比普通 student 有正增益时才蒸馏，具体 gate 以论文为准。

## 24.4 Tilted objective

实现论文的：

```text
annealed exponentially tilted objective
```

并支持温度/tilt 参数随训练退火。

必须阅读论文正式公式后实现。

## 24.5 必须测试

- skill card 不泄漏 answer；
- teacher 看 skill，student 不看；
- gate=false 时样本无 distill update；
- tilt parameter 极限行为符合论文；
- annealing schedule 正确；
- skill card cache 可复现。

---

# 25. Unified base config

创建：

```text
easyopd/config/opsd_suite/base.yaml
```

建议初始统一值：

```yaml
suite:
  seed: 42
  phase: screen

model:
  name_or_path: Qwen/Qwen3-4B-Instruct-2507

data:
  dataset: Ashkchamp/Openthoughts_math_filtered_30K
  train_size: 10000
  split_seed: 42

rollout:
  temperature: 0.7
  top_p: 0.95
  max_new_tokens: 2048
  group_size: 8

training:
  epochs: 1
  lr: 5.0e-7
  gradient_clip_norm: 1.0

teacher:
  default_mode: frozen_initial

logging:
  save_jsonl: true
  save_tensorboard: true
  wandb: false
```

说明：

- 上述是 **suite-level common defaults**；
- 在开始正式实验前，根据 EasyOPD 的 batch/parallelism 配置调整为实际机器可跑；
- 论文方法必须改变的超参数写在 method override 中；
- 不要为每个方法随意调完全不同的 LR、rollout temperature、training steps。

---

# 26. 公平比较的训练 budget

主比较优先按：

```text
相同 student optimizer update 数
+ 相同 training prompt IDs
+ 相同 nominal student rollout budget
```

进行。

同时必须单独报告每个方法额外成本：

```text
student generated tokens
teacher scored tokens
teacher generated tokens
PI extraction tokens
harness-generated tokens
wall-clock
GPU-hours
peak memory
```

原因：

- U-OPSD 需要 group sampling；
- OPHSD 需要额外 plan generation；
- SKALD / PS-OPSD 有离线 PI extraction；
- SDPO 可能有额外 teacher feedback branch。

不能只比较 accuracy，而隐藏额外 inference compute。

---

# 27. Evaluation

至少统一评测：

```text
AIME 2024
AIME 2025
HMMT Feb 2025
MATH-500
AMC23
```

如果某 benchmark 与 train contamination 风险高，则先清理再评测。

## 主指标

所有方法统一：

```text
pass@1 / avg@1
avg@8
```

并记录：

```text
mean response tokens
accuracy per benchmark
macro average
```

如果成本允许，加：

```text
pass@8
```

## Eval sampling

固定 config，所有方法完全相同。

例如：

```yaml
eval:
  temperature: 0.7
  top_p: 0.95
  max_new_tokens: 4096
  samples_per_problem: 8
```

Greedy 可以作为 secondary：

```text
temperature=0
```

---

# 28. 必须增加的统一 CLI

最终必须保证以下命令都真实可用。

## 28.1 查看方法

```bash
python scripts/opsd_suite/run.py --list-methods
```

应输出：

```text
opsd
opcd
sdpo
skill_sd
ophsd
ps_opsd
u_opsd
sds
sr_opsd
skald
```

## 28.2 单方法 smoke

```bash
python scripts/opsd_suite/run.py \
  --method opsd \
  --profile smoke
```

## 28.3 单方法正式训练

```bash
python scripts/opsd_suite/run.py \
  --method skald \
  --profile screen \
  --seed 42
```

## 28.4 继续 checkpoint

```bash
python scripts/opsd_suite/run.py \
  --method skald \
  --profile screen \
  --resume outputs/opsd_suite/skald/seed42/checkpoint-XXXX
```

## 28.5 Eval

```bash
python scripts/opsd_suite/eval.py \
  --checkpoint outputs/opsd_suite/skald/seed42/final \
  --benchmarks aime24,aime25,hmmt25,math500,amc23 \
  --samples 8
```

## 28.6 全方法 smoke

```bash
bash scripts/opsd_suite/smoke_all.sh
```

## 28.7 全方法 screen

```bash
bash scripts/opsd_suite/run_all.sh \
  --profile screen \
  --seed 42
```

## 28.8 多 seed

```bash
bash scripts/opsd_suite/run_all.sh \
  --profile screen \
  --seeds 42,43,44
```

## 28.9 汇总

```bash
python scripts/opsd_suite/aggregate_results.py \
  --root outputs/opsd_suite \
  --output outputs/opsd_suite/summary.csv
```

并生成：

```text
outputs/opsd_suite/summary.csv
outputs/opsd_suite/summary.json
outputs/opsd_suite/compute_summary.csv
```

---

# 29. 与 EasyOPD 原入口兼容

suite wrapper 最终应调用/复用 EasyOPD 原有：

```bash
python scripts/run_easyopd.py --method ...
```

而不是复制一套 trainer。

目标是让：

```text
scripts/opsd_suite/run.py
```

负责：

- config resolve；
- method mapping；
- profile；
- seed；
- data path；
- output path；
- environment validation；

真正训练仍由 EasyOPD runtime 完成。

---

# 30. Method registry 验证

运行：

```bash
python scripts/run_easyopd.py --list-methods
```

最终也应能看到新注册的方法。

若 EasyOPD registry 结构不允许 namespace，按其现有规范添加：

```python
@register_method(...)
```

不要绕过 registry 手工 import。

---

# 31. Baselines

虽然核心论文方法是 10 个，但实验额外保留以下参考线：

```text
base
sft
grpo
```

其中：

### `base`

完全不训练的 Qwen3-4B-Instruct-2507。

### `sft`

同一 10K reference solution 做普通 supervised fine-tuning。

### `grpo`

在同一 math verifier / prompt pool 上做 reward-only RL。

这三者不算进“10 篇 OPSD 方法”，但主表最好有。

如果计算成本不足：

```text
base + sft
```

是最低要求，GRPO 可进入 appendix / second phase。

---

# 32. 结果 schema

每次 run 建目录：

```text
outputs/opsd_suite/{method}/seed{seed}/
```

至少：

```text
config_resolved.yaml
run_metadata.json
train_metrics.jsonl
eval_metrics.json
compute_metrics.json
git_commit.txt
environment.txt
final/
```

`run_metadata.json` 至少：

```json
{
  "method": "skald",
  "paper": "...",
  "arxiv": "2608.09826",
  "seed": 42,
  "base_model": "Qwen/Qwen3-4B-Instruct-2507",
  "dataset_hash": "...",
  "train_ids_hash": "...",
  "git_commit": "...",
  "teacher_mode": "...",
  "privileged_signal": "...",
  "timestamp": "..."
}
```

---

# 33. 训练期间统一 logging

每个 method 尽量输出同名字段：

```text
loss/total
loss/distill
loss/anchor
distill/token_kl
distill/sample_weight
distill/gate_rate
rollout/pass_rate
rollout/response_tokens
teacher/context_tokens
teacher/generated_tokens
teacher/scored_tokens
compute/step_time
compute/gpu_mem_peak
```

不存在的字段填 `null`，不要改字段名。

方法专属字段：

### Skill-SD

```text
skill_sd/skill_tokens
skill_sd/usable_skill_rate
skill_sd/importance_weight
skill_sd/teacher_sync_step
```

### OPHSD

```text
ophsd/plan_tokens
ophsd/plan_success
```

### U-OPSD

```text
u_opsd/consensus_confidence
u_opsd/accepted_rate
```

### SDS

```text
sds/alignment
sds/anchor_weight
```

### SR-OPSD

```text
sr_opsd/reference_kl
sr_opsd/target_entropy
```

### SKALD

```text
skald/gate_rate
skald/teacher_advantage
skald/tilt
skald/skill_tokens
```

---

# 34. Unit tests

完整执行：

```bash
pytest -q tests/opsd_suite
```

必须覆盖：

## 通用

- registry 能发现 10 方法；
- student prompt 不含 PI；
- teacher context 与 method 定义一致；
- frozen teacher 无 grad；
- student 有 grad；
- padding mask 正确；
- response-only loss；
- top-k distribution normalize；
- loss finite；
- mixed precision 下无明显 NaN。

## OPSD

- PI 为 reference solution；
- 无 PI 时 teacher/student context 可正确退化。

## OPCD

- context card teacher-only。

## SDPO

- peer feedback selection 正确；
- 不把 GT solution 偷塞给 feedback teacher。

## Skill-SD

- trajectory-derived skill source；
- answer leakage filter；
- importance-weighted reverse-KL；
- dynamic teacher synchronization。

## OPHSD

- plan teacher-only；
- eval 不生成 plan。

## PS-OPSD

- problem-space card answer-free。

## U-OPSD

- majority / tie / threshold / skip。

## SDS

- two-context forward；
- anchor weight；
- alpha=0 degeneration。

## SR-OPSD

- lambda limiting cases；
- Rényi/KL limiting behavior；
- target distribution normalized。

## SKALD

- skill leakage filter；
- gate；
- tilt schedule；
- teacher-only skill condition。

---

# 35. Gradient audit

增加一个 debug 模式：

```bash
python scripts/opsd_suite/run.py \
  --method skald \
  --profile debug \
  --audit-gradients
```

打印：

```text
student grad norm
teacher grad norm
reference grad norm
```

默认预期：

```text
student > 0
teacher = 0
reference = 0
```

若不符合，直接 fail。

---

# 36. Prompt audit

对每个方法随机导出 20 条：

```text
outputs/opsd_suite/prompt_audit/{method}.jsonl
```

每条包含：

```json
{
  "problem": "...",
  "student_prompt": "...",
  "teacher_prompt": "...",
  "privileged_signal_type": "...",
  "leakage_check": false
}
```

人工快速检查后再跑 full experiment。

---

# 37. 论文 fidelity 规则

对每个方法创建：

```text
docs/methods/{method}.md
```

模板：

```markdown
# METHOD

## Paper
- title:
- arxiv:
- official code:

## Exact algorithm
- teacher:
- student:
- rollout:
- privileged signal:
- loss:
- gating:
- teacher update:

## Equations implemented
- Eq. X -> file.py:Lx-Ly

## Original-paper setting
...

## Unified-suite changes
...

## What is preserved
...

## What is intentionally changed
...

## Known deviations
...
```

尤其要明确：

> 这里做的是统一 setting 下的 reimplementation，而不是声称 exact reproduce 原论文数值。

---

# 38. 超参数策略

不要给 10 个方法各自做大规模独立 tuning。

统一：

```text
base LR
rollout temperature
top_p
prompt pool
train steps
eval settings
```

只允许方法核心需要的 method-specific 参数。

每个方法最多做一个非常小的 paper-guided sweep，例如：

```text
2-3 个候选值
```

并且：

- sweep budget 相同；
- dev set 相同；
- 不能看 test set 选超参。

---

# 39. Seeds

流程：

## Debug

```text
1 seed
```

## Main screen

最低：

```text
seed 42
```

论文主结果最终：

```text
42, 43, 44
```

输出：

```text
mean ± std
```

---

# 40. 推荐实现顺序

严格按下面顺序逐步推进，不要同时写 10 个半成品。

## Milestone 1：基础设施

完成：

```text
clone
environment
data preprocess
verifier
eval
shared distill utilities
suite CLI
```

验收：

```bash
python scripts/opsd_suite/run.py --list-methods
pytest -q tests/opsd_suite
```

## Milestone 2：最简单的 3 个

实现：

```text
opsd
opcd
skill_sd
```

先跑通 0.6B smoke。

## Milestone 3：已有实现复用

接入：

```text
sdpo
```

审计 EasyOPD 原实现。

## Milestone 4：PI 结构化

实现：

```text
ps_opsd
ophsd
```

并完成 prompt audit。

## Milestone 5：自举

实现：

```text
u_opsd
```

重点检查 group rollout 与 consensus。

## Milestone 6：loss 改造

实现：

```text
sds
sr_opsd
```

重点写 numerical tests。

## Milestone 7：Skill 主方法

最后实现：

```text
skald
```

因为它同时涉及：

```text
skill extraction
leakage prevention
teacher advantage gate
tilted objective
annealing
```

但不能跳过任何部分。

## Milestone 8：全量 smoke

```bash
bash scripts/opsd_suite/smoke_all.sh
```

10/10 都通过后再进入正式训练。

---

# 41. Smoke test 标准

每个方法至少运行：

```text
32-128 training prompts
2-5 optimizer steps
small model
short max_new_tokens
```

通过条件：

- 程序无 exception；
- loss 非 NaN；
- student grad 非 0；
- teacher/reference grad 为 0；
- checkpoint 可保存加载；
- eval 返回合法 accuracy；
- prompt audit 无 leakage；
- output schema 完整。

---

# 42. Main screen 执行

数据准备完成后：

```bash
bash scripts/opsd_suite/run_all.sh \
  --profile screen \
  --seed 42
```

如支持 scheduler，允许生成每个 method 的独立 job script：

```text
jobs/opsd_suite/{method}_seed42.sh
```

但：

```text
run_all.sh
```

必须仍然是总入口。

---

# 43. Result aggregation

实现：

```bash
python scripts/opsd_suite/aggregate_results.py \
  --root outputs/opsd_suite
```

输出主表：

| method | AIME24 | AIME25 | HMMT25 | MATH500 | AMC23 | macro_avg | avg_tokens | GPU_hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

再输出机制表：

| method | PI type | gate rate | mean KL | extra teacher tokens | accuracy gain / GPU-hour |
|---|---|---:|---:|---:|---:|

---

# 44. 额外要做的研究分析

不要只给最终 accuracy。

至少分析：

## 44.1 Privileged Information Strength

比较：

```text
OPSD full solution
vs
PS-OPSD problem structure
vs
SKALD abstract skill
vs
OPCD context
```

回答：

> privileged information 越多越好吗，还是 abstraction 更重要？

## 44.2 Internalization Gap

定义：

```text
teacher_with_PI_performance - student_without_PI_performance
```

训练前后都测。

观察：

> teacher 的 PI advantage 有多少真正转移进 student weights？

## 44.3 Teacher Advantage vs Learning Gain

对 SKALD / Skill-SD / U-OPSD：

画：

```text
teacher advantage / skill usefulness / confidence
vs
post-training improvement
```

看 selection signal 是否真的具有预测性。

## 44.4 Skill Generalization

如果数据能按数学 topic 分类：

```text
algebra
geometry
number theory
combinatorics
```

构造：

```text
seen-skill / unseen-instance
```

和：

```text
cross-topic
```

分析 skill 是否只是记住实例模板。

## 44.5 Compute-normalized improvement

报告：

```text
Δaccuracy / GPU-hour
Δaccuracy / 1M teacher tokens
```

这对 U-OPSD、OPHSD、SKALD 很重要。

---

# 45. 必做 ablation

不要对所有方法穷举，只做最有解释性的。

## OPSD

```text
with PI
vs
without PI
```

## OPHSD

```text
plan-solve teacher
vs
plain teacher
```

## PS-OPSD

```text
full solution
vs
problem-space card
```

## SKALD

```text
skill card
vs
no skill
vs
skill + no gate
```

## SDS

```text
adaptive anchor
vs
fixed anchor
vs
no anchor
```

## SR-OPSD

```text
with reference interpolation
vs
teacher-only
```

---

# 46. 统一 README

最终创建：

```text
docs/opsd_suite.md
```

README 开头必须能让新用户直接复制：

```bash
git clone ...
cd EasyOPD
bash scripts/install_easyopd_env.sh

python scripts/opsd_suite/prepare_data.py ...
python scripts/opsd_suite/build_privileged_signals.py ...

bash scripts/opsd_suite/smoke_all.sh

python scripts/opsd_suite/run.py --method opsd --profile screen --seed 42
python scripts/opsd_suite/run.py --method skald --profile screen --seed 42

bash scripts/opsd_suite/run_all.sh --profile screen --seed 42

python scripts/opsd_suite/aggregate_results.py --root outputs/opsd_suite
```

任何一个命令都不允许是“示意命令”；提交前必须确认真实可执行。

---

# 47. 代码质量要求

执行：

```bash
ruff check easyopd scripts tests
pytest -q tests/opsd_suite
```

若项目已有 formatter/linter，以项目原规范为准。

不得：

- 在 trainer 中堆 10 个 `if method == ...`；
- copy-paste 大量重复 KL code；
- 把 teacher prompt 写死在训练循环；
- 无测试地实现 SR-OPSD 数学；
- 让 evaluation 偷看 PI；
- 默默 fallback 成 SFT；
- 网络失败时用随机数据继续训练。

---

# 48. 完成定义（Definition of Done）

只有以下全部满足才算完成：

- [ ] EasyOPD 能正常安装；
- [ ] 数据能自动下载/预处理；
- [ ] contamination report 已生成；
- [ ] 10 个方法都在 registry 中；
- [ ] 10 个方法都有独立 YAML；
- [ ] OPCD / SDPO 复用了 EasyOPD 原能力并完成论文一致性审计；
- [ ] OPSD 已完整实现；
- [ ] Skill-SD 已实现 trajectory skill extraction + importance-weighted reverse-KL + dynamic teacher sync；
- [ ] OPHSD 已实现真实 plan-solve harness teacher；
- [ ] PS-OPSD 已实现 answer-free problem-space PI；
- [ ] U-OPSD 已实现真实 self-consistency pseudo supervision；
- [ ] SDS 已实现 adaptive supervised anchor；
- [ ] SR-OPSD 已实现论文正式 target/projection objective；
- [ ] SKALD 已实现 skill extraction + leakage filter + gate + tilted objective；
- [ ] student evaluation 完全无 PI；
- [ ] 所有数学 loss 有 unit tests；
- [ ] 10/10 smoke tests 通过；
- [ ] 单方法正式训练入口可用；
- [ ] `run_all.sh` 可用；
- [ ] eval 入口可用；
- [ ] aggregate 入口可用；
- [ ] 输出 accuracy + compute cost；
- [ ] README 写清 exact-paper setting 与 unified-setting deviation；
- [ ] 没有 mock；
- [ ] 没有伪结果；
- [ ] 没有隐藏失败后自动退化到其他算法。

---

# 49. 最终需要向我汇报的内容

完成后，不要只说“代码已实现”。

请输出：

```text
1. Git commit hash
2. 新增/修改文件树
3. 10 个方法的 registry 状态
4. 每个方法对应论文公式的位置
5. unit test 结果
6. 10-method smoke test 结果
7. 数据 contamination 统计
8. prompt leakage audit 结果
9. 每个方法的一条可直接执行训练命令
10. 一条 run_all 命令
11. 一条 aggregate 命令
12. 已知与原论文不一致的地方
13. 尚未完成的实验（如果有）
```

如果正式 4B 实验因为算力未实际跑完，可以明确说明，但：

> 代码、真实算法实现、smoke run 和完整正式运行入口必须完成，不能用 mock 代替。

---

# 50. 最终研究定位

这个工程的核心不是简单做一个“大杂烩 benchmark”。

最终应该能够支持如下研究结论：

> 在相同 base model、相同 prompt pool 和统一 evaluation 下，把 OPSD 方法拆解成 privileged-signal design、distillation selection 和 projection objective 三个轴，可以系统比较“模型到底应该内化什么、什么时候值得内化、以及应该如何将 privileged behavior 投影回无特权 student”。

尤其重点回答：

> **full solution、problem-space structure、harness-generated plan、experience context 和 abstract skill card，究竟哪一种 privileged representation 最容易被稳定地 internalize into weights？**

这应当成为整个 EasyOPD-10Methods 项目的主线。
