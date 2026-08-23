# EasyOPD-baseline 文档索引

本仓库文档已按主题归类；根目录仅保留 `README.md`、`CONTRIBUTING.md` 与 AI 协作说明。

## OPSD 10 方法复现（本仓库主线）

| 文档 | 说明 |
|------|------|
| [opsd_suite.md](opsd_suite.md) | OPSD suite 使用说明（数据、训练、评测、一键脚本） |
| [opsd_10methods_reproduction.md](opsd_10methods_reproduction.md) | 10 方法统一复现完整实现规范 |

## EasyOPD 框架开发

| 文档 | 说明 |
|------|------|
| [easyopd_development.md](easyopd_development.md) | EasyOPD 协作与开发指南 |
| [verl_upstream.md](verl_upstream.md) | 上游 verl 原始 README |
| [easyopd/docs/add-new-method.md](../easyopd/docs/add-new-method.md) | 新增 OPD 方法 |
| [easyopd/docs/verl-touchpoints.md](../easyopd/docs/verl-touchpoints.md) | verl 接入点 |
| [easyopd/docs/verl-upstream-mapping.md](../easyopd/docs/verl-upstream-mapping.md) | verl 上游映射 |

## SCAPE / EasyOPD 架构与契约

| 文档 | 说明 |
|------|------|
| [scape/architecture.md](scape/architecture.md) | SCAPE × EasyOPD 架构 |
| [scape/component_spec.md](scape/component_spec.md) | 组件规格 |
| [scape/data_contract.md](scape/data_contract.md) | 数据契约 |
| [scape/token_contract.md](scape/token_contract.md) | Token 契约 |
| [scape/real_closed_loop_contract.md](scape/real_closed_loop_contract.md) | 真实闭环契约 |

## 验收标准（Acceptance）

| 文档 | 说明 |
|------|------|
| [acceptance/direct.md](acceptance/direct.md) | Direct 验收 |
| [acceptance/projectable.md](acceptance/projectable.md) | Projectable 验收 |
| [acceptance/argument_privilege.md](acceptance/argument_privilege.md) | Argument privilege |
| [acceptance/non_realizable.md](acceptance/non_realizable.md) | Non-realizable |
| [acceptance/real_closed_loop.md](acceptance/real_closed_loop.md) | Real closed-loop |

## 审计与矩阵

| 文档 | 说明 |
|------|------|
| [audits/framework_selection.md](audits/framework_selection.md) | 框架选型审计 |
| [audits/legacy_opd_code.md](audits/legacy_opd_code.md) | 遗留 OPD 代码审计 |
| [audits/verl_patch.md](audits/verl_patch.md) | verl patch 审计 |
| [audits/component_realizability_matrix.md](audits/component_realizability_matrix.md) | 组件可实现性矩阵 |
| [audits/component_sweep_query_leakage_audit.md](audits/component_sweep_query_leakage_audit.md) | Component sweep 泄漏审计 |

## 测试与上游契约

| 文档 | 说明 |
|------|------|
| [contracts/leakage_test.md](contracts/leakage_test.md) | 泄漏测试 |
| [contracts/loss_numerics_test.md](contracts/loss_numerics_test.md) | Loss 数值测试 |
| [contracts/on_policy_contract_test.md](contracts/on_policy_contract_test.md) | On-policy 契约测试 |
| [contracts/state_fork_test.md](contracts/state_fork_test.md) | State fork 测试 |
| [contracts/tool_span_test.md](contracts/tool_span_test.md) | Tool span 测试 |
| [contracts/upstream_smoke.md](contracts/upstream_smoke.md) | 上游 smoke |
| [contracts/upstream_lock.md](contracts/upstream_lock.md) | 上游 lock |

## 内部状态

| 文档 | 说明 |
|------|------|
| [internal/status_live.md](internal/status_live.md) | 运行状态快照（非发布文档） |

## verl 官方文档（Sphinx）

`docs/algo/`、`docs/advance/`、`docs/ascend_tutorial/` 等目录为上游 verl 文档站点源码。构建方式见 [README.md](README.md#verl-documentations)。
