# reference — 对照指针（不进必选 wheel）

对齐 docs/09 §6、docs/14 §C。

| 资产 | 位置（相对本仓的兄弟/上游） |
|---|---|
| 钉死 SGLang 树 | `../KVServe_DCU_Release/sglang/python/`、`VERSION.json`（若有） |
| 镜像 | `../KVServe_DCU_Release/images/`（0.5.18-hygon / DTK） |
| 环境脚本 | `../KVServe_DCU_Release/env.sh` |
| 旧 mount 表 | `../KVServe_DCU_Release/kvserve/FILE_MAP.json`；mount 矩阵见方案 docs/13 附录 A |
| 历史结果 | `../KVServe_DCU_Release/docs/results/` |
| 旁路算子 | `../KVServe_DCU_Release/kvserve/operators/team/` |
| 构建辅助 | `../KVServe_DCU_Release/benchmarks/build_native.py`（重编 ≠ 验收） |

**禁止**把整棵 `sglang/python` 或 `operators/team` 打进通用 `kvserve` wheel。  
安装态**禁止**以 FILE_MAP + bind-mount 为唯一手段（harness 默认无 mount）。
