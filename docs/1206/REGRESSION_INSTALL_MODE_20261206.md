# 安装形态改造 · 回归记录（2026-12-06）

## 1. 实现的改动

| # | 内容 | 文件 |
|---|---|---|
| 1 | console script 入口：`kvserve-launch`（先 enable、再拉起 SGLang main；env 关时透传原生）、`kvserve-doctor` | `kvserve/boot/entry.py`、`kvserve/boot/doctor.py`、`kvserve/boot/__init__.py`、`pyproject.toml` |
| 2 | boot 进包：`kvserve.boot.bootstrap.install()`（幂等、受 `KVSERVE_ENABLE` 门控）；可选 `.pth`（随包分发但**不自动安装**） | `kvserve/boot/bootstrap.py`、`kvserve/boot/kvserve_boot.pth`、`harness/pd/boot/sitecustomize.py`（改为委托） |
| 3a | 路径判断：产品模块同时接受 `kvserve` 包名与本仓库路径 | `kvserve/sglang/hooks.py::module_looks_product` |
| 3b | LC meta 回退：新增包内资源候选（`importlib.resources`），`/opt/kvserve` 保留为最后一级 | `kvserve/sglang/pd/mooncake/glm_lc.py::_resolve` |
| 兼容 | 旧入口 `harness.pd.entry_sglang` 改为薄封装并**保持“显式调用=强制启用”**的旧语义 | `harness/pd/entry_sglang.py` |

wheel 校验：`kvserve-0.1.0-py3-none-any.whl`（6.8 MB）包含 27 个 packet127 原生库、d256/legacy/lc-build、
`kvserve-launch`/`kvserve-doctor` 入口、`kvserve/boot/kvserve_boot.pth`。

## 2. 回归结果

| # | 场景 | 结果 | 证据 |
|---|---|---|---|
| 1 | 现有挂载形态（`kvserve_git` + `run_e2e.sh`，32K） | ✅ 通过：P/D ready、正式波 TTFT 2 516 ms / TPOT 398 ms / 30.77 tok/s、decode 侧 11 次 `KVSERVE_BOOT: enabled` | `runs/p45-regress1/` |
| 2 | pip 安装 + `KVSERVE_ENABLE=0` + `kvserve-launch` | ✅ 通过：日志仅 `KVSERVE_ENTRY: KVSERVE_ENABLE off -> stock sglang`，无任何 shim；`/model_info` 200（96 s 就绪） | `runs/p46-pipmode/env0.log` 片段 |
| 3 | pip 安装 + `KVSERVE_ENABLE=1` + `kvserve-launch` | ✅ 通过：`KVSERVE_BOOT: enabled=True arm=lc`、`KVSERVE_ENTRY: EnableStatus(enabled=True …)`；所有 hook 指向 `site-packages/kvserve/…`；`lc_meta_source=packaged-lc-build`（3b 生效）；`/model_info` 200（234 s 就绪） | 同上 env1 |
| 4 | 首 token 与 raw 对比 ≥99% | ⏳ **未完成**：pip 模式下完整 P/D 的角色启动脚本未成功拉起（无进程/无日志），需要修编排脚本后补测 | — |

### 2.1 回归中发现的三个真实问题（已修正）

1. **旧入口语义被改坏**：`harness.pd.entry_sglang` 原来“显式调用即强制启用”（容器里可能没有
   `KVSERVE_ENABLE`）；薄封装必须传 `force=True`，否则 decode 走 stock 路径 → `ple_state_pool` assert 崩溃。
2. **pip 模式缺引擎 env**：只装 wheel 不设 `SGLANG_W4A8_TPMOE_BACKEND=aiter` 等 env 时，
   MoE 会走 lightop 并报 `lightop unsupport this size E:64, N:640, K:2560`；这些 env 必须写进镜像。
3. **pip 模式漏 `--quantization slimquant_w4a8_marlin`**：模型配置声明的是 `slimquant_w4a8`，
   ROCm 不支持该名字；stock 与 kvserve 模式都必须显式传 marlin 变体，否则启动即 `ValueError`。

另：`tvm-ffi prebuild skipped` 在 pip 模式是**预期**行为（该模块只在仓库布局里存在），bootstrap 已按设计降级。

## 3. 结论

- 改造**没有破坏**现有挂载运行（场景 1 通过，性能与改造前一致）；
- 开关语义正确：`KVSERVE_ENABLE=0` 时**零 shim**、等价原生；`=1` 时从 wheel 完整装配（场景 2/3 通过）；
- 遗留：场景 4 的端到端首 token 比对，需要把 P/D 两端的 pip 模式启动脚本修好（各自单角色启动已验证）。

## 4. 复现

```bash
# 构建 wheel
docker run --rm -v <repo>:/in:ro -v <wheelhouse>:/out -e TMPDIR=/tmp --entrypoint bash <image> \
  -lc 'cp -a /in /tmp/src && rm -rf /tmp/src/.git && cd /tmp/src && python3 -m pip wheel . --no-deps --no-build-isolation -w /out'
# 场景 2/3（单角色）
docker exec pipmode bash /tmp/case.sh env0 0
docker exec pipmode bash /tmp/case.sh env1 1
```
