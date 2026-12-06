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
| 4 | 首 token 与 raw 对比 ≥99% | ⏳ **未完成（服务端已就绪）**：pip 模式下 P/D 两端都能起来并 `200`（见下），但从客户端容器发起的 coalesced 客户端在发出第一个 HTTP 请求前卡住（0 字节输出、prefill 侧 `POST /generate`=0），需继续排查客户端侧启动 | `runs/p47-pip-parity/` |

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


## 5. 场景 4 的进展（服务端已打通）

补齐后，pip 模式的**完整 P/D 两端**可以起来：

- 关键修复：pip 模式需要把随包的 **`kvserve_boot.pth` 复制到 site-packages 根目录**，否则 spawn 出来的
  scheduler 子进程不会执行 bootstrap → decode 在 CUDA graph capture 时撞
  `ple_state_pool: assert self.context is not None`。
- 注意：直接执行 `.pth` 里的 `import kvserve.boot.bootstrap` 会在 **site 初始化阶段**触发
  `accelerate` 的循环导入（`Fatal Python error: init_import_site`）。
  本次改为 **sitecustomize 方案**（`PYTHONPATH=<site-packages>/kvserve/boot`）验证通过：
  decode 日志出现 **11 次 `KVSERVE_BOOT: enabled`**，两端 `/model_info` 均 200。
- 因此正式建议：pip 安装后，用 **sitecustomize**（随包提供 `kvserve/boot/sitecustomize.py`，
  部署时 `PYTHONPATH=<site-packages>/kvserve/boot`）而不是裸 `.pth`；`.pth` 方案需要改成
  「延迟到 site 初始化完成后再 import」的实现，暂不作为默认。

### 5.1 场景 4 未完成的阻塞点

两端服务 ready（200/200）、客户端容器到两端的 HTTP 探测正常（200），但 coalesced 客户端启动后
**在发出任何请求前卡住**（client.log 0 字节、prefill `POST /generate`=0）。待查：客户端启动阶段
（tokenizer/prompt 构造）在 pip 模式环境下的差异。服务端侧无需改动。

### 5.2 额外发现（已修）

- wheel **漏了 `pd/selection153/*.json`**（`selected153-env.json`、`handoff115-head-mask.json`），
  导致 pip 模式 decode 启动即 `FileNotFoundError`；已加入 package-data 并重建（本记录对应 wheel 重新构建）。
