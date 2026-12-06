# 安装形态设计：单镜像 + 开关（`pip install` 版）

## 1. 结论

**「装进镜像，用一个开关决定是否启用 kvserve，不启用就是原生 SGLang」这个模式是对的，推荐采用。**
`pip install` 是最合适的**分发形式**，但只把包 `pip install` 进去还不够——还需要补三样东西，
否则开关打开后 shim 装不上或路径判断错误（详见 §4）。

## 2. 为什么这个模式合适

1. **同一镜像可 A/B**：`KVSERVE_ENABLE=0/1` 即可对比原生与压缩路径，避免「两套镜像」带来的差异
   （我们此前对 Release 的对比实验正是这个需求）；
2. **回滚快**：开关是配置，不用重建镜像；
3. **失败隔离**：不开启时**不导入 kvserve**，零风险；
4. **与 k8s/ConfigMap 天然契合**：开关与参数都是环境变量，不需要改 vendor 的启动脚本参数解析。

## 3. 开关放哪里：环境变量优先，CLI 选项不推荐

| 方式 | 评价 |
|---|---|
| **环境变量** `KVSERVE_ENABLE=1`（配合 `KVSERVE_ARM/PROFILE` 等） | ✅ 推荐：任何启动方式都生效（`python -m sglang.launch_server` 也能用）、配置集中、易灰度 |
| CLI 选项（给 sglang 加 `--enable-kvserve`） | ❌ 需要改 vendor 的 argparse，升级 sglang 时要重新打补丁 |
| 独立启动脚本/命令（`kvserve-launch`） | ✅ 推荐的**入口**形态：显式、无魔法，见 §4.1 |

## 4. 只 `pip install` 还缺什么（已在当前代码里核实）

### 4.1 缺「入口」：SGLang 会比 kvserve 先被导入

`python -m sglang.launch_server` 会直接导入 SGLang，此时 kvserve 的 shim 还没装（`entry_sglang.py`
文件头就是这么写的）。所以需要下面任一种入口：

| 方案 | 做法 | 优点 | 代价 |
|---|---|---|---|
| **A（推荐）console script** | 包里声明 `kvserve-launch = kvserve.boot.entry:main`；镜像启动命令由 `python -m sglang.launch_server ...` 改为 `kvserve-launch ...` | 显式、无全局副作用；`KVSERVE_ENABLE=0` 时直接 exec 原生 main | 要改一行启动命令 |
| **B `.pth` 引导** | 在 site-packages 放 `kvserve_boot.pth`（内容 `import kvserve.boot.bootstrap`），bootstrap 先看 `KVSERVE_ENABLE` | **启动命令完全不用改** | 对该 Python 环境的**所有**进程生效，必须保证极轻量且默认无操作 |
| **C `sitecustomize.py`** | 同 B，但用 `sitecustomize` | 兼容老做法 | 与镜像里其它 `sitecustomize` 冲突风险，最不推荐 |

> 现状：仓库里 `harness/pd/entry_sglang.py` 就是 A 的雏形，但它**不在 wheel 里**（`harness/` 未打包）；
> `harness/pd/boot/sitecustomize.py` 也不在 wheel 里。所以「pip 装完 + 原启动命令 + 环境变量」目前**不会生效**。

### 4.2 缺「boot 目录」：scheduler 是 spawn 出来的新解释器

SGLang 的 scheduler 用 `spawn` 启动，父进程装好的 shim 不会继承。现在靠
`PYTHONPATH=/kvserve/harness/pd/boot` 让每个子进程在启动时执行 `sitecustomize`。
`pip install` 后需要把这段逻辑放进包（方案 A 的 `kvserve.boot.entry` 里用
`multiprocessing.set_forkserver_preload` / `spawn` 的 `initializer` 不可行，仍需 `.pth` 或
`PYTHONPATH` 包含一个 boot 目录），这是**必须补齐**的一环。

### 4.3 缺「路径判断修正」：包里有两处按 `/kvserve` 判断的逻辑

| 位置 | 逻辑 | 影响 |
|---|---|---|
| `kvserve/sglang/hooks.py:171` | `module_looks_product()` 用 `"/kvserve/" in path` 判断模块是否来自产品树 | pip 安装后路径是 `site-packages/kvserve/...`，会**误判为非产品模块** → 可能触发「已导入」告警或跳过 shim |
| `kvserve/sglang/pd/mooncake/glm_lc.py:95,117` | 元数据回退路径 `/opt/kvserve/lc_runtime_meta.json` | pip 安装后该文件不存在；需用 `KVSERVE_OLD_LC_META_PATH` 覆盖或改为 `importlib.resources` |

→ 需要改成「按包名/`importlib.resources` 判断」，不再依赖安装路径。

### 4.4 已经 OK 的部分

- wheel 的 `package-data` 已包含 `pd/hip/**`、`pd/native/**`、`common/lc67/**`（原生 `.so` 会随包安装）；
- `qwen_mixhq_profile` 作为顶层模块已声明；
- `kvserve/sglang/plugin.py` 已提供 `load()`，并声明了 `sglang.plugin` / `kvserve.plugins` 入口点
  （若该镜像的 SGLang 支持插件发现，可作为方案 A 的替代，但**当前镜像未验证**）。

## 5. 推荐的落地形态（三步）

1. **打包**（改 `pyproject.toml`）：
   ```toml
   [project.scripts]
   kvserve-launch = "kvserve.boot.entry:main"
   kvserve-doctor = "kvserve.boot.doctor:main"
   ```
   并把 `entry_sglang` 的逻辑搬进 `kvserve/boot/entry.py`（先 `enable()`，再 `runpy` 原生 main）；
2. **boot**：新增 `kvserve/boot/bootstrap.py`，提供 `install()`（幂等，仅当 `KVSERVE_ENABLE=1` 生效），
   由 `kvserve-launch` 在启动时对子进程生效；
   不能改启动命令的环境，再额外发一个 `kvserve_boot.pth`（内容 `import kvserve.boot.bootstrap`）；
3. **修正路径判断**：`module_looks_product` 改为按 `module.__name__.startswith("kvserve")`
   或 `importlib.resources` 定位；`glm_lc` 的回退路径改用包内资源。

### 5.1 启动方式对比（改造后）

```bash
# 开关打开（推荐入口）
KVSERVE_ENABLE=1 KVSERVE_ARM=lc KVSERVE_PD_CODEC=packet127 QWEN_PD_INT4_GDN=0 \
  kvserve-launch --model-path /model --host <ip> --port 40202 --tp-size 8 ...

# 开关关闭：kvserve-launch 直接透传原生 main（等价于 python -m sglang.launch_server）
KVSERVE_ENABLE=0 kvserve-launch --model-path /model ...
```

## 6. 生产化建议

1. **fail-fast**：`KVSERVE_ENABLE=1` 但 shim 装不上（sglang 版本不匹配、native 库缺失）时
   **直接报错退出**，不要静默退化为原生（否则压缩悄悄失效、SLO 与容量评估全错）；
2. **启动自检**：`kvserve-launch` 启动时打印 `kvserve __version__`、native 库 md5、生效的 profile/codec，
   并写一行 `KVSERVE_READY` 日志；
3. **零导入**：`KVSERVE_ENABLE` 未设置时，`.pth`/入口只做一次 `os.environ.get` 判断，不 import 任何 kvserve 模块；
4. **`--no-deps` 安装**：镜像内已有 torch/sglang，`pip install --no-deps kvserve-*.whl` 避免拉依赖；
5. **版本对齐**：wheel 与 sglang 镜像版本绑定（`Requires-Dist: sglang==0.5.18` 不建议写死，用 doctor 校验）；
6. **验收**：升级后跑 32K 首 token 比对 + 三档冒烟（32/48/64K），再放量。

## 7. 结论一句话

**模式正确，`pip install` 是正确方向；但"只 pip 装 + 原启动命令 + 一个环境变量"当前还跑不通**，
需要补「入口（console script）+ boot（spawn 子进程）+ 两处路径判断」这三件事（约半天工作量），
补齐后可做到：**同一个镜像，`KVSERVE_ENABLE=1` 即启用、为 0 即原生**。


## 8. 向后兼容性影响评估（对现有代码/测试/用法）

结论：**第 1、2 项是纯新增，零影响；第 3 项改了共享代码里的判断逻辑，需要一次回归验证，但不改变默认行为。**

| 改动 | 对现有代码/测试/用法的影响 | 需要做什么才能保证无影响 |
|---|---|---|
| **1. 新增 `kvserve-launch` console script** | 无。现有入口仍是 `PYTHONPATH=boot:repo python -m harness.pd.entry_sglang`，`container.sh`/`run_e2e.sh` 完全不用改 | `harness/pd/entry_sglang.py` 保留为**薄封装**（内部转调 `kvserve.boot.entry.main`），不要把逻辑搬走后删掉旧入口 |
| **2. 把 boot 逻辑放进 wheel** | **默认无影响**。只要**不**往 site-packages 安装 `.pth`，就不改变任何进程的启动行为；现有 harness 走 `PYTHONPATH=.../harness/pd/boot` 的 `sitecustomize`，仍然只有它生效（`sitecustomize` 只加载 sys.path 里第一个） | `.pth` 作为**可选文件**单独提供（由部署方显式复制），或做成 `pip install kvserve[boot-pth]` 的显式 extra；默认安装不带 |
| **3a. `hooks.module_looks_product` 改判据** | 轻微：它是**诊断函数**（`warn_if_already_imported` 用来告警“sglang 模块在 shim 之前被导入”），不参与数据路径。改判据后，挂载运行的结果与原逻辑一致（产品模块 `__name__` 以 `kvserve.` 开头） | 同时接受两种判据（`__name__` 前缀 **或** 路径包含产品树），保留旧行为 |
| **3b. `glm_lc` 的 `/opt/kvserve/...` 回退** | 轻微：这是**最后一级回退**。当前运行靠 `KVSERVE_OLD_LC_META_PATH`（1205 launcher 设为 `/output/lc_opt_meta.json`）或仓库内候选命中，改掉最后一级回退不影响既有命中顺序 | 保留 `KVSERVE_OLD_LC_META_PATH` 优先级与现有候选顺序，只把最后一级换成包内资源 |

### 8.1 必须保持不变的对外契约

- 入口/变量名不变：`KVSERVE_ENABLE`、`KVSERVE_ARM`、`KVSERVE_PROFILE`、`SGLANG_KVSERVE_CONFIG`、
  `KVSERVE_PD_CODEC`、`QWEN_PD_INT4_GDN`、`QWEN_BENCH_*` 全部照旧；
- 目录结构不变：仓库仍可直接挂载运行（`/kvserve`），`harness/pd/run_e2e.sh`、`container.sh` 的调用方式不变；
- 默认行为不变：`KVSERVE_ENABLE` 未设置时与原 SGLang 完全一致；设置后与现在完全一致；
- 打包只增不改：新增 `kvserve/boot/*`、`[project.scripts]`，不移动既有模块路径。

### 8.2 落地后的回归清单（一次即可）

| # | 场景 | 期望 |
|---|---|---|
| 1 | 现有挂载形态：`kvserve_git` + `run_e2e.sh` 32K 冒烟 | 与整理前一致（TTFT 2.0 s 量级、`cuda graph: True`、0 报错） |
| 2 | pip 安装 + `KVSERVE_ENABLE=0` + `kvserve-launch` | 等价原生 SGLang：日志无 `KVSERVE_ENABLE` 启用行、无 shim |
| 3 | pip 安装 + `KVSERVE_ENABLE=1` + `kvserve-launch` | `KVSERVE_READY`/`KVServe LC ready`/`QWEN_PACKET127_READY` 正常 |
| 4 | 首 token 一致性 | 与 raw 对比 ≥99%（32K，40 并发） |

> 三项改动预计半天内完成，风险集中在第 3 项；用上表 4 个场景各跑一次即可确认“不影响现有状态”。
