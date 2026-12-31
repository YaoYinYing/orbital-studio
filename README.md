# Orbital Studio

ORCA 波函数 → 被跟踪、相位对齐的分子轨道等值面动画（Multiwfn 导 cube、marching cubes 建面、
Blender/Cycles 渲染、ffmpeg 编码）。本机部署（macOS），不跑 SCF。

- 唯一声明源：`mcp/runner/plugin_spec.py`（`compile` 生成 `.levin-plugin/plugin.json`）
- 领域逻辑：`mcp/runner/domain.py`（纯函数，无服务器/无二进制依赖，可单测）
- 适配层：`mcp/runner/adapter.py`（workspace 校验 + `CommandJob`）
- 后台 worker：`mcp/runner/worker.py`（三阶段 + dry run）
- 管线脚本：`mcp/runner/pipeline/{fields,frames,studio}.py`
- 运行时技能：`skills/orbital-studio-runtime/SKILL.md`

## 工具

| 工具 | 角色 | 用途 |
| --- | --- | --- |
| `preflight` | probe | 解析 multiwfn / blender / ffmpeg 路径与版本，报告 Python 依赖 |
| `inspect_diagnostics` | probe | 只读解析 `orbital_tracking_diagnostics.csv`，给出身份门判决 |
| `prepare_orbital_cubes` | 后台 (cpu) | 共网格 cube 导出（Multiwfn 5→4→orbits→8→ref→2）+ Procrustes 子空间对齐 + 诊断 |
| `build_display_frames` | 后台 (cpu) | `path.json` + 余弦缓动显示帧 `view_*.npz`（`upsample` 更圆滑） |
| `render_orbitals` | 后台 (cpu) | Blender 场景 + 静帧/预览/正式动画（`fixed`/`turntable`/`rock` 相机），可选 H.264 |

每个后台工具各有生成的 `*_status` 与 `cancel_*` 控制工具。物理部署名形如
`orbital-studio__runner__local`（用 `list_plugin_deployments` 查实际名字）。

## 运行依赖（操作者自备，插件不打包）

| 二进制 | 解析顺序 | 作用 |
| --- | --- | --- |
| Multiwfn | 参数 → `MULTIWFN_BIN` → `MULTIWFN_HOME/bin` → `~/software/multiwfn/*/bin/multiwfn-run` → PATH | 带符号轨道 cube 导出 |
| Blender | 参数 → `ORBITAL_STUDIO_BLENDER` → `/Applications/Blender.app/...` → PATH | Cycles 渲染 |
| ffmpeg | 参数 → `ORBITAL_STUDIO_FFMPEG` → PATH | 仅最后 H.264 编码（缺了仍出 PNG 与 .blend） |

托管 Python 运行时（uv，3.12）只装 `numpy==2.5.0`、`scikit-image==0.26.0`（含 scipy）。
探针与边界见 `preflight`。

## 契约与边界

- **轨道身份门（硬门）**：对齐后相邻帧重叠对角 < `min_overlap`（默认 0.8）→ 作业 `ok:false`，
  报 `identity_gate_failed`，不产出可渲染的路径。理由是近简并时 canonical 次序会换位：33 帧实测里
  固定索引最小重叠 0.054，子空间对齐 0.96。
- **网格一致性**：所有 cube 同一 origin/delta（由 `reference_cube` 定），否则 `grid_mismatch`。
- **等值面碰边界**：明确报错要求换更大网格，不静默给缺口的图。
- 不跑 SCF、不做定域化、不算能量；缺波函数报 `missing_wavefunction`。
- `example="fixture"` + `preview=true` 是**契约/试运行**路径：把 `inputs/example/` 复制进
  workspace，只校验并写 `plan.json`/`result.json`，不调用 Multiwfn/Blender。fixture 是 8³ 小网格
  与合成 Molden，不能当化学数据。

## 测试与构建

```bash
python3 -m unittest discover -s tests -v          # hermetic：清单/网格/对齐门/键表/诊断表
node "$LEVIN_PLUGIN_CREATOR_CLI" compile  .       # 生成 manifest（plugin.json / sdk.json）
node "$LEVIN_PLUGIN_CREATOR_CLI" validate . --semantic
node "$LEVIN_PLUGIN_CREATOR_CLI" contract-test .  # 真启 MCP server 跑 tools/list + fixture
node "$LEVIN_PLUGIN_CREATOR_CLI" package .        # -> dist/orbital-studio-0.1.0.levin-plugin.tgz
python3 tools/make_example_fixtures.py            # 重新生成 inputs/example/（合成 fixture）
```

## 已验证的移植一致性

对照本项目 `outputs/electron_cloud_anim/v3`（33 帧 × 5 条 α 轨道）：

| 检查 | 插件 | v3 记录 |
| --- | --- | --- |
| 对齐后最小重叠 | 0.960 | 0.960 |
| 子空间最小奇异值 | 0.644 | 0.644 |
| 固定索引最小重叠（未对齐） | 0.054 | 0.054 |
| 76 显示帧 `view_000/075` | 与 `scan_mesh45` 逐位相同（max diff 0.0） | — |
| `studio.py` 相机 | 90 帧 / 76 样本：每帧恰 6 个瓣对象，样本 1→76 一一对应 | — |


---

## 仓库说明

本仓库是 Levin 插件 `orbital-studio` 的源码。`.levin-plugin/vendor/`（Levin Plugin SDK 的 vendored 副本）与
`dist/`（打包出的 `.levin-plugin.tgz`）不入库，由 `levin-plugin-creator` 的 compile / package 重新生成。
运行依赖：Multiwfn（导出带符号轨道 cube）、Blender ≥4.3（Cycles）、ffmpeg。
