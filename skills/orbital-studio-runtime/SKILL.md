---
name: orbital-studio-runtime
description: 把一串已算好的 ORCA 波函数（.molden.input/.gbw + 几何）做成被跟踪、相位对齐的分子轨道等值面动画：Multiwfn 共网格带符号 cube、Procrustes 子空间对齐与轨道身份门、marching cubes 显示帧、Blender/Cycles 静帧/预览/正式动画（含 H.264）。当用户要"画某条轨道的演化""做电子云/轨道动画""把 SOMO 沿反应路径看清楚"时使用。
---

# Orbital Studio 运行时

三阶段本地管线，负责**轨道身份与画面**，不跑 SCF。默认依赖 Levin 已安装且授权的本机能力：
本机 Multiwfn（导 cube）、Blender（渲染）、ffmpeg（编码）。逻辑别名
`server_name: "orbital-studio__runner"`，物理部署用 `list_plugin_deployments` 查。

## 一、什么时候用

用：手上有**多帧几何**（≥2），每帧都有对应波函数，想把某个轨道集合沿路径连续地画出来
（静帧、预览或动画）；且已经确认/需要检查"同一条轨道在各帧里是否还是同一条"。

别用：
- 还没有波函数 → 本插件不跑 SCF；先跑单点（`orca` 插件 / dft-series-gate 一类流程）。
- 只要分子表面静电势、QTAIM → 用 `multiwfn` 插件的 `run_analysis`。
- 只想看静态结构、不需要轨道等值面 → Mol* / PyMOL 更便宜。

## 二、正常流程（三阶段，各自一个后台作业）

1. `preflight`（`{}`）：确认 multiwfn / blender / ffmpeg 路径与版本、Python 依赖（numpy/scipy/skimage）。
   缺 ffmpeg 只影响最后编码，可带 `allow_no_ffmpeg=true` 继续出 PNG。
2. `prepare_orbital_cubes`：`manifest` + `orbitals` + `reference_cube` →
   共同网格 cube、`aligned/<key>_SOM<n>.cub`、`orbital_tracking_diagnostics.csv`、`result.json`。
3. `build_display_frames`：`manifest` + `aligned_dir`（上一阶段输出）+ `iso`（默认 0.045）→
   `path.json` 与 `meshes/view_*.npz`；`upsample=2` 让等值面更圆滑。
4. `render_orbitals`：`meshes_dir` + `mode`（stills/preview/production）→ `.blend` + PNG + MP4。

阶段之间只靠**上一阶段的输出目录**衔接，不要跨阶段复用旧目录（每次换新的 `output_dir`）。
**先试跑**：任一后台工具加 `"preview": true` 只做校验并写 `plan.json`，不调用 Multiwfn/Blender；
`"example": "fixture"` 把自带 fixture 复制进 `inputs/example/` 并走它（契约用，非化学数据）——
即使 `preview:true` 也会复制（校验前必须先落盘），但可重入（目标写成可写、覆盖），
`plan.json`/`result.json` 的 `fixture` 字段报 `target` 与 `files_copied`。
调用示例见 [`examples/calls.json`](examples/calls.json)；manifest、iso、片段着色的约定见
[`references/inputs.md`](references/inputs.md)。

## 三、不能跳过的判据

- **轨道号必须真存在**：`orbitals` 越出该波函数自己的 MO 范围即 `orbital_index_out_of_range`（给出 `1..N`）——
  Multiwfn 对越界号静默回退到 MO 1，会给出 `ok:true`、重叠 1.0 的假结果；`.gbw` 数不出个数，
  `result.json` 的 `orbital_ranges.<key>.checked=false` 就说未校验（细节见 [inputs](references/inputs.md)）。
- **轨道身份门（硬门）**：对角重叠低于 `min_overlap`（默认 0.8）即 `identity_gate_passed=false`，
  作业以 `ok:false` 结束。**不要绕过它画下去**——近简并处 canonical 次序会换位，固定索引等于
  在画另一条轨道。处理：把混合伙伴并进 `orbitals` 扩大子空间、减小几何步长，或把路径截断在断点。
- 只看 `diagnostics` 里的 `min_aligned_overlap` 与 `subspace_sv_min`；`pre_diag_*` 是不对齐时的样子，
  用来解释"为什么必须对齐"，不是结果。
- 网格一致性：所有 cube 必须同一个 origin/delta（`reference_cube` 决定）。不符会报 `grid_mismatch`。
- 等值面不能碰到网格边界，否则默认 `iso` 太大/网格太小，会明确报错而不是给一张缺口的图。

## 四、参数选择要点

- `iso`：0.045 a.u. 是本类体系（百余原子）的可用起点；**太低会把相邻瓣融成一片**，太高只剩碎点。
- `upsample`：1 = 原始网格；2 = 三次线性预采样，瓣边缘更圆滑（网格物理尺寸不变）。
- `orbitals` + `tracked_last`：`orbitals` 是子空间（含混合伙伴），`tracked_last` 取尾部几条作为被跟踪轨道。
  α/β 分开给，别把不同自旋的数混在同一个序列里。
- `render_orbitals`：`camera` = `fixed`（固定视角）/`turntable`（整圈）/`rock`（PyMOL 式晃动）；
  `width` 必须偶数；`samples` 16（序列）～64（定稿静帧）；`scale=0` 按 **mode** 自动取景：
  静帧 `4.1×分子半径`、动画/预览 `15.4 Å`（不看目录里有几个显示帧；静帧拿 15.4 Å 会把分子缩成 2% 宽）。
  给 `scale` 就一概以你为准。
- 正式动画常用：`width=1920, fps=30, duration=20, samples=16`；显示帧（默认 76）**均匀铺满整段时长**，
  每帧恰有一个显示样本的瓣集合可见；若 `duration*fps` 小于显示样本数，`result.json` 会给出 warning
  并跳过部分样本（不会出现空帧或重影）。

## 五、怎么算这一步过了

- `result.json` 的 `ok:true` 只是**必要条件**。还要看：`tracking.identity_gate_passed`、
  `min_aligned_overlap`、`rendered_frames == frame_count`、`movie_bytes > 0`。
- **产物去哪找**：主产物都声明进 `levin-artifacts.json`（`aligned/`、诊断 csv、`path.json`、`meshes/`、
  `.blend`、`stills/still_####.png` 或 `renders/`+mp4、`result.json`）；`cubes/` 与 `.multiwfn-work/` 是中间
  产物不登记，dry-run 只登 `plan.json`+`result.json`。`path.json` 里的 cube 路径相对它自己，目录搬走仍可用。
- 画面本身要人看：瓣是否半透明、原子球与细键可见、是否被裁掉、背景是否为 #EEEEEE（相机光线）；
  数值自检不能代替目视。
- 插值帧是**显示插值**，不是物理时间：不要把动画写成"轨道随反应演化"的动力学证据；
  对齐只说明子空间连续，不是化学意义上的轨道守恒。限定语写进图注。

## 六、已知边界

- 不跑 SCF、不做 IBO 定域化、不算能量；缺波函数直接报 `missing_wavefunction`。
- 只做**一条路径**的可视化；多体系/多轨道批量请在 `orbitals`/`tracked_last` 上一次选定，
  不要对每个帧或每条轨道重复提交作业。
- 渲染耗时与 `frame_count × samples` 成正比；长时间请直接交给后台作业，不要在前台等待。
- 示例 fixture（`inputs/example/`）是**契约用**合成数据：16³ 网格（origin −3 bohr）、合成 Molden（2 条 MO）、
  C/O/H/H 几何（3 键、1 个骨架碳）；能走完 stage 1→2，但网格粗、波函数手写，**不能当化学结论**；stage 3 靠本机 Blender。

相关：[`references/inputs.md`](references/inputs.md)、[`examples/calls.json`](examples/calls.json)。
