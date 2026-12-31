# 输入约定

## manifest.csv

放在 `inputs/` 下，三列，每行一个采样几何：

```csv
key,xyz,molden
G00,frames/G00_RCa.xyz,wf/G00_RCa.molden.input
G01,frames/G01_t125.xyz,wf/G01.molden.input
```

- `key`：帧名，**必须唯一**，也是输出文件名前缀（`cubes/<key>_mo215.cub`、`aligned/<key>_SOM1.cub`）。
- `xyz`：这一帧的几何（Å，标准 XYZ 首行原子数）。
- `molden`：这一帧的波函数（ORCA 的 `.molden.input` 或 `.gbw`）。**本插件不生成它**。
- 两个路径都相对 **manifest 自身所在目录**解析；绝对路径或跳出工作区的相对路径会被拒绝。
- 至少两行：只有一帧时没有"相邻帧"可比，也就不存在跟踪。

`prepare_orbital_cubes` 用 `molden`，`build_display_frames` 用 `xyz`，两者都读同一份 manifest。

## orbitals / tracked_last

- `orbitals` 是 1-based 轨道号列表，构成**子空间**，例：`[213,214,215,216,217]`。
  近简并时把混合伙伴一起放进来；只给 SOMO 三条往往正是想跳过的那个陷阱。
- 编号必须落在**该波函数自己的 MO 范围**内：插件从 `.molden.input` 的 `[MO]` 段数轨道数，
  越界即 `orbital_index_out_of_range`（并给出 `1..N`）。原因是 Multiwfn 对越界号会静默回退到 MO 1：
  把大体系的 `orbitals=[215]` 往 2 条 MO 的波函数上一贴，会得到貌似正常的 cube、重叠 1.0、身份门通过。
  ORCA 的 molden 把 α/β 块**连续编号**，所以 `N` 包含两种自旋；只要 α 就把范围算准。
  `.gbw` 是二进制容器，插件数不出轨道数，`result.json` 的 `orbital_ranges.<key>` 会写 `checked:false`。
- `tracked_last` 取子空间**尾部**几条写成被跟踪的 `SOM*.cub`（默认 3，即例中的 213→215/216/217 不对——
  尾部 3 条是 215/216/217）；要跟踪别的组合就把它们排在列表尾部。
- α / β 分开跑：不同自旋的轨道号在同一套编号里相邻，混在一个序列里没有意义。

## reference_cube 与网格

`reference_cube` 是一份已有 cube（任意一帧任意一条轨道都行），它的 origin/delta/counts 被
Multiwfn 菜单 8 复用，于是所有帧落在**同一个体素网格**上。这是后面网格重叠判据的前提。
导出后插件逐帧回读 grid header；任何一帧不同即报 `grid_mismatch`。

## 等值与显示

- `iso`：带符号振幅阈值（a.u.），正负各出一层等值面。0.045 是百余原子体系的起点；
  偏低时多条轨道的瓣会融合，偏高时只剩碎点。
- `upsample`：1 = 原网格；2 = 三次线性预采样后再 marching cubes（`delta` 同步除以 2，物理尺寸不变）。
- 等值面碰网格边界 → 明确报错。解决办法是换更大的 `reference_cube`，不是调低 `iso` 掩盖。

## bonds 与片段着色

- 键是**逐帧显式权重**：`bond_pairs` 用共价半径和 × `bond_factor`（默认 1.30）在每帧找键，
  取并集后每帧记 0/1；显示插值时按权重渐变半径。这只是画法，**不推断键级**。
- `substrate_indices`（1-based）里的碳保留默认碳色；其它碳给第二片段色（本类体系里就是
  卟啉+硫醇盐骨架）。或直接给 0-based 的 `brown_fragment` 覆盖。

## path.json

`build_display_frames` 写出的中间契约（参考 OrbitalStudio 格式）：
`unit`（bohr/angstrom）、`iso`、`frames`（每帧 cube 路径列表）、`bonds`（`[i, j, [w…]]`）、
`brown_fragment`。`frames` 里的 cube 路径是**相对 `path.json` 自身所在目录**的相对路径（例：
`../inputs/example/aligned/G00_SOM1.cub`），所以整个 run 目录可以压缩、搬走、归档后再跑不下去；
想重跑就保持目录相对位置。要手工改显示顺序或换键表，改这份再重跑该阶段即可。
