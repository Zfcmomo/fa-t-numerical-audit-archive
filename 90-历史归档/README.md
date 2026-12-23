# 历史归档（`main` 精简可验证子集）

本分支（`main`）仅保留**数据账本重算、稿件绑定校验与核心独立复核直接依赖的 49 个最小归档文件**（约 0.78 MB），移除了全部大体积二进制/压缩包（`.tar.gz`、`.sass.txt.gz`、ELF `shamcopy`、`.bin`、`.npy`、`ptx.html`）以及 700 余个逐轮过程 CSV、临时脚本与已废弃草稿，以保持仓库首页和阅读体验清爽。

保留在 `main` 上的这批文件保持原始字节与 SHA256 不变，因此 `python ./18-证据固定与账本/build_ledger.py --check` 与 `check_manuscript.py` 照常 100% 通过。

## 需要完整原始归档？

整理前的全部 **856 个文件 / ~75 MB**（完整 01–27 号历史目录、原始工具脚本、二进制、压缩包、`整理记录-2026-11-28/before_manifest.json` 811 文件 SHA256 清单）已完整保留在同仓库的 **`archive/full`** 分支：

- GitHub 网页查看：[切换至 `archive/full` 分支](https://github.com/Zfcmomo/fa-t-numerical-audit-archive/tree/archive/full/90-历史归档)
- 本地检出：`git checkout archive/full`

日常结论入口请始终以 [研究总览](../17-论文定位与研究路线/研究总览.md) 与根目录 [README](../README.md) 为准，不要直接把历史目录中的中间结论当作当前有效裁决。
