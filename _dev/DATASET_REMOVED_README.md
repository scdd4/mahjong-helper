# dataset 目录删除记录

## 删除信息
- 删除时间：2026-12-02 (GMT+8)
- 删除路径：`/home/sine/yzx-ptDiffusion/dataset`
- 原占用：40G，31 个文件
- 删除原因：与 NAS 上的副本完全重复，为释放服务器根分区空间（当时 97% 使用率）而删除本地冗余副本

## 恢复方法（数据未丢失）

完整副本位于 NAS：

```
/mnt/nas_agegene/age/yzx-ptDiffusion/dataset
```

NAS 地址 `//10.201.158.250/AgeGene`，挂载点 `/mnt/nas_agegene`。

恢复命令（本地重新拉回）：

```
rsync -a /mnt/nas_agegene/age/yzx-ptDiffusion/dataset /home/sine/yzx-ptDiffusion/
```

## 删除前校验记录（证明为同一份数据）

- 文件清单+大小 MD5（删除前双向一致）：
  - 本地：`143b6f0c8ab14766a92df2e508b46c83`
  - NAS ：`143b6f0c8ab14766a92df2e508b46c83`
- 抽样文件元数据一致：`rexach_2024_dementia.h5ad` 4,993,847,460 字节，mtime 2026-07-04（两处一致）
- 最大文件：`SEAAD_MTG_RNAseq_final-nuclei.2024-02-13.h5ad` 33.8G（NAS 副本保留）

## 注意

- 目录内文件 mtime 早于 2026-11-20，属冷数据，删除前已无写入。
- NAS 上另有 `/mnt/nas_agegene/s1_offload_20261005/yzx-ptDiffusion`（48G），为 2026-10 从另一台机器 s1 迁移的历史版本，内容不同（external_baselines/checkpoints），与本 dataset 无关，未做改动。
