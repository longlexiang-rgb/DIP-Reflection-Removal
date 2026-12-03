# 玻璃反射去除与图像风格化

数字图像处理课程大作业 · 基于 **OpenRR-5k** 数据集。

任务：给定一张隔着玻璃拍摄、混有反射的图像 `I`，恢复其背后真实场景 `T`（反射去除），
再对复原结果做风格转换。

```
I = α·T + R        I: 观测图像   T: 透射层（干净背景）   R: 反射层   α: 透射率
```

---

## 一、数据集

| 项 | 说明 |
|---|---|
| 名称 | OpenRR-5k |
| 出处 | NTIRE 2026 Challenge on Single Image Reflection Removal in the Wild |
| 论文 | [arXiv:2604.10321](https://arxiv.org/abs/2604.10321)、MIPR 2025 |
| 主页 | [caijie0620/OpenRR-5k](https://github.com/caijie0620/OpenRR-5k) |
| 托管 | [Hugging Face](https://huggingface.co/datasets/qiuzhangTiTi/OpenRR-5k)（CC-BY-NC-SA-4.0） |
| 规模 | 5000 训练对 + 300 验证 + 100 测试，均为 1024×1024 |

**数据不随本仓库分发**（4.4 GiB，超过 GitHub 单文件限制）。按下面两步自动获取：

```bash
python data/download_openrr.py    # 从 hf-mirror 镜像下载，支持断点续传 + SHA256 校验
python data/organize_openrr.py    # 解压并重排为标准目录，自动剔除 macOS 垃圾文件
```

下载完成后目录结构：

```
data/OpenRR-5k/
├── train/blended/        5000  模型输入（带反射）
├── train/transmission/   5000  标准答案（干净背景）
├── val/blended/           300
├── val/transmission/      300
└── test/blended/          100  盲测，无答案
```

> 注意：官方压缩包内训练集命名为 `trian_5k.zip`（原文如此，非 `train`），
> 且混有 `__MACOSX/` 与 `._*` 副文件，处理脚本已统一过滤。

---

## 二、代码结构

```
data/
├── download_openrr.py     数据集下载器（Range 断点续传 + SHA256 校验）
└── organize_openrr.py     解压重排 + 结构校验 + 生成核对图
```

---

## 三、方法路线

采用 **模型驱动 + 数据标定** 的混合思路，而非端到端深度网络（本机仅有 CPU 版 PyTorch）。
分三层：

1. **物理参数标定** — 利用成对数据反解透射率 `α`（传统方法一律假设 `α = 1`）
2. **结构先验分解** — 半二次分裂求解带 L0 梯度稀疏项的层分离优化
3. **局部自适应权重** — 由数据统计出"反射强度图"，使正则权重随位置变化，
   替代传统方法的全局常数权重

目标不是刷新 SOTA，而是在**完全可解释**的前提下逼近传统方法的最好水平，
并通过消融实验量化每一层的作用。

---

## 四、评测

沿用官方 [`evaluate.py`](https://github.com/caijie0620/OpenRR-5k) 的协议：

- 指标：PSNR / SSIM / LPIPS / DISTS / NIQE（依赖 `pyiqa`）
- **必须裁掉四周 4 像素**再计算，避免卷积 padding 伪影污染边界
- 输出图须与 GT 同名同尺寸，按 `sorted()` 顺序配对

---

## 五、引用

```bibtex
@article{cai2026ntire,
  title={NTIRE 2026 Challenge on Single Image Reflection Removal in the Wild:
         Datasets, Results, and Methods},
  author={Cai, Jie and Yang, Kangning and Li, Zhiyuan and Vasluianu, Florin-Alexandru
          and Timofte, Radu and others},
  journal={arXiv preprint arXiv:2604.10321},
  year={2026}
}

@inproceedings{cai2025openrr,
  title={OpenRR-5k: A Large-Scale Benchmark for Reflection Removal in the Wild},
  author={Cai, Jie and Yang, Kangning and Ouyang, Ling and Fu, Lan and Ding, Jiaming
          and Shen, Jinglin and Meng, Zibo},
  booktitle={2025 IEEE 8th International Conference on Multimedia Information
             Processing and Retrieval (MIPR)},
  pages={14--19},
  year={2025}
}
```
