# -*- coding: utf-8 -*-
r"""
演示路线 B（能量函数 + 交替优化），并与朴素基线对比。

用法:
    D:\py\python.exe tools\run_optimize.py
    D:\py\python.exe tools\run_optimize.py val_0062.jpg
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import preprocess as pp
from src.optimize import decompose
from src.utils import gradient

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = r"D:\大三上\数字图像处理\data\OpenRR-5k"
OUT_DIR = os.path.join(BASE, "_check")
os.makedirs(OUT_DIR, exist_ok=True)


def psnr(a, b, crop=4):
    a = a[crop:-crop, crop:-crop]
    b = b[crop:-crop, crop:-crop]
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "val_0064.jpg"

    print("=" * 68)
    print(f"路线 B · 样本 {name}")
    print("=" * 68)

    d = pp.decompose(os.path.join(BASE, "val", "blended", name))
    gt = pp.decompose(os.path.join(BASE, "val", "transmission", name))
    Y, Cb, Cr = d["Y_lin"], d["Cb"], d["Cr"]
    Y_gt = gt["Y_lin"]

    alpha = float(np.sum(Y * Y_gt) / (np.sum(Y_gt * Y_gt) + 1e-12))
    print(f"  线性化均值 {Y.mean():.4f}   透射率 α = {alpha:.4f}")

    # ---------- 交替优化 ----------
    print("")
    print("  交替优化过程：")
    T, R, hist = decompose(Y, keep_ratio=25.0, lam=1.0, beta0=1.0,
                           growth=1.5, iters=15, detail_beta=0.6, verbose=True)

    # ---------- 评估 ----------
    out = pp.recompose(T, Cb, Cr)
    base = psnr(d["rgb_srgb"], gt["rgb_srgb"])
    ours = psnr(out, gt["rgb_srgb"])

    # 数据保真度：T 保留了多少梯度
    grad_keep = float(np.mean(np.hypot(*gradient(T)))
                      / (np.mean(np.hypot(*gradient(Y))) + 1e-12))
    # 参考：真实反射
    R_true = Y - alpha * Y_gt

    print("")
    print("-" * 68)
    print("结果")
    print("-" * 68)
    print(f"  T 保留的梯度比例 = {grad_keep * 100:.1f}%   "
          f"(太低会被过度平滑)")
    print(f"  估计 R 与真实 R 的相关系数 = "
          f"{np.corrcoef(R.ravel(), R_true.ravel())[0, 1]:+.3f}")
    print(f"  基线（输入直接当输出）  PSNR = {base:.3f} dB")
    print(f"  路线 B                 PSNR = {ours:.3f} dB   ({ours - base:+.3f})")
    print(f"  平均梯度：T = {np.mean(np.hypot(*gradient(T))):.4f}   "
          f"R = {np.mean(np.hypot(*gradient(R))):.4f}   "
          f"原图 = {np.mean(np.hypot(*gradient(Y))):.4f}")

    # ---------- 出图 ----------
    fig = plt.figure(figsize=(17, 8.6))
    ax = [fig.add_subplot(2, 4, i + 1) for i in range(8)]

    def show(a, img, title, cmap=None, vmin=None, vmax=None):
        a.imshow(np.clip(img, 0, 1) if cmap is None else img,
                 cmap=cmap, vmin=vmin, vmax=vmax)
        a.set_title(title, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])

    show(ax[0], d["rgb_srgb"], "input")
    show(ax[1], gt["rgb_srgb"], "ground truth")
    show(ax[2], np.clip(R_true * 4, 0, 1), "true R (x4)", cmap="gray")
    show(ax[3], np.clip(R * 4, 0, 1), "estimated R (x4)", cmap="gray")
    show(ax[4], T, "estimated T (lin.)", cmap="gray")
    show(ax[5], out, f"result  {ours:.2f} dB")
    show(ax[6], np.abs(out - gt["rgb_srgb"]).mean(axis=2), "abs error",
         cmap="magma", vmin=0, vmax=0.15)

    ax[7].plot([h[0] for h in hist], marker="o", ms=3, color="#185FA5")
    ax[7].set_xlabel("iteration")
    ax[7].set_ylabel("mean |grad T|")
    ax[7].set_title("sparsity of T over iterations", fontsize=10)

    fig.suptitle(f"{name}   baseline {base:.2f} -> route-B {ours:.2f} dB",
                 fontsize=12)
    fig.tight_layout()
    dst = os.path.join(OUT_DIR, "routeB_demo.png")
    fig.savefig(dst, dpi=100)
    print("")
    print(f"可视化: {dst}")
    print("=" * 68)


if __name__ == "__main__":
    main()
