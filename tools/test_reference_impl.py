# -*- coding: utf-8 -*-
r"""
用参考实现（原作者 MATLAB 的 Python 移植）跑同一张图，用来判断
"是我的移植有 bug" 还是 "方法本身在这张图上不成立"。

用法: D:\py\python.exe tools\test_reference_impl.py
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "docs", "papers"))

from src import preprocess as pp
from relative_layer_smoothness import reflection_removal, im2double

BASE = r"D:\大三上\数字图像处理\data\OpenRR-5k"
OUT_DIR = os.path.join(BASE, "_check")


def psnr(a, b, crop=4):
    a = a[crop:-crop, crop:-crop]
    b = b[crop:-crop, crop:-crop]
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "val_0064.jpg"

    img = pp.load_rgb(os.path.join(BASE, "val", "blended", name))
    gt = pp.load_rgb(os.path.join(BASE, "val", "transmission", name))

    # 参考实现要求 im2double 归一化
    x = im2double(img.astype(np.float64).copy())
    lb = np.zeros_like(x)
    hb = x.copy()

    print(f"参考实现 · {name}")
    print("  运行中（convolve2d，可能较慢）...")
    L1, L2 = reflection_removal(x, 10, lb, hb, x.copy())

    base = psnr(img, gt)
    raw = psnr(np.clip(L1, 0, 1), gt)

    print("")
    print(f"  基线            PSNR = {base:.3f} dB")
    print(f"  参考实现原始    PSNR = {raw:.3f} dB   ({raw - base:+.3f})")
    print(f"  L1 均值 {L1.mean():.4f}   输入均值 {x.mean():.4f}")

    # 试几个增益，看是否存在"仅亮度不对"的问题
    print("")
    print("  加不同增益后的 PSNR：")
    best = (raw, 1.0)
    for g in (1.0, 1.2, 1.5, 1.7, 2.0):
        p = psnr(np.clip(L1 * g, 0, 1), gt)
        print(f"    x{g:<4.1f}  {p:6.3f} dB")
        if p > best[0]:
            best = (p, g)
    print(f"  最佳增益 x{best[1]:.1f} → {best[0]:.3f} dB")

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.4))
    for a, im, t in zip(ax, [img, gt, np.clip(L1 * best[1], 0, 1),
                             np.clip(L2 * 4, 0, 1)],
                        ["input", "ground truth",
                         f"ref-impl L1 x{best[1]:.1f}", "ref-impl L2 x4"]):
        a.imshow(np.clip(im, 0, 1))
        a.set_title(t, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    dst = os.path.join(OUT_DIR, "reference_impl.png")
    fig.savefig(dst, dpi=100)
    print(f"  可视化: {dst}")


if __name__ == "__main__":
    main()
