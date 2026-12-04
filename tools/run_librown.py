# -*- coding: utf-8 -*-
r"""
Li & Brown 2014 在三通道 RGB（sRGB 域）上运行，与基线对比。

用法:
    D:\py\python.exe tools\run_librown.py
    D:\py\python.exe tools\run_librown.py val_0064.jpg 10 0.05
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import preprocess as pp
from src.li_brown import decompose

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
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

    print("=" * 68)
    print(f"Li & Brown 2014 · RGB 三通道 · {name} · λ={lam} · thr={thr}")
    print("=" * 68)

    img = pp.load_rgb(os.path.join(BASE, "val", "blended", name))
    gt = pp.load_rgb(os.path.join(BASE, "val", "transmission", name))

    print(f"  输入范围 [{img.min():.3f}, {img.max():.3f}]  均值 {img.mean():.4f}")
    T, R = decompose(img, lam=lam, thr=thr, n_iter=3, verbose=True)

    base = psnr(img, gt)
    ours = psnr(np.clip(T, 0, 1), gt)

    print("")
    print("-" * 68)
    print("结果")
    print("-" * 68)
    print(f"  L1 均值 {T.mean():.4f}   输入均值 {img.mean():.4f}")
    print(f"  基线（输入直接当输出）  PSNR = {base:.3f} dB")
    print(f"  Li & Brown            PSNR = {ours:.3f} dB   ({ours - base:+.3f})")

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6))
    for a, im, t in zip(ax,
                        [img, gt, np.clip(T, 0, 1), np.clip(R * 4, 0, 1)],
                        ["input", "ground truth",
                         f"estimated L1  {ours:.2f} dB", "estimated L2 (x4)"]):
        a.imshow(np.clip(im, 0, 1))
        a.set_title(t, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    dst = os.path.join(OUT_DIR, "librown_demo.png")
    fig.savefig(dst, dpi=100)
    print("")
    print(f"可视化: {dst}")
    print("=" * 68)


if __name__ == "__main__":
    main()
