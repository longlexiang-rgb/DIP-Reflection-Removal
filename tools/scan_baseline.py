# -*- coding: utf-8 -*-
r"""
扫描验证集，按"输入与 GT 的差距"排序，找出反射最强的样本。

基线 PSNR 越低 → 输入离答案越远 → 反射越强 → 越适合做调试样本。

用法: D:\py\python.exe tools\scan_baseline.py
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import preprocess as pp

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
    d_in = os.path.join(BASE, "val", "blended")
    d_gt = os.path.join(BASE, "val", "transmission")
    files = sorted(f for f in os.listdir(d_in) if f.lower().endswith(".jpg"))

    print("=" * 66)
    print(f"扫描 {len(files)} 张验证图，计算基线 PSNR（越小=反射越强）")
    print("=" * 66)

    vals, names = [], []
    for i, f in enumerate(files, 1):
        a = pp.load_rgb(os.path.join(d_in, f))
        b = pp.load_rgb(os.path.join(d_gt, f))
        vals.append(psnr(a, b))
        names.append(f)
        if i % 100 == 0:
            print(f"  ... {i}/{len(files)}")

    vals = np.array(vals)
    order = np.argsort(vals)

    print("")
    print("-" * 66)
    print(f"基线 PSNR: 均值 {vals.mean():.2f}  中位 {np.median(vals):.2f}  "
          f"最小 {vals.min():.2f}  最大 {vals.max():.2f}")
    print("-" * 66)
    print("反射最强的 15 张（PSNR 最低）:")
    for k in order[:15]:
        print(f"  {names[k]:<16s} {vals[k]:6.2f} dB")
    print("")
    print("几乎无反射的 5 张（调参时应排除）:")
    for k in order[-5:]:
        print(f"  {names[k]:<16s} {vals[k]:6.2f} dB")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.hist(vals, bins=40, color="#9FE1CB", edgecolor="#0F6E56", linewidth=0.4)
    ax.axvline(np.median(vals), color="#A32D2D", linestyle="--", linewidth=1.2)
    ax.set_xlabel("baseline PSNR (dB)  —  lower means stronger reflection")
    ax.set_ylabel("number of images")
    ax.set_title(f"Reflection strength across {len(files)} validation images")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "baseline_psnr_hist.png")
    fig.savefig(out, dpi=110)
    print("")
    print(f"直方图: {out}")

    with open(os.path.join(OUT_DIR, "baseline_psnr.csv"), "w", encoding="utf-8") as f:
        f.write("name,psnr\n")
        for k in order:
            f.write(f"{names[k]},{vals[k]:.4f}\n")
    print(f"明细表: {os.path.join(OUT_DIR, 'baseline_psnr.csv')}")
    print("=" * 66)


if __name__ == "__main__":
    main()
