# -*- coding: utf-8 -*-
r"""
纯观察实验：统计 OpenRR-5k 训练集的亮度分布，判断夜景/暗光场景占比。

不做任何算法处理，只做两件事：
  1. 逐张计算平均亮度（感知亮度 Y = 0.299R + 0.587G + 0.114B）
  2. 输出分布直方图 + 最暗样本的缩略图

用法: D:\py\python.exe tools\diagnose_brightness.py
"""
import os
import sys
import time

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = r"D:\大三上\数字图像处理\data\OpenRR-5k"
TARGET_DIR = os.path.join(BASE, "train", "blended")
OUT_DIR = os.path.join(BASE, "_check")
os.makedirs(OUT_DIR, exist_ok=True)

# 亮度分档（0-255 的感知亮度）
BINS = [(0, 30, "极暗 / 夜景"), (30, 60, "偏暗"), (60, 90, "中等偏暗"),
        (90, 130, "正常日间"), (130, 256, "明亮")]


def mean_luma(path):
    """只解到 160x160 的缩略图再求均值，速度提升一个数量级，精度足够分档"""
    im = Image.open(path)
    im.draft("RGB", (160, 160))
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    return float(y.mean())


def main():
    files = sorted(f for f in os.listdir(TARGET_DIR)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print("=" * 66)
    print(f"统计目录: {TARGET_DIR}")
    print(f"图片数量: {len(files)}")
    print("=" * 66)

    t0 = time.time()
    vals, names = [], []
    for i, f in enumerate(files, 1):
        v = mean_luma(os.path.join(TARGET_DIR, f))
        vals.append(v)
        names.append(f)
        if i % 1000 == 0:
            print(f"  ... 已处理 {i}/{len(files)}  用时 {time.time()-t0:.0f}s")
    vals = np.array(vals)
    dt = time.time() - t0

    print("")
    print("-" * 66)
    print("亮度统计（0-255）")
    print("-" * 66)
    print(f"  平均   {vals.mean():.1f}")
    print(f"  中位数 {np.median(vals):.1f}")
    print(f"  标准差 {vals.std():.1f}")
    print(f"  最小   {vals.min():.1f}   ({names[int(vals.argmin())]})")
    print(f"  最大   {vals.max():.1f}   ({names[int(vals.argmax())]})")
    for q in (1, 5, 25, 50, 75, 95, 99):
        print(f"  P{q:<2d}    {np.percentile(vals, q):.1f}")

    print("")
    print("-" * 66)
    print("分档统计")
    print("-" * 66)
    for lo, hi, label in BINS:
        n = int(((vals >= lo) & (vals < hi)).sum())
        pct = n / len(vals) * 100
        bar = "#" * int(pct / 2)
        print(f"  {label:<10s} [{lo:3d},{hi if hi < 256 else 'max'}): "
              f"{n:5d} 张  {pct:5.2f}%  {bar}")

    # 最暗的样本
    order = np.argsort(vals)
    print("")
    print("-" * 66)
    print("最暗的 10 张")
    print("-" * 66)
    for idx in order[:10]:
        print(f"  {names[idx]:<18s} 亮度 {vals[idx]:.1f}")

    # 出图
    fig = plt.figure(figsize=(13, 5.6))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.hist(vals, bins=60, range=(0, 255), color="#85B7EB",
             edgecolor="#185FA5", linewidth=0.4)
    ax1.axvline(vals.mean(), color="#A32D2D", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("mean luma (0-255)")
    ax1.set_ylabel("number of images")
    ax1.set_title(f"Brightness distribution  n={len(vals)}  "
                  f"mean={vals.mean():.1f}", fontsize=11)
    for lo, hi, label in BINS:
        ax1.axvspan(lo, min(hi, 255), alpha=0.06,
                    color="#A32D2D" if lo < 60 else "#3B6D11")
    ax1.text(15, ax1.get_ylim()[1] * 0.92, "night\n<30", fontsize=9,
             color="#A32D2D", ha="center")
    ax1.text(105, ax1.get_ylim()[1] * 0.92, "daytime", fontsize=9,
             color="#3B6D11", ha="center")

    ax2 = fig.add_subplot(1, 2, 2)
    S = 180
    grid = np.zeros((2 * S, 3 * S, 3), dtype=np.uint8)
    for k, idx in enumerate(order[:6]):
        im = Image.open(os.path.join(TARGET_DIR, names[idx])).convert("RGB")
        im = im.resize((S, S), Image.BILINEAR)
        r, c = divmod(k, 3)
        grid[r * S:(r + 1) * S, c * S:(c + 1) * S] = np.asarray(im)
    ax2.imshow(grid)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("the 6 darkest samples  "
                  f"(luma {vals[order[0]]:.0f} ~ {vals[order[5]]:.0f})",
                  fontsize=11)

    fig.tight_layout()
    out = os.path.join(OUT_DIR, "brightness_stats.png")
    fig.savefig(out, dpi=110)
    print("")
    print(f"图表已保存: {out}")
    print(f"总用时 {dt:.0f} 秒")
    print("=" * 66)


if __name__ == "__main__":
    main()
