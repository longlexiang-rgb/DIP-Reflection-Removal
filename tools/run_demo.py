# -*- coding: utf-8 -*-
r"""
演示：在一张验证图上跑完 ①→⑤，并输出中间结果与验收指标。

用法:
    D:\py\python.exe tools\run_demo.py
    D:\py\python.exe tools\run_demo.py val_0007.jpg
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import preprocess as pp
from src import reflection_map as rm
from src import shrink as sh
from src.utils import gradient, self_test_poisson

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE = r"D:\大三上\数字图像处理\data\OpenRR-5k"
OUT_DIR = os.path.join(BASE, "_check")
os.makedirs(OUT_DIR, exist_ok=True)


def psnr(a, b, crop=4):
    """官方协议：裁掉四周 4 像素再算"""
    a = a[crop:-crop, crop:-crop]
    b = b[crop:-crop, crop:-crop]
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def show(ax, img, title, cmap=None, vmin=None, vmax=None):
    ax.imshow(np.clip(img, 0, 1) if cmap is None else img,
              cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "val_0001.jpg"

    print("=" * 68)
    print(f"样本: {name}")
    print("=" * 68)

    err = self_test_poisson()
    print(f"[自检] 泊松重建往返误差 = {err:.2e}"
          f"  ({'通过' if err < 1e-3 else '异常，需排查'})")

    # ---------- ① 分解 ----------
    d = pp.decompose(os.path.join(BASE, "val", "blended", name))
    gt = pp.decompose(os.path.join(BASE, "val", "transmission", name))
    Y, Cb, Cr = d["Y_lin"], d["Cb"], d["Cr"]
    Y_gt = gt["Y_lin"]

    print("")
    print("-" * 68)
    print("第 ① 步  线性化")
    print("-" * 68)
    print(f"  sRGB 亮度均值      {np.mean(d['rgb_srgb']):.4f}")
    print(f"  解码后光强均值     {np.mean(Y):.4f}   (全校 5000 张约为 0.22)")
    print(f"  解码后范围         [{Y.min():.4f}, {Y.max():.4f}]")

    # 用 GT 反解透射率
    alpha = float(np.sum(Y * Y_gt) / (np.sum(Y_gt * Y_gt) + 1e-12))
    print(f"  最小二乘透射率 α   {alpha:.4f}")

    # ---------- ② 反射强度图 ----------
    S, F = rm.reflection_map(d["rgb_srgb"], Y)
    target = rm.reflection_target(Y, Y_gt, alpha=alpha)

    corr = float(np.corrcoef(S.ravel(), target.ravel())[0, 1])
    print("")
    print("-" * 68)
    print("第 ② 步  反射强度图 S")
    print("-" * 68)
    print(f"  S 均值 {S.mean():.3f}  中位数 {np.median(S):.3f}  "
          f"范围 [{S.min():.3f}, {S.max():.3f}]")
    print(f"  与真实反射占比的相关系数 = {corr:+.3f}   "
          f"({'达到 0.5 门限' if corr > 0.5 else '未达门限，需调权重'})")

    # ---------- ③④⑤ ----------
    T, dbg = sh.remove_reflection(Y, S, return_debug=True)
    gx, gy = dbg["gx"], dbg["gy"]
    gxs, gys = dbg["gx_shrunk"], dbg["gy_shrunk"]

    mag_before = np.hypot(gx, gy)
    mag_after = np.hypot(gxs, gys)
    hi = S > 0.6
    lo = S < 0.3
    drop_hi = 1.0 - mag_after[hi].mean() / (mag_before[hi].mean() + 1e-9)
    drop_lo = 1.0 - mag_after[lo].mean() / (mag_before[lo].mean() + 1e-9)

    print("")
    print("-" * 68)
    print("第 ③ 步  梯度收缩")
    print("-" * 68)
    print(f"  高反射区(S>0.6) 梯度削减 {drop_hi*100:5.1f}%   (目标 >60%)")
    print(f"  背景区  (S<0.3) 梯度削减 {drop_lo*100:5.1f}%   (目标 <15%)")

    # ---------- 合成并评估 ----------
    out = pp.recompose(T, Cb, Cr)
    base_psnr = psnr(d["rgb_srgb"], gt["rgb_srgb"])
    ours_psnr = psnr(out, gt["rgb_srgb"])

    print("")
    print("-" * 68)
    print("结果评估（已按官方协议裁边 4 像素）")
    print("-" * 68)
    print(f"  基线（输入直接当输出） PSNR = {base_psnr:.3f} dB")
    print(f"  本方法               PSNR = {ours_psnr:.3f} dB   "
          f"({ours_psnr - base_psnr:+.3f} dB)")
    print(f"  结论: {'优于基线' if ours_psnr > base_psnr else '低于基线，需排查'}")

    # ---------- 出图 ----------
    R_true = Y - alpha * Y_gt
    gain = 4.0
    fig, ax = plt.subplots(2, 4, figsize=(17, 8.4))

    show(ax[0, 0], d["rgb_srgb"], "input (blended)")
    show(ax[0, 1], gt["rgb_srgb"], "ground truth")
    show(ax[0, 2], np.clip(R_true * gain, 0, 1),
         f"true reflection layer  (x{gain:.0f})", cmap="gray")
    show(ax[0, 3], S, f"our S map   corr={corr:+.2f}", cmap="inferno", vmin=0, vmax=1)
    show(ax[1, 0], mag_before, "|grad| before", cmap="gray",
         vmin=0, vmax=np.percentile(mag_before, 99))
    show(ax[1, 1], mag_after, "|grad| after", cmap="gray",
         vmin=0, vmax=np.percentile(mag_before, 99))
    show(ax[1, 2], out, f"result   PSNR {ours_psnr:.2f} dB")
    diff = np.abs(out - gt["rgb_srgb"]).mean(axis=2)
    show(ax[1, 3], diff, "abs error", cmap="magma", vmin=0, vmax=0.15)

    fig.suptitle(f"{name}   baseline {base_psnr:.2f} dB  ->  ours {ours_psnr:.2f} dB",
                 fontsize=12)
    fig.tight_layout()
    dst = os.path.join(OUT_DIR, "stage123_demo.png")
    fig.savefig(dst, dpi=100)
    print("")
    print(f"可视化已保存: {dst}")
    print("=" * 68)


if __name__ == "__main__":
    main()
