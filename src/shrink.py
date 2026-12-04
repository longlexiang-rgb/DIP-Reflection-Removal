# -*- coding: utf-8 -*-
"""
第 ③④⑤ 步：梯度域收缩 → 泊松重建 → 细节回填与亮度归一
（对应 docs/PIPELINE.md 第 2 步 ③④⑤）
"""
import numpy as np
import cv2

from .utils import gradient, poisson_reconstruct


def shrink_gradient(gx, gy, S, gamma=1.5):
    """
    按 S 逐像素削弱梯度。

        w = 1 − S^gamma
        g' = g · w

    S 大（反射强）的地方削得狠；S 小的地方几乎不动。
    gamma > 1 时权重曲线更陡，弱反射区受影响更小。
    """
    w = 1.0 - np.clip(S, 0.0, 1.0) ** gamma
    return gx * w, gy * w


def add_back_detail(T, Y_lin, S, sigma=2.0, beta=0.5):
    """
    细节回填：削弱梯度会连带削掉真实高频，结果偏"肉"。
    用 原图 − 高斯低通 取回高频，按 (1−S) 的权重补回反射弱的区域。
    """
    detail = Y_lin - cv2.GaussianBlur(np.ascontiguousarray(Y_lin, np.float32),
                                      (0, 0), sigma)
    return T + beta * detail * (1.0 - S)


def remove_reflection(Y_lin, S, gamma=1.5, detail_sigma=2.0,
                      detail_beta=0.5, return_debug=False):
    """
    完整去反射流程（③④⑤），输入线性亮度，输出线性亮度。

    返回 T_lin；若 return_debug=True，额外返回中间量字典。
    """
    # ③ 梯度收缩
    gx, gy = gradient(Y_lin)
    gxs, gys = shrink_gradient(gx, gy, S, gamma=gamma)

    # ④ 泊松重建（零均值解，绝对亮度稍后补）
    T = poisson_reconstruct(gxs, gys, mean_ref=None)

    # ⑤ 细节回填
    T = add_back_detail(T, Y_lin, S, sigma=detail_sigma, beta=detail_beta)

    # 亮度归一：反射被拿掉后整体应变暗，目标均值按 (1−S) 估计
    target_mean = float(np.mean(Y_lin * (1.0 - S)))
    T = T - float(np.mean(T)) + target_mean

    T = np.clip(T, 0.0, None)

    if return_debug:
        debug = {
            "gx": gx, "gy": gy, "gx_shrunk": gxs, "gy_shrunk": gys,
            "target_mean": target_mean,
        }
        return T, debug
    return T
