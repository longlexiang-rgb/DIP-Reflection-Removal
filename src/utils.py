# -*- coding: utf-8 -*-
"""
通用图像算子。

对应 docs/PIPELINE.md：
    box_filter / guided_filter   → 第 ② 步的后处理
    gradient / divergence        → 第 ③ 步与第 ④ 步
    poisson_reconstruct          → 第 ④ 步（DCT 频域求解）

所有函数都假定输入是 float32，范围不作假设（亮度 0~1，梯度可为负）。
"""
import numpy as np
import cv2
from scipy.fft import dctn, idctn


def box_filter(img, r):
    """半径 r 的均值滤波。边界用 BORDER_REFLECT，避免图像四周变暗。"""
    k = 2 * r + 1
    return cv2.blur(np.ascontiguousarray(img, dtype=np.float32), (k, k),
                    borderType=cv2.BORDER_REFLECT)


def guided_filter(guide, src, r=8, eps=1e-3):
    """
    引导滤波（He et al. 2010），保边平滑。

    思路：在局部窗口内假设输出是引导图的线性函数  q = a·I + b，
    最小化 (q − p)² 得到闭式解。因为 a 由窗口内的方差决定，
    平坦区域 a≈0（输出趋近平滑），边缘处 a≈1（保留梯度），故能保边。

    参数
        guide : 引导图（此处用线性亮度 Y）
        src   : 待平滑的图（此处用 S）
        r     : 窗口半径
        eps   : 正则项，越大越平滑
    """
    g = np.asarray(guide, np.float32)
    p = np.asarray(src, np.float32)

    mean_g = box_filter(g, r)
    mean_p = box_filter(p, r)
    corr_gp = box_filter(g * p, r)
    corr_gg = box_filter(g * g, r)

    var_g = corr_gg - mean_g * mean_g
    cov_gp = corr_gp - mean_g * mean_p

    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g

    return box_filter(a, r) * g + box_filter(b, r)


def gradient(img):
    """
    前向差分梯度，返回 (gx, gy)，与输入同尺寸。

    gx[i,j] = img[i, j+1] − img[i, j]
    gy[i,j] = img[i+1, j] − img[i, j]
    最后一行/列取 0（没有右邻居/下邻居）。
    """
    img = np.asarray(img, np.float32)
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, :-1] = img[:, 1:] - img[:, :-1]
    gy[:-1, :] = img[1:, :] - img[:-1, :]
    return gx, gy


def divergence(gx, gy):
    """
    gradient 的伴随算子（前向差分的转置）。

    泊松方程需要 div(∇T) = ∇ᵀ∇T，这里的离散形式必须与 gradient()
    严格配对，否则重建结果会出现整体偏移。
    """
    gx = np.asarray(gx, np.float32)
    gy = np.asarray(gy, np.float32)
    d = np.zeros_like(gx)
    d[:, 0] = gx[:, 0]
    d[:, 1:] = gx[:, 1:] - gx[:, :-1]
    d[0, :] += gy[0, :]
    d[1:, :] += gy[1:, :] - gy[:-1, :]
    return d


def poisson_reconstruct(gx, gy, mean_ref=None):
    """
    在最小二乘意义下求 T，使 ∇T 最接近给定的 (gx, gy)。

        等价于解 ∇²T = div(g)

    用 DCT 在频域一步求解（Neumann 边界自然满足）。
    离散拉普拉斯在 DCT 域的特征值是
        λ(k,l) = 2cos(πk/H) − 2 + 2cos(πl/W) − 2
    注意 λ(0,0) = 0，对应"整体亮度"这个自由度，方程本身无法确定，
    因此把它置零后由 mean_ref 补回绝对亮度。
    """
    div = divergence(gx, gy)
    H, W = div.shape

    ky = 2.0 * np.cos(np.pi * np.arange(H) / H) - 2.0
    kx = 2.0 * np.cos(np.pi * np.arange(W) / W) - 2.0
    denom = ky[:, None] + kx[None, :]
    denom[0, 0] = 1.0

    f = dctn(div.astype(np.float64), type=2, norm="ortho")
    T = idctn(f / denom, type=2, norm="ortho").astype(np.float32)
    T[0, 0] = 0.0

    if mean_ref is not None:
        T += float(np.mean(mean_ref)) - float(np.mean(T))
    return T


def self_test_poisson(shape=(128, 160), seed=0):
    """自检：对一张已知图像求梯度后重建，应能还原它（差一个常数）"""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), 6)
    gx, gy = gradient(base)
    rec = poisson_reconstruct(gx, gy, mean_ref=base)
    err = float(np.abs(rec - base).mean())
    return err
