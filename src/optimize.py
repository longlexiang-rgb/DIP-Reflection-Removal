# -*- coding: utf-8 -*-
"""
路线 B：能量函数 + 交替优化（严格约束 R = I − T）

能量函数
    E(T) = ‖∇T‖₀  +  λ·‖∇(I − T)‖²
             ↑              ↑
      规则一：T 稀疏    规则二：R = I−T 平滑

两个约束互相牵制：
    把背景强边分给 R → 违反规则二（R 变锐利）
    把反射渐变分给 T → 违反规则一（T 变稠密）
所以最优解会自动完成分离，不需要任何分类器。

求解：半二次分裂（HQS）+ beta 渐进
    min_{T,u}  β‖∇T − u‖² + ‖u‖₀ + λ‖∇I − ∇T‖²
      · u 步：u = hard(∇T, τ)
      · T 步：对 T 求导得
              (β+λ)·(−∇²)T = β·div(u) + λ·(−∇²)I
        在 DCT 域即逐频率相除。

关键：β 必须从 1 左右逐步增大到数百（continuation）。
    固定大 β 会让 T 一步跳到错误位置、迭代来回震荡；
    渐进增大则能让 u 逐渐贴合真实梯度，稳定收敛。
"""
import numpy as np
import cv2
from scipy.fft import dctn, idctn

from .utils import gradient, divergence


def _laplacian_eig(H, W):
    """DCT 域下 −∇² 的特征值（非负）"""
    ky = 2.0 - 2.0 * np.cos(np.pi * np.arange(H) / H)
    kx = 2.0 - 2.0 * np.cos(np.pi * np.arange(W) / W)
    return ky[:, None] + kx[None, :]


def hard_threshold(x, t):
    """L0 近似：|x| ≤ t 归零，否则原样保留"""
    return np.where(np.abs(x) > t, x, 0.0)


def decompose(Y_lin, keep_ratio=25.0, lam=1.0, beta0=1.0, growth=1.5,
              iters=15, detail_beta=0.0, verbose=False):
    """
    把线性亮度 Y 分解为 T（背景）与 R（反射），返回 (T, R, history)。

    参数
        keep_ratio  : 保留多少百分比的梯度（按分位数自动定阈值）。
                      固定绝对阈值在不同图像上完全不可比，必须用分位数。
        lam         : 规则二权重，越大 T 越接近原图
        beta0/growth: HQS 惩罚的初值与增长倍率
        detail_beta : 细节回填强度。纯优化会过度平滑，
                      把原图高频按"背景区"掩膜补回一部分（0 表示不回填）
    """
    Y = np.asarray(Y_lin, np.float32)
    H, W = Y.shape
    lp = _laplacian_eig(H, W)
    lp_safe = lp.copy()
    lp_safe[0, 0] = 1.0

    Y_hat = dctn(Y.astype(np.float64), type=2, norm="ortho")
    T = Y.copy()
    beta = float(beta0)
    history = []
    tau = None

    for it in range(iters):
        # ---- u 步：按分位数定阈值，稀疏化 T 的梯度 ----
        gx, gy = gradient(T)
        if tau is None:
            mag = np.hypot(gx, gy)
            tau = float(np.percentile(mag, 100.0 - keep_ratio))
            if verbose:
                print(f"    自适应阈值 tau = {tau:.5f}"
                      f"（保留最强 {keep_ratio:.0f}% 的梯度）")
        ux = hard_threshold(gx, tau)
        uy = hard_threshold(gy, tau)

        # ---- T 步 ----
        rhs = beta * divergence(ux, uy)
        rhs_hat = dctn(rhs.astype(np.float64), type=2, norm="ortho") \
            + lam * lp * Y_hat
        denom = (beta + lam) * lp_safe
        T_hat = rhs_hat / denom
        T_hat[0, 0] = Y_hat[0, 0]
        T = idctn(T_hat, type=2, norm="ortho").astype(np.float32)

        beta *= growth

        tv_t = float(np.mean(np.hypot(*gradient(T))))
        tv_r = float(np.mean(np.hypot(*gradient(Y - T))))
        history.append((tv_t, tv_r, beta))
        if verbose:
            print(f"    iter {it + 1:2d}/{iters}   beta={beta:7.1f}   "
                  f"mean|∇T|={tv_t:.4f}   mean|∇R|={tv_r:.4f}")

    # ---- 细节回填：只补在"被判为背景"的区域 ----
    if detail_beta > 0:
        detail = Y - cv2.GaussianBlur(Y, (0, 0), 2.0)
        bg_mask = (np.hypot(*gradient(T)) > 0).astype(np.float32)
        bg_mask = cv2.GaussianBlur(bg_mask, (0, 0), 3.0)
        T = T + detail_beta * detail * bg_mask
        if verbose:
            print(f"    细节回填：补在 {bg_mask.mean() * 100:.1f}% 的像素上")

    T = np.clip(T, 0.0, None)
    R = Y - T
    return T, R, history
