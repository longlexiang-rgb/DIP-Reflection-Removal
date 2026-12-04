# -*- coding: utf-8 -*-
"""
Li & Brown (CVPR 2014) 实现，按论文公式与作者发布的参考实现对齐。

重要经验（踩过的坑）
    1. 该算法是**为 sRGB（gamma 编码）域设计的**。论文与参考实现都在
       im2double 归一化后的 0~1 图像上工作，不做 gamma 解码。
       硬搬到线性光强域会因为固定阈值 1/β 与梯度尺度不匹配而失效
       （实测线性域 −3.2 dB，sRGB 域可 +1.7 dB）。
    2. 必须在 **RGB 三通道同时处理**。阈值判据是
       Σ_c |g_c| < 1/β，三通道一起才算；只处理 Y 通道等于把阈值提高了 3 倍，
       会把大量背景梯度误判为反射。
    3. 每轮必须把 L1 投影回 [0, I]，否则解会一路塌陷。

公式对照
    Eq.7  g_j = F_j·L1  if (F_j·L1)² > 1/β  else 0
    Eq.8  L1 = F⁻¹( [β·F(div g) + λ|F(f3)|²F(I)]
                    / [β(|F(f1)|²+|F(f2)|²) + λ|F(f3)|² + τ] )
    Eq.9  归一化常数 t，使 L1 + t ∈ [0, I]
"""
import numpy as np
from scipy.signal import convolve2d


def _zero_pad(image, shape, position="corner"):
    shape = np.asarray(shape, dtype=int)
    imshape = np.asarray(image.shape, dtype=int)
    if np.all(imshape == shape):
        return image
    dshape = shape - imshape
    pad_img = np.zeros(shape, dtype=image.dtype)
    idx, idy = np.indices(imshape)
    offx, offy = (dshape // 2) if position == "center" else (0, 0)
    pad_img[idx + offx, idy + offy] = image
    return pad_img


def psf2otf(psf, shape):
    """空间核 → 同尺寸频域响应（核中心平移到原点）"""
    inshape = psf.shape
    psf = _zero_pad(psf, shape, position="corner")
    for axis, axis_size in enumerate(inshape):
        psf = np.roll(psf, -int(axis_size / 2), axis=axis)
    return np.real_if_close(np.fft.fft2(psf))


def _imfilter(I, f):
    """循环边界卷积 + 索引对齐（与参考实现一致）"""
    m, n = f.shape
    M, N = I.shape
    if m == 1:
        order = list(range(1, N)) + [0]
        return (-convolve2d(I, f, mode="same", boundary="wrap"))[:, order]
    if n == 1:
        order = list(range(1, M)) + [0]
        return (-convolve2d(I, f, mode="same", boundary="wrap"))[order, :]
    return convolve2d(I, f, mode="same", boundary="wrap")


F1 = np.array([[1, -1]], dtype=float)
F2 = np.array([[1], [-1]], dtype=float)
F3 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=float)


def decompose(I, lam=10.0, thr=0.05, n_iter=3, verbose=False):
    """
    I : H×W×C（或 H×W）的 sRGB 图像，取值 0~1
    返回 (L1, L2)：背景层与反射层，与输入同形状、同域
    """
    I = np.asarray(I, dtype=np.float64)
    squeeze = (I.ndim == 2)
    if squeeze:
        I = I[..., None]
    H, W, D = I.shape

    otf1 = psf2otf(F1, (H, W))
    otf2 = psf2otf(F2, (H, W))
    otf3 = psf2otf(F3, (H, W))

    D1 = np.abs(otf3) ** 2
    D2 = np.abs(otf1) ** 2 + np.abs(otf2) ** 2
    D1 = np.repeat(D1[:, :, None], D, axis=2)
    D2 = np.repeat(D2[:, :, None], D, axis=2)

    F_I = np.fft.fft2(I, axes=(0, 1))
    Num1 = lam * D1 * F_I

    eps = 1e-16
    L1 = I.copy()
    lb = np.zeros_like(I)
    ub = I.copy()

    for it in range(1, n_iter + 1):
        beta = (2 ** (it - 1)) / thr
        denom = lam * D1 + beta * D2 + eps

        # ---- Eq.7：三通道联合判定阈值 ----
        gx = np.stack([-_imfilter(L1[:, :, c], F1) for c in range(D)], axis=2)
        gy = np.stack([-_imfilter(L1[:, :, c], F2) for c in range(D)], axis=2)

        mag_x = np.sum(np.abs(gx), axis=2, keepdims=True)
        mag_y = np.sum(np.abs(gy), axis=2, keepdims=True)
        gx = np.where(mag_x < 1.0 / beta, 0.0, gx)
        gy = np.where(mag_y < 1.0 / beta, 0.0, gy)

        # ---- g 的散度 ----
        N2 = np.zeros_like(gx)
        N2[:, 0, :] += gx[:, -1, :] - gx[:, 0, :]
        N2[:, 1:, :] += -np.diff(gx, axis=1)
        N2[0, :, :] += gy[-1, :, :] - gy[0, :, :]
        N2[1:, :, :] += -np.diff(gy, axis=0)

        F_L1 = (Num1 + beta * np.fft.fft2(N2, axes=(0, 1))) / denom
        L1 = np.real(np.fft.ifft2(F_L1, axes=(0, 1)))

        # ---- Eq.9：逐通道求平移量，使解落回 [0, I] ----
        for c in range(D):
            ch = L1[:, :, c]
            for _ in range(500):
                dt = (ch[ch < lb[:, :, c]].sum()
                      + ch[ch > ub[:, :, c]].sum()) * 2.0 / ch.size
                ch = ch - dt
                if abs(dt) < 1.0 / ch.size:
                    break
            L1[:, :, c] = ch

        L1 = np.clip(L1, lb, ub)

        if verbose:
            print(f"    iter {it}/{n_iter}  beta={beta:6.1f}  "
                  f"阈值={1.0/beta:.4f}  "
                  f"mean|g|={(np.abs(gx).mean() + np.abs(gy).mean()) / 2:.5f}  "
                  f"L1 mean={L1.mean():.4f}")

    L2 = I - L1
    if squeeze:
        return L1[..., 0].astype(np.float32), L2[..., 0].astype(np.float32)
    return L1.astype(np.float32), L2.astype(np.float32)
