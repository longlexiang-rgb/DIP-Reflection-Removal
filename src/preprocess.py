# -*- coding: utf-8 -*-
"""
第 ① 步：线性化与色彩空间分解（对应 docs/PIPELINE.md 第 2 步 ①）

为什么要做：JPEG 里存的是 gamma 编码值，不是光强。
    I = T + R 这个加法只在光强域成立，所以必须先把图解码回线性光强。
    实测：原图均值 127.9 → 解码后应为 0.22 左右（校验点）。
"""
import numpy as np
import cv2

GAMMA = 2.2


def load_rgb(path):
    """
    读图 → RGB float32 [0,1]（sRGB 编码域）

    注意：cv2.imread 在 Windows 上不支持中文路径，必须用 imdecode 绕过。
    """
    buf = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr[:, :, ::-1].astype(np.float32) / 255.0


def save_rgb(path, rgb):
    """RGB float32 [0,1] → 存盘（BGR uint8），同样绕开中文路径"""
    b = np.clip(rgb, 0.0, 1.0)[:, :, ::-1] * 255.0
    ok, buf = cv2.imencode(".jpg", b.astype(np.uint8))
    if not ok:
        raise IOError(f"encode failed: {path}")
    buf.tofile(path)


def srgb_to_linear(x):
    """gamma 解码：存储值 → 线性光强"""
    return np.power(np.clip(x, 0.0, 1.0), GAMMA)


def linear_to_srgb(x):
    """gamma 编码：线性光强 → 存储值"""
    return np.power(np.clip(x, 0.0, 1.0), 1.0 / GAMMA)


def rgb_to_ycbcr(rgb):
    """
    RGB → YCbCr（BT.601 系数，输入输出均为 0~1）。
    Cb/Cr 以 0.5 为中性点。
    """
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.168736 * R - 0.331264 * G + 0.5 * B + 0.5
    Cr = 0.5 * R - 0.418688 * G - 0.081312 * B + 0.5
    return Y, Cb, Cr


def ycbcr_to_rgb(Y, Cb, Cr):
    """YCbCr → RGB，rgb_to_ycbcr 的逆变换"""
    cb = Cb - 0.5
    cr = Cr - 0.5
    R = Y + 1.402 * cr
    G = Y - 0.344136 * cb - 0.714136 * cr
    B = Y + 1.772 * cb
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def decompose(path):
    """
    完整第 ① 步：读图并拆成 线性亮度 + 色度。

    返回 dict:
        rgb_srgb : 原始 RGB（sRGB 编码域）
        Y_lin    : 线性亮度（后续所有算法的输入）
        Cb, Cr   : 色度，原样保留
    """
    rgb = load_rgb(path)
    Y_srgb, Cb, Cr = rgb_to_ycbcr(rgb)
    Y_lin = srgb_to_linear(Y_srgb)
    return {"rgb_srgb": rgb, "Y_lin": Y_lin, "Cb": Cb, "Cr": Cr}


def recompose(T_lin, Cb, Cr):
    """
    处理的逆过程：线性亮度 → 编码 → 与色度合并 → RGB
    """
    T_srgb = linear_to_srgb(T_lin)
    return ycbcr_to_rgb(T_srgb, Cb, Cr)
