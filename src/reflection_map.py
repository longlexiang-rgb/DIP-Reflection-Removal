# -*- coding: utf-8 -*-
"""
第 ② 步：估计反射强度图 S（对应 docs/PIPELINE.md 第 2 步 ②）

输入：线性亮度 Y_lin
输出：S ∈ [0,1]，逐像素表示"此处反射有多强"

四个特征全部是基础算子：
    局部亮度   —— 高斯滤波
    局部梯度   —— Sobel
    局部清晰度 —— 拉普拉斯响应的局部方差
    饱和度     —— RGB 通道的 (max-min)/max

融合方式：sigmoid(线性组合)，权重见 DEFAULT_WEIGHTS，可用数据标定替换。
"""
import numpy as np
import cv2

from .utils import guided_filter


# 初始权重（手工先验，后续可用 fit_weights 用数据拟合）
#   w0 偏置 | w1 亮度(+) | w2 梯度(-) | w3 清晰度(-) | w4 饱和度(-)
DEFAULT_WEIGHTS = dict(w0=0.0, w1=1.0, w2=-2.0, w3=-1.5, w4=-0.8)


def _gauss(x, sigma):
    return cv2.GaussianBlur(np.ascontiguousarray(x, np.float32), (0, 0), sigma)


def feature_luminance(Y_lin, sigma=15.0):
    """局部平均亮度：反射常让区域整体发白"""
    return _gauss(Y_lin, sigma)


def feature_gradient(Y_lin, sigma=8.0):
    """局部梯度能量：反射边缘弱，背景边缘强"""
    gx = cv2.Sobel(Y_lin, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(Y_lin, cv2.CV_32F, 0, 1, ksize=3)
    return _gauss(np.hypot(gx, gy), sigma)


def feature_sharpness(Y_lin, sigma=8.0):
    """
    局部清晰度 = 拉普拉斯响应的局部方差。
    清晰区域边缘多、响应强，方差大；离焦的反射区域响应弱而平，方差小。
    这也是相机自动对焦所用的经典判据。
    """
    lap = cv2.Laplacian(Y_lin, cv2.CV_32F, ksize=3)
    m1 = _gauss(lap, sigma)
    m2 = _gauss(lap * lap, sigma)
    return np.maximum(m2 - m1 * m1, 0.0)


def feature_saturation(rgb_srgb):
    """饱和度：反射多为灰白/淡蓝，饱和度偏低"""
    mx = rgb_srgb.max(axis=2)
    mn = rgb_srgb.min(axis=2)
    return (mx - mn) / (mx + 1e-6)


def robust_norm(x, lo=2.0, hi=98.0):
    """按分位数线性拉伸到 [0,1]，抵抗极端值"""
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    return np.clip((x - a) / (b - a + 1e-8), 0.0, 1.0)


def compute_features(rgb_srgb, Y_lin):
    """算出四个原始特征（未归一化）"""
    return {
        "lum": feature_luminance(Y_lin),
        "grad": feature_gradient(Y_lin),
        "sharp": feature_sharpness(Y_lin),
        "sat": feature_saturation(rgb_srgb),
    }


def reflection_map(rgb_srgb, Y_lin, weights=None, smooth=True):
    """
    计算反射强度图 S。

    返回 (S, F)：S 为 [0,1] 的图，F 为归一化后的四个特征（便于可视化排查）。
    """
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)

    raw = compute_features(rgb_srgb, Y_lin)
    F = {k: robust_norm(v) for k, v in raw.items()}

    z = (w["w0"] + w["w1"] * F["lum"] + w["w2"] * F["grad"]
         + w["w3"] * F["sharp"] + w["w4"] * F["sat"])
    S = 1.0 / (1.0 + np.exp(-z))

    if smooth:
        # 引导滤波：平滑 S 但保留物体边界，避免斑块状硬边
        S = guided_filter(Y_lin, S, r=12, eps=1e-3)

    return np.clip(S, 0.0, 1.0), F


def reflection_target(Y_lin, T_lin, alpha=1.0, sigma=12.0):
    """
    由 GT 反算"真实反射占比"，用于评估 S 的质量或拟合权重。

        target = 局部|R| / (局部|R| + 局部|T|)

    注意：这不是精确的物理量，只是一个可用于相关性检验的软标签。
    """
    R = Y_lin - alpha * T_lin
    eR = _gauss(np.abs(R), sigma)
    eT = _gauss(np.abs(T_lin), sigma)
    return np.clip(eR / (eR + eT + 1e-8), 0.0, 1.0)
