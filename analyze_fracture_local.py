import numpy as np
import cv2
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
import math
import traceback
from scipy.ndimage import gaussian_filter
from PIL import Image
import sys


# ======================== 辅助函数 ========================

def calc_fracture_width_normal_direction(mask, pixel_to_mm=0.1, smooth_sigma=3, show_plot=True, step=20):
    """
    基于 mask 的裂缝法向测宽（含可视化）
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    h, w = mask_bin.shape

    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        return 0.0

    center_line_y = np.full(w, np.nan)
    top_y = np.full(w, np.nan)
    bottom_y = np.full(w, np.nan)
    for x in range(w):
        col_y = ys[xs == x]
        if len(col_y) > 0:
            top_y[x] = np.min(col_y)
            bottom_y[x] = np.max(col_y)
            center_line_y[x] = (top_y[x] + bottom_y[x]) / 2

    valid = ~np.isnan(center_line_y)
    if np.sum(valid) == 0:
        return 0.0
    center_line_y[valid] = gaussian_filter(center_line_y[valid], sigma=smooth_sigma)

    widths_px = bottom_y[valid] - top_y[valid]
    mean_width_px = np.nanmean(widths_px)
    mean_width_mm = mean_width_px * pixel_to_mm
    return mean_width_mm


def estimate_fracture_length(mask):
    """估算裂缝轮廓长度"""
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    max_contour = max(contours, key=cv2.contourArea)
    return float(cv2.arcLength(max_contour, True))


def fit_sine_to_mask(mask, width_px):
    """
    强制正弦周期 = width_px，按每列裂缝中点拟合 A, C, D
    返回 (A, B, C, D) 其中 B = 2π/width_px
    """
    mask = cv2.medianBlur((mask > 0).astype(np.uint8), 3)
    rows, cols = mask.shape
    x_points, y_points = [], []
    step = 3 if cols >= 60 else 1
    for x in range(0, cols, step):
        y_idx = np.where(mask[:, x] > 0)[0]
        if len(y_idx) > 0:
            x_points.append(x)
            y_points.append(float((y_idx.min() + y_idx.max()) / 2.0))
    if len(x_points) < 20:
        return None, None, None, None

    x_data = np.array(x_points, dtype=float)
    y_data = np.array(y_points, dtype=float)
    y_amp = float((y_data.max() - y_data.min()) / 2.0) or 1.0
    y_mean = float((y_data.max() + y_data.min()) / 2.0)

    # 固定 B = 2π / width_px
    B_fixed = 2.0 * math.pi / width_px

    def sine_fixed(x, A, C, D):
        return A * np.sin(B_fixed * x + C) + D

    # 初始猜测
    p0 = [y_amp, 0.0, y_mean]
    # 边界：A ∈ [0, rows], C ∈ [-π, π], D ∈ [0, rows]
    lower = [0, -math.pi, 0]
    upper = [rows, math.pi, rows]

    try:
        params, _ = curve_fit(sine_fixed, x_data, y_data, p0=p0, bounds=(lower, upper), maxfev=200000)
    except Exception:
        return None, None, None, None

    A, C, D = params
    return A, B_fixed, C, D


# ======================== 主分析函数 ========================

def analyze_fracture(mask_img,
                     borehole_diameter_mm=215.0,
                     depth_interval_m=6.0,
                     azimuth_ref=0.0,
                     show_width_plot=False):
    """
    裂缝综合分析（非 Web 版本）

    参数:
        mask_img: PIL Image 或 numpy 数组 (灰度二值图)
        borehole_diameter_mm: 井径 (mm)
        depth_interval_m: 图像对应的深度范围 (m)
        azimuth_ref: 方位角参考偏移 (°)
        show_width_plot: 是否显示宽度测量图

    返回:
        dict: 裂缝参数
    """
    if isinstance(mask_img, Image.Image):
        mask = np.array(mask_img)
    else:
        mask = np.asarray(mask_img)

    h_px, w_px = mask.shape
    if h_px == 0 or w_px == 0:
        raise ValueError("图像尺寸为零")

    # 实际物理尺寸
    image_height_mm = depth_interval_m * 1000.0
    image_width_mm = math.pi * borehole_diameter_mm

    px_per_mm_h = h_px / image_height_mm
    px_per_mm_w = w_px / image_width_mm
    px_area_per_mm2 = px_per_mm_h * px_per_mm_w

    # 二值化
    binary_mask = (mask > 0).astype(np.uint8)

    # ---- 面积 ----
    area_px = int(np.sum(binary_mask))
    area_mm2 = round(area_px / px_area_per_mm2, 2) if px_area_per_mm2 > 0 else 0.0

    # ---- 轮廓长度 ----
    length_px = estimate_fracture_length(binary_mask)
    avg_px_per_mm = (px_per_mm_h + px_per_mm_w) / 2 if (px_per_mm_h + px_per_mm_w) > 0 else 1.0
    length_mm = round(length_px / avg_px_per_mm, 2)

    # ---- 裂缝条数 ----
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fracture_count = len(contours)

    # ---- 正弦拟合（强制周期 = w_px） ----
    fit_result = fit_sine_to_mask(binary_mask, w_px)
    if fit_result[0] is None:
        # 拟合失败，返回基本信息
        return {
            "area_px": area_px,
            "area_mm2": area_mm2,
            "length_px": length_px,
            "length_mm": length_mm,
            "裂缝密度_FVDC": fracture_count,
            "裂缝视孔隙度_FVPA": round(area_mm2 / (image_height_mm * image_width_mm), 4),
            "A": None, "B": None, "C": None, "D": None,
            "倾角_deg": None, "倾向_deg": None, "走向_deg": None,
            "裂缝宽度_FVA": None, "裂缝长度_FVTL": None
        }

    A, B, C, D = fit_result  # B = 2π/w_px

    # ---- 倾角计算 ----
    # 实际振幅 (mm)
    A_real = A * px_per_mm_h  # A 是像素振幅
    # 视倾角: atan( 2*A_real / borehole_diameter_mm )
    apparent_dip_rad = math.atan(2.0 * abs(A_real) / borehole_diameter_mm)
    apparent_dip_deg = math.degrees(apparent_dip_rad)
    # 真倾角（垂直井近似）
    true_dip_deg = apparent_dip_deg

    # ---- 倾向计算 ----
    # 波谷位置 (sin 取 -1)
    # Bx + C = -π/2 + 2kπ, 取 k=0
    x_min = (-math.pi / 2 - C) / B
    # 映射到 [0, w_px)
    x_min_mod = x_min % w_px
    # 转换为方位角
    azimuth_deg = (x_min_mod / w_px) * 360.0 + azimuth_ref
    azimuth_deg = azimuth_deg % 360.0
    # 原代码有加180调整，这里保留
    if azimuth_deg >= 180:
        azimuth_deg -= 180
    else:
        azimuth_deg += 180
    dip_dir = azimuth_deg % 360.0

    strike = (dip_dir + 90) % 360.0

    # ---- 裂缝长度（沿拟合曲线） ----
    x_vals = np.linspace(0, w_px - 1, max(200, w_px))
    y_vals = A * np.sin(B * x_vals + C) + D
    diffs = np.sqrt(np.diff(x_vals) ** 2 + np.diff(y_vals) ** 2)
    FVTL_mm = round(np.sum(diffs) / avg_px_per_mm, 2)

    # ---- 裂缝宽度 ----
    pixel_to_mm = image_width_mm / w_px
    mean_width = calc_fracture_width_normal_direction(
        mask,
        pixel_to_mm=pixel_to_mm,
        show_plot=show_width_plot
    )
    FVA = round(mean_width, 3) if mean_width else 0.0
    # 若宽度为0，赋一个默认值（实际应用可调整）
    if FVA == 0:
        FVA = 2.0  # 示例值

    FVDC = fracture_count
    FVPA = round(area_mm2 / (image_height_mm * image_width_mm), 4)

    return {
        "area_px": area_px,
        "area_mm2": area_mm2,
        "length_px": length_px,
        "length_mm": length_mm,
        "A": round(float(A), 2),
        "B": round(float(B), 6),
        "C": round(float(C), 6),
        "D": round(float(D), 2),
        "倾角_deg": round(true_dip_deg, 2),
        "倾向_deg": round(dip_dir, 2),
        "走向_deg": round(strike, 2),
        "裂缝宽度_FVA": FVA,
        "裂缝长度_FVTL": FVTL_mm,
        "裂缝密度_FVDC": FVDC,
        "裂缝视孔隙度_FVPA": FVPA
    }


# ======================== 使用示例 ========================

if __name__ == "__main__":
    # 示例：从文件读取图像并分析
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        img_path = "crack_mask.png"  # 请替换为实际图像路径

    try:
        img = Image.open(img_path).convert("L")
        # 可在此调整井径、深度等参数
        result = analyze_fracture(
            img,
            borehole_diameter_mm=215.0,
            depth_interval_m=6.0,
            azimuth_ref=0.0,
            show_width_plot=False
        )
        print("分析结果：")
        for k, v in result.items():
            print(f"{k}: {v}")
    except Exception as e:
        print("错误:", traceback.format_exc())
