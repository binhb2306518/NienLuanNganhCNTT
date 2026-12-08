"""
src/traffic_light.py - Nhan dien trang thai den tin hieu giao thong
====================================================================
Dự án: Hệ thống Tự động Phát hiện Phương tiện Vi phạm Đèn Tín hiệu Giao thông
Sinh viên: Nguyễn Thanh Bình - B2306518 - CT466E - ĐH Cần Thơ

Mục đích:
    Xác định chính xác trạng thái tín hiệu của đèn giao thông (ĐỎ, VÀNG, XANH)
    tại nút giao. Cung cấp 2 phương thức tiếp cận:
      1. Phân tích không gian màu HSV trên vùng quan sát ROI cố định (tối ưu, nhẹ).
      2. Suy luận đối tượng qua YOLO detector/classifier (linh hoạt với camera di chuyển).
    Tích hợp bộ lọc làm mịn thời gian (Temporal Majority Voting) để loại bỏ hiện tượng
    nhấp nháy do tần số quét màn trập camera ngoài trời.

Input:
    - Frame ảnh numpy.ndarray (H, W, 3) BGR.
    - Vùng ROI định dạng pixel (x1, y1, x2, y2) hoặc chuẩn hóa [0.0, 1.0].

Output:
    - TrafficLightResult: Chứa trạng thái (LightState), độ tin cậy và phân bố tỉ lệ màu.
"""

from __future__ import annotations
import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

logger = logging.getLogger("TrafficLight")


class LightState(str, Enum):
    """Trạng thái tín hiệu đèn giao thông chuẩn."""
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"


@dataclass
class TrafficLightResult:
    """
    Kết quả phân tích trạng thái đèn tín hiệu tại một khung hình.

    Attributes:
        state (LightState): Trạng thái xác định (RED, YELLOW, GREEN, UNKNOWN).
        confidence (float): Độ tin cậy ước lượng [0.0, 1.0].
        box (Optional[List[int]]): Tọa độ vùng đèn xét pixel [x1, y1, x2, y2].
        method (str): Phương pháp ("hsv" hoặc "yolo_cls").
        color_ratios (Dict[str, float]): Tỉ lệ diện tích màu phát hiện trong ROI.
    """
    state: LightState
    confidence: float
    box: Optional[List[int]] = None
    method: str = "hsv"
    color_ratios: Dict[str, float] = field(default_factory=dict)


class TrafficLightClassifier:
    """
    Bộ phân loại trạng thái đèn tín hiệu bằng giải thuật phân tích màu sắc HSV.

    Hỗ trợ:
      - 2 dải Hue cho màu Đỏ (đặc thù không gian hình trụ HSV bao quanh 0/180).
      - ROI chuẩn hóa [0.0, 1.0] tự động nhân theo độ phân giải frame đầu vào.
      - Bộ đệm lịch sử N frame để lọc nhiễu nhấp nháy đèn (flickering).

    Args:
        roi (Optional[Union[Tuple[int, int, int, int], List[float]]]):
            Tọa độ vùng đèn. Có thể là pixel [x1, y1, x2, y2] hoặc chuẩn hóa [0.0 - 1.0].
        min_ratio (float): Tỉ lệ diện tích pixel màu tối thiểu để xác nhận tín hiệu.
        smoothing_window (int): Kích thước cửa sổ trượt làm mịn kết quả thời gian.
    """

    # Ngưỡng màu HSV chuẩn (H: 0-180, S: 0-255, V: 0-255) trong OpenCV
    RED_RANGES = [
        (np.array([0, 120, 70], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8)),
        (np.array([170, 120, 70], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8)),
    ]
    YELLOW_RANGE = (
        np.array([15, 120, 70], dtype=np.uint8),
        np.array([35, 255, 255], dtype=np.uint8),
    )
    GREEN_RANGE = (
        np.array([45, 100, 70], dtype=np.uint8),
        np.array([85, 255, 255], dtype=np.uint8),
    )

    def __init__(
        self,
        roi: Optional[Union[Tuple[int, int, int, int], List[float], Tuple[float, ...]]] = None,
        min_ratio: float = 0.03,
        smoothing_window: int = 5,
    ) -> None:
        self.roi = roi
        self.min_ratio = float(min_ratio)
        self.smoothing_window = max(1, int(smoothing_window))

        # Bộ đệm lưu trữ trạng thái gần nhất để làm mịn
        self._history_states: Deque[LightState] = deque(maxlen=self.smoothing_window)

    def _resolve_roi(self, frame_shape: Tuple[int, int, int]) -> Optional[Tuple[int, int, int, int]]:
        """Chuyển đổi ROI từ tọa độ chuẩn hóa sang tọa độ pixel thực tế."""
        if self.roi is None:
            return None

        h, w = frame_shape[:2]
        r = self.roi

        # Kiểm tra nếu tọa độ là chuẩn hóa [0.0, 1.0]
        if all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in r):
            x1 = int(r[0] * w)
            y1 = int(r[1] * h)
            x2 = int(r[2] * w)
            y2 = int(r[3] * h)
            return (max(0, x1), max(0, y1), min(w, x2), min(h, y2))

        # Tọa độ pixel thông thường
        return (int(r[0]), int(r[1]), int(r[2]), int(r[3]))

    def classify(
        self,
        frame: np.ndarray,
        custom_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> TrafficLightResult:
        """
        Phân loại trạng thái đèn tín hiệu từ khung hình.

        Args:
            frame: Ảnh numpy BGR kích thước (H, W, 3).
            custom_roi: Vùng hộp đèn tùy chọn do YOLO phát hiện [x1, y1, x2, y2].

        Returns:
            TrafficLightResult: Kết quả phân tích kèm trạng thái đã được làm mịn.
        """
        if custom_roi is not None:
            pixel_roi = custom_roi
        else:
            pixel_roi = self._resolve_roi(frame.shape)

        if pixel_roi is not None:
            x1, y1, x2, y2 = pixel_roi
            h_f, w_f = frame.shape[:2]
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w_f, int(x2)), min(h_f, int(y2))
            if x2 <= x1 or y2 <= y1:
                return TrafficLightResult(LightState.UNKNOWN, 0.0)
            roi_img = frame[y1:y2, x1:x2]
        else:
            roi_img = frame

        if roi_img.size == 0:
            return TrafficLightResult(LightState.UNKNOWN, 0.0)

        # Chuyển sang không gian màu HSV
        hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
        h_roi, w_roi = hsv.shape[:2]
        total_pixels = float(h_roi * w_roi)

        # Tạo mask lọc màu nhạy sáng ngoài trời (S >= 45, V >= 60)
        red_mask_1 = cv2.inRange(hsv, np.array([0, 45, 60], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
        red_mask_2 = cv2.inRange(hsv, np.array([165, 45, 60], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

        yellow_mask = cv2.inRange(hsv, np.array([13, 45, 60], dtype=np.uint8), np.array([38, 255, 255], dtype=np.uint8))
        green_mask = cv2.inRange(hsv, np.array([39, 45, 60], dtype=np.uint8), np.array([98, 255, 255], dtype=np.uint8))

        red_ratio = cv2.countNonZero(red_mask) / total_pixels
        yellow_ratio = cv2.countNonZero(yellow_mask) / total_pixels
        green_ratio = cv2.countNonZero(green_mask) / total_pixels

        # --- Phân tích kết hợp Không gian (Spatial Position): Top=Đỏ, Mid=Vàng, Bot=Xanh ---
        v_channel = hsv[:, :, 2]
        score_red = red_ratio * 4.0
        score_yellow = yellow_ratio * 4.0
        score_green = green_ratio * 4.0

        if h_roi >= 6:
            # 3 vùng phân bố theo chiều dọc của đèn giao thông chuẩn
            top_v = float(np.mean(v_channel[: h_roi // 3, :]))
            mid_v = float(np.mean(v_channel[h_roi // 3 : 2 * h_roi // 3, :]))
            bot_v = float(np.mean(v_channel[2 * h_roi // 3 :, :]))

            top_red_count = cv2.countNonZero(red_mask[: h_roi // 3, :])
            mid_yel_count = cv2.countNonZero(yellow_mask[h_roi // 3 : 2 * h_roi // 3, :])
            bot_grn_count = cv2.countNonZero(green_mask[2 * h_roi // 3 :, :])

            # Tăng trọng số nếu màu rơi trúng vị trí bóng đèn vật lý
            score_red += (top_red_count / max(1.0, float(h_roi // 3 * w_roi))) * 3.0
            score_yellow += (mid_yel_count / max(1.0, float(h_roi // 3 * w_roi))) * 3.0
            score_green += (bot_grn_count / max(1.0, float(h_roi // 3 * w_roi))) * 3.0

            # Bổ trợ độ sáng khi đèn bị chói sáng trắng
            if top_v > 140 and top_v > bot_v + 15:
                score_red += 0.25
            elif bot_v > 140 and bot_v > top_v + 15:
                score_green += 0.25
            elif mid_v > 140 and mid_v > top_v + 15 and mid_v > bot_v + 15:
                score_yellow += 0.25

        scores = {
            LightState.RED: score_red,
            LightState.YELLOW: score_yellow,
            LightState.GREEN: score_green,
        }
        best_state, best_score = max(scores.items(), key=lambda item: item[1])

        # Ngưỡng kích hoạt
        if best_score >= 0.08:
            raw_state = best_state
            raw_conf = min(best_score / 0.5, 1.0)
        else:
            raw_state = LightState.UNKNOWN
            raw_conf = 0.0

        # Cập nhật bộ đệm lịch sử
        self._history_states.append(raw_state)

        # Lấy trạng thái chiếm đa số (Majority Voting) trong cửa sổ trượt
        smoothed_state = self._get_majority_state()

        return TrafficLightResult(
            state=smoothed_state,
            confidence=raw_conf,
            box=list(pixel_roi) if pixel_roi else None,
            method="hsv",
            color_ratios={
                "red": round(red_ratio, 4),
                "yellow": round(yellow_ratio, 4),
                "green": round(green_ratio, 4),
            },
        )

    def _get_majority_state(self) -> LightState:
        """Thực hiện bầu cử đa số trên cửa sổ trượt gần nhất."""
        if not self._history_states:
            return LightState.UNKNOWN

        counts: Dict[LightState, int] = {}
        for s in self._history_states:
            counts[s] = counts.get(s, 0) + 1

        majority_state, _ = max(counts.items(), key=lambda item: item[1])
        return majority_state

    def reset(self) -> None:
        """Reset bộ đệm làm mịn trạng thái."""
        self._history_states.clear()
