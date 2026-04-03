import cv2
import numpy as np
import os
from typing import List, Tuple, Dict, Optional

class CVProject3:
    """
    Module hoàn chỉnh cho Bài tập lớn: Ghép ảnh toàn cảnh (Panorama)
    - ĐÃ SỬA indentation hoàn toàn
    - Bảo vệ chống tuple kp/des
    - Homography hoạt động bình thường
    """

    def __init__(self, image_paths: List[str]):
        self.image_paths: List[str] = image_paths
        self.color_images: List[np.ndarray] = []
        self.gray_images: List[np.ndarray] = []
        self.features: Dict[str, List[Tuple[List, np.ndarray]]] = {'SIFT': [], 'ORB': []}

    # ========================= BƯỚC 1: LOAD VÀ TIỀN XỬ LÝ =========================
    def load_and_preprocess(self, max_dim: int = 800) -> None:
        self.color_images.clear()
        self.gray_images.clear()
        self.features = {'SIFT': [], 'ORB': []}

        print("=== BƯỚC 1: Load & Preprocessing ===")
        for path in self.image_paths:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")

            h, w = img.shape[:2]
            scale = max_dim / max(h, w)
            if scale < 1.0:
                new_w, new_h = int(w * scale), int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

            self.color_images.append(img)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self.gray_images.append(gray)

            print(f"  ✓ {os.path.basename(path)} → shape: {gray.shape}")
        print(f"Hoàn thành: {len(self.color_images)} ảnh sẵn sàng.\n")

    # ========================= BƯỚC 2: TRÍCH XUẤT ĐẶC TRƯNG =========================
    def extract_features(self, method: str = 'SIFT') -> None:
        print(f"=== BƯỚC 2: Trích xuất đặc trưng ({method}) ===")
        if method == 'SIFT':
            detector = cv2.SIFT_create(nfeatures=2000)
        else:
            detector = cv2.ORB_create(nfeatures=2000)

        kps_des = []
        for idx, gray in enumerate(self.gray_images):
            kp, des = detector.detectAndCompute(gray, None)
            kps_des.append((kp, des))
            print(f"  Ảnh {idx+1}: {len(kp)} keypoints")
        self.features[method] = kps_des
        print(f"Hoàn thành {method} features.\n")

    # ========================= BƯỚC 3: SO KHỚP ĐẶC TRƯNG =========================
    @staticmethod
    def match_features(des1: np.ndarray, des2: np.ndarray, method: str) -> List:
        print(f"    → So khớp {method} giữa 2 ảnh...", end=" ")
        if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
            print("0 good matches (descriptors rỗng)")
            return []

        if method == 'SIFT':
            index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=50)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
        else:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        matches = matcher.knnMatch(des1, des2, k=2)
        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        print(f"{len(good_matches)} good matches")
        return good_matches

    # ========================= BƯỚC 4: ƯỚC LƯỢNG HOMOGRAPHY =========================
    @staticmethod
    def estimate_homography(kp_query, kp_train, matches) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(matches) < 4:
            return None, None

        # Xử lý triệt để: Đảm bảo kp_query và kp_train chắc chắn là list
        if isinstance(kp_query, tuple):
            # Nếu lỡ nhận vào cả (kp, des) thì bóc tách lấy kp
            if len(kp_query) == 2 and hasattr(kp_query[1], 'shape'):
                kp_query = kp_query[0]
            # Ép thẳng tuple keypoints sang list
            kp_query = list(kp_query)

        if isinstance(kp_train, tuple):
            if len(kp_train) == 2 and hasattr(kp_train[1], 'shape'):
                kp_train = kp_train[0]
            kp_train = list(kp_train)

        try:
            # Lấy tọa độ điểm
            src_pts = np.float32([kp_train[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_query[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)

            # Tính toán Homography
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            return H, mask
        except Exception as e:
            print(f"  Lỗi estimate_homography: {type(e).__name__} - {e}")
            return None, None

    # ========================= BƯỚC 5 & 6: GHÉP + BLENDING =========================
    def build_panorama(self, method: str = 'SIFT') -> np.ndarray:
        if method not in self.features or len(self.features[method]) == 0:
            self.extract_features(method)

        print(f"=== BƯỚC 5 & 6: Ghép panorama + Blending ({method}) ===")
        n = len(self.color_images)
        pairwise_h = []

        for i in range(1, n):
            left_item = self.features[method][i-1]
            right_item = self.features[method][i]

            kp_query = left_item[0] if isinstance(left_item, tuple) else left_item
            des_query = left_item[1] if isinstance(left_item, tuple) else None

            kp_train = right_item[0] if isinstance(right_item, tuple) else right_item
            des_train = right_item[1] if isinstance(right_item, tuple) else None

            matches = self.match_features(des_query, des_train, method)

            H, mask = self.estimate_homography(kp_query, kp_train, matches)

            # --- CHỐT CHẶN 1: KIỂM TRA CHỐNG BIẾN DẠNG ---
            if H is not None:
                # Nếu ma trận H làm biến dạng diện tích quá mức, loại bỏ nó
                det = np.linalg.det(H)
                if det < 0.05 or det > 20:
                    print(f"  Cảnh báo: Ma trận H gây biến dạng phi thực tế (det={det:.2f}) -> Bỏ qua")
                    H = None

            if H is None:
                print(f"  Cảnh báo: Homography thất bại giữa ảnh {i} và {i+1} → dùng Identity")
                H = np.eye(3, dtype=np.float32)
            else:
                inliers = np.sum(mask) if mask is not None else 0
                print(f"  → Homography OK (inliers: {inliers})")
            pairwise_h.append(H)

        # Cumulative homography
        cum_h = [np.eye(3, dtype=np.float32)]
        for H in pairwise_h:
            cum_h.append(cum_h[-1] @ H)

        # Tính kích thước canvas
        all_corners = []
        for i in range(n):
            h, w = self.color_images[i].shape[:2]
            corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32).reshape(-1, 1, 2)
            warped = cv2.perspectiveTransform(corners, cum_h[i])
            all_corners.append(warped)
        all_corners = np.concatenate(all_corners)

        # --- CHỐT CHẶN 2: BẢO VỆ CHỐNG TRÀN RAM (OOM) ---
        max_allowed_dim = 15000  # Giới hạn kích thước tối đa an toàn cho RAM
        min_x = max(int(np.min(all_corners[:, :, 0])), -max_allowed_dim)
        min_y = max(int(np.min(all_corners[:, :, 1])), -max_allowed_dim)
        max_x = min(int(np.max(all_corners[:, :, 0])), max_allowed_dim)
        max_y = min(int(np.max(all_corners[:, :, 1])), max_allowed_dim)

        canvas_w = max_x - min_x + 1
        canvas_h = max_y - min_y + 1

        if canvas_w > max_allowed_dim or canvas_h > max_allowed_dim:
            print(f"  [!] Canvas quá lớn ({canvas_w}x{canvas_h}). Ép về ngưỡng an toàn để tránh tràn RAM...")
            canvas_w = min(canvas_w, max_allowed_dim)
            canvas_h = min(canvas_h, max_allowed_dim)

        print(f"  Khởi tạo canvas kích thước: {canvas_w} x {canvas_h}")
        panorama = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        for i in range(n):
            try:
                H_shift = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32) @ cum_h[i]
                warped = cv2.warpPerspective(self.color_images[i], H_shift, (canvas_w, canvas_h))

                gray_warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(gray_warped, 1, 255, cv2.THRESH_BINARY)
                mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

                alpha = 0.5
                blended = cv2.addWeighted(panorama, 1 - alpha, warped, alpha, 0)
                panorama = np.where(mask == 0, panorama, blended).astype(np.uint8)

                print(f"  Đã warp & blend ảnh {i+1}/{n}")
            except Exception as e:
                print(f"  Lỗi khi warp ảnh {i+1}: {e}")

        print(f"Panorama {method} hoàn thành (kích thước: {panorama.shape})\n")
        return panorama

    # ========================= CHẠY TOÀN BỘ PIPELINE =========================
    def run(self, output_dir: str = "results") -> None:
        os.makedirs(output_dir, exist_ok=True)
        self.load_and_preprocess()

        for method in ['SIFT', 'ORB']:
            panorama = self.build_panorama(method)
            out_path = os.path.join(output_dir, f"panorama_{method}.jpg")
            cv2.imwrite(out_path, panorama)
            print(f" Đã lưu: {out_path}")

        print("HOÀN THÀNH ")