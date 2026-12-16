from pathlib import Path
import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """4 noktayı [sol-üst, sağ-üst, sağ-alt, sol-alt] sırasına dizer."""
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def _find_square_in_corner_roi(roi_gray: np.ndarray) -> tuple[float, float] | None:
    """Köşe bölgesinde (ROI) siyah kare işaretçinin merkez koordinatını (x, y) döndürür."""
    rh, rw = roi_gray.shape
    if rh < 10 or rw < 10:
        return None

    blurred = cv2.GaussianBlur(roi_gray, (5, 5), 0)
    roi_area = float(rh * rw)

    best_score = -1.0
    best_center: tuple[float, float] | None = None

    for pct in (8, 14, 20, 28, 36):
        cutoff = float(np.percentile(blurred, pct))
        _, mask = cv2.threshold(blurred, cutoff, 255, cv2.THRESH_BINARY_INV)
        mask = mask.astype(np.uint8)

        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < roi_area * 0.0015 or area > roi_area * 0.30:
                continue

            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw < 5 or ch < 5:
                continue

            aspect = cw / float(ch)
            if not (0.50 <= aspect <= 2.0):
                continue

            box_area = float(cw * ch)
            extent = area / box_area
            fill = cv2.countNonZero(mask[y : y + ch, x : x + cw]) / box_area
            squareness = 1.0 - min(abs(1.0 - aspect), 1.0)

            if extent >= 0.45 and fill >= 0.35:
                size_bonus = min(area / (roi_area * 0.02), 2.5)
                score = (squareness * 2.5) + (extent * 1.5) + (fill * 1.5) + size_bonus
                if score > best_score:
                    best_score = score
                    best_center = (x + cw / 2.0, y + ch / 2.0)

        if best_center is not None:
            return best_center

    return None


def find_corner_markers(gray: np.ndarray) -> np.ndarray | None:
    """Formun 4 köşesindeki siyah kare işaretçilerin merkez koordinatlarını bulur."""
    if gray is None or gray.ndim != 2 or gray.size == 0:
        raise ValueError("Gecerli bir gri tonlamali goruntu saglanmadi.")

    h, w = gray.shape
    target_w = 1000
    scale = target_w / float(w)
    resized = cv2.resize(
        gray,
        (target_w, max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    rh, rw = resized.shape

    qw = max(25, int(rw * 0.38))
    qh = max(25, int(rh * 0.38))

    quadrants = [
        (0, 0, qw, qh),
        (rw - qw, 0, rw, qh),
        (rw - qw, rh - qh, rw, rh),
        (0, rh - qh, qw, rh),
    ]

    found_pts: list[list[float]] = []
    for x1, y1, x2, y2 in quadrants:
        roi = resized[y1:y2, x1:x2]
        center = _find_square_in_corner_roi(roi)
        if center is not None:
            found_pts.append([x1 + center[0], y1 + center[1]])

    if len(found_pts) != 4:
        Path("output").mkdir(parents=True, exist_ok=True)
        cv2.imwrite("output/debug_gray.png", resized)
        return None

    pts = order_points(np.array(found_pts, dtype="float32"))
    pts[:, 0] /= scale
    pts[:, 1] /= scale
    return order_points(pts)


def warp_form(image: np.ndarray, dst_w: int = 800, dst_h: int = 1120):
    """4 köşe işaretçisi bulunursa formu düzleştirir; bulunamazsa boyutlandırır."""
    if image is None or image.size == 0:
        raise ValueError("Girdi goruntusu bos (None). Dosya yolunu kontrol et.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    src_pts = find_corner_markers(gray)

    if src_pts is None:
        resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
        return resized, None

    offset = 53.0
    dst_pts = np.array(
        [
            [offset, offset],
            [dst_w - offset, offset],
            [dst_w - offset, dst_h - offset],
            [offset, dst_h - offset],
        ],
        dtype="float32",
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image, matrix, (dst_w, dst_h))
    return warped, src_pts


def detect_bubble_grid(
    warped_bgr: np.ndarray,
    num_questions: int = 10,
    num_options: int = 5,
) -> tuple[float, float, float, float, int] | None:
    """Düzleştirilmiş formdaki baloncuk çemberlerini bulup (start_x, step_x, start_y, step_y, radius) döndürür."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=35,
        param1=90,
        param2=24,
        minRadius=16,
        maxRadius=34,
    )

    if circles is None:
        return None

    pts = np.round(circles[0, :]).astype(float)
    # Üst başlık ve kenar işaretçilerini ele
    valid = [
        (x, y, r)
        for x, y, r in pts
        if (w * 0.22 <= x <= w * 0.88) and (h * 0.16 <= y <= h * 0.94)
    ]
    if len(valid) < num_questions * 2:
        return None

    # Y koordinatına göre satır kümeleri oluştur
    valid.sort(key=lambda item: item[1])
    rows: list[list[tuple[float, float, float]]] = []
    for item in valid:
        if not rows or abs(item[1] - np.mean([p[1] for p in rows[-1]])) > 28:
            rows.append([item])
        else:
            rows[-1].append(item)

    # En az 3 baloncuk bulunan satırları al
    good_rows = [r for r in rows if len(r) >= 3]
    if len(good_rows) < 3:
        return None

    good_rows.sort(key=lambda r: np.mean([p[1] for p in r]))
    if len(good_rows) > num_questions:
        good_rows = good_rows[-num_questions:]

    row_ys = [float(np.mean([p[1] for p in r])) for r in good_rows]
    if len(row_ys) >= 2:
        step_y = (row_ys[-1] - row_ys[0]) / float(len(row_ys) - 1)
        start_y = row_ys[0]
    else:
        return None

    # Tam 5 şıklı satırlardan X koordinatlarını çıkar
    five_opt_rows = [sorted(r, key=lambda p: p[0]) for r in good_rows if len(r) == num_options]
    if five_opt_rows:
        col_xs = [
            float(np.median([r[c][0] for r in five_opt_rows]))
            for c in range(num_options)
        ]
        start_x = col_xs[0]
        step_x = (col_xs[-1] - col_xs[0]) / float(num_options - 1)
    else:
        all_xs = sorted([p[0] for r in good_rows for p in r])
        start_x = float(np.percentile(all_xs, 8))
        end_x = float(np.percentile(all_xs, 92))
        step_x = (end_x - start_x) / float(num_options - 1)

    med_r = float(np.median([p[2] for r in good_rows for p in r]))
    sample_radius = max(12, int(round(med_r * 0.72)))

    return start_x, step_x, start_y, step_y, sample_radius


def read_answers(
    warped_bgr: np.ndarray,
    num_questions: int = 10,
    fill_threshold: float = 0.35,
    min_margin: float = 0.08,
    start_x: int | None = None,
    step_x: int | None = None,
    start_y: int | None = None,
    step_y: int | None = None,
    sample_radius: int | None = None,
):
    """Düzleştirilmiş formdaki her soru için işaretli şıkkı ve doluluk oranını hesaplar."""
    if warped_bgr is None or warped_bgr.size == 0:
        raise ValueError("Duzlestirilmis goruntu bos (None).")

    auto_grid = detect_bubble_grid(warped_bgr, num_questions=num_questions, num_options=5)
    if auto_grid is not None:
        sx, stx, sy, sty, auto_rad = auto_grid
        rad = auto_rad if sample_radius is None else int(sample_radius)
    else:
        sx = float(start_x if start_x is not None else 260)
        stx = float(step_x if step_x is not None else 87)
        sy = float(start_y if start_y is not None else 258)
        sty = float(step_y if step_y is not None else 74)
        rad = int(sample_radius if sample_radius is not None else 18)

    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adapt_inv = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    )
    thresh = cv2.bitwise_or(otsu_inv, adapt_inv)

    options = ["A", "B", "C", "D", "E"]
    results: dict[int, dict[str, object]] = {}
    annotated = warped_bgr.copy()

    for q in range(1, num_questions + 1):
        cy = int(round(sy + (q - 1) * sty))
        scored: list[tuple[str, float, int, int]] = []

        for opt_idx, opt in enumerate(options):
            cx = int(round(sx + opt_idx * stx))
            cv2.circle(annotated, (cx, cy), 3, (0, 200, 0), -1)

            mask = np.zeros(thresh.shape, dtype=np.uint8)
            cv2.circle(mask, (cx, cy), rad, 255, -1)

            total_pixels = cv2.countNonZero(mask)
            if total_pixels == 0:
                ratio = 0.0
            else:
                filled_pixels = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))
                ratio = filled_pixels / float(total_pixels)

            scored.append((opt, ratio, cx, cy))

        scored_sorted = sorted(scored, key=lambda item: item[1], reverse=True)
        best_opt, best_ratio, best_cx, best_cy = scored_sorted[0]
        second_ratio = scored_sorted[1][1] if len(scored_sorted) > 1 else 0.0

        is_marked = (best_ratio >= fill_threshold) and (
            (best_ratio - second_ratio) >= min_margin or best_ratio >= 0.45
        )
        chosen = best_opt if is_marked else "BOS"

        results[q] = {
            "secilen": chosen,
            "doluluk": round(best_ratio, 3),
        }

        if chosen != "BOS":
            cv2.circle(annotated, (best_cx, best_cy), rad + 4, (255, 140, 0), 3)

    return results, annotated, thresh