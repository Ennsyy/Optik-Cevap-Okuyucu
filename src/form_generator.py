from pathlib import Path
import cv2
import numpy as np


def generate_form(output_path: str = "data/optik_form_bos.png", num_questions: int = 10):
    width, height = 800, 1120
    canvas = np.ones((height, width, 3), dtype=np.uint8) * 255

    marker_size = 36
    margin = 35
    corners = [
        (margin, margin),
        (width - margin - marker_size, margin),
        (margin, height - margin - marker_size),
        (width - margin - marker_size, height - margin - marker_size),
    ]
    for x, y in corners:
        cv2.rectangle(canvas, (x, y), (x + marker_size, y + marker_size), (0, 0, 0), -1)

    cv2.putText(
        canvas,
        "OPTIK CEVAP FORMU",
        (235, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (0, 0, 0),
        2,
    )

    options = ["A", "B", "C", "D", "E"]
    start_x = 230
    step_x = 85
    header_y = 145

    for idx, opt in enumerate(options):
        cx = start_x + idx * step_x
        cv2.putText(
            canvas,
            opt,
            (cx - 10, header_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 0),
            2,
        )

    start_y = 200
    step_y = 75
    radius = 18

    for q in range(1, num_questions + 1):
        cy = start_y + (q - 1) * step_y
        cv2.putText(
            canvas,
            f"S{q:02d}",
            (120, cy + 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 0),
            2,
        )

        for opt_idx in range(len(options)):
            cx = start_x + opt_idx * step_x
            cv2.circle(canvas, (cx, cy), radius, (0, 0, 0), 2)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print(f"Form olusturuldu: {output_path}")


if __name__ == "__main__":
    generate_form()