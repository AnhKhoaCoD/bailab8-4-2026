import cv2
import numpy as np
import easyocr
import argparse
import os
import re
import time
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ─────────────────────────────────────────────
#  Cấu hình
# ─────────────────────────────────────────────
CONF_THRESHOLD  = 0.30    # ngưỡng confidence YOLO
IOU_THRESHOLD   = 0.45    # ngưỡng IoU NMS
OCR_LANGS       = ['vi', 'en']
MIN_PLATE_W     = 60      # chiều rộng tối thiểu vùng biển số (px)
MIN_PLATE_H     = 20      # chiều cao tối thiểu

PLATE_PATTERN = re.compile(
    r'(\d{2}[A-Z]{1,2}[-\s]?\d{3,5}[-\.]?\d{0,2})'
    r'|(\d{2}[-\s]?\d{4,5})',
    re.IGNORECASE
)

VOTE_WINDOW = 8   # số frame lưu lịch sử OCR để vote

# ─────────────────────────────────────────────
#  Màu sắc & font
# ─────────────────────────────────────────────
CLR_BOX   = (0, 230, 118)
CLR_TEXT  = (255, 255, 255)
CLR_BG    = (15,  15,  15)
CLR_PLATE = (255, 196,  0)
CLR_INFO  = (100, 220, 255)
FONT      = cv2.FONT_HERSHEY_SIMPLEX


# ─────────────────────────────────────────────
#  Tracker biển số (IoU-based)
# ─────────────────────────────────────────────
class PlateTracker:
    """Theo dõi biển số qua nhiều frame bằng IoU + voting OCR."""

    def __init__(self, max_age: int = 10, iou_thresh: float = 0.3):
        self.tracks: dict[int, dict] = {}
        self.next_id = 0
        self.max_age = max_age
        self.iou_thr = iou_thresh

    @staticmethod
    def _iou(a: tuple, b: tuple) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / ua if ua > 0 else 0.0

    def update(self, detections: list[dict]) -> list[dict]:
        for t in self.tracks.values():
            t['age'] += 1

        matched_ids: set[int] = set()
        results = []

        for det in detections:
            best_id, best_iou = -1, self.iou_thr
            for tid, t in self.tracks.items():
                if tid in matched_ids:
                    continue
                iou = self._iou(det['box'], t['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_id  = tid

            if best_id >= 0:
                t = self.tracks[best_id]
                t['box']  = det['box']
                t['age']  = 0
                t['conf'] = det['conf']
                if det['text'] not in ('???', ''):
                    t['texts'].append(det['text'])
                matched_ids.add(best_id)
                tid = best_id
            else:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    'box'  : det['box'],
                    'age'  : 0,
                    'conf' : det['conf'],
                    'texts': [det['text']] if det['text'] not in ('???', '') else [],
                }

            t = self.tracks[tid]
            window = t['texts'][-VOTE_WINDOW:]
            stable = Counter(window).most_common(1)[0][0] if window else '???'

            results.append({
                'box'        : det['box'],
                'text'       : det['text'],
                'stable_text': stable,
                'conf'       : det['conf'],
                'track_id'   : tid,
            })

        dead = [tid for tid, t in self.tracks.items() if t['age'] > self.max_age]
        for tid in dead:
            del self.tracks[tid]

        return results

    def get_seen_plates(self) -> set[str]:
        all_texts: set[str] = set()
        for t in self.tracks.values():
            if t['texts']:
                best = Counter(t['texts']).most_common(1)[0][0]
                if best not in ('???', ''):
                    all_texts.add(best)
        return all_texts


# ─────────────────────────────────────────────
#  Tiền xử lý ảnh biển số
# ─────────────────────────────────────────────
def preprocess_plate(plate_img: np.ndarray) -> list[np.ndarray]:
    h, w = plate_img.shape[:2]
    if w < 240:
        scale = 240 / w
        plate_img = cv2.resize(plate_img, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    eq    = clahe.apply(gray)
    _, v1 = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    v2 = cv2.adaptiveThreshold(gray, 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 15, 8)
    v3 = 255 - v1
    return [v1, v2, v3]


def clean_text(text: str) -> str:
    text = text.upper().strip()
    replacements = {'O': '0', 'Q': '0', 'I': '1', 'L': '1', 'S': '5', 'B': '8'}
    text = ''.join(replacements.get(ch, ch) for ch in text)
    text = re.sub(r'[^A-Z0-9\-\.]', '', text)
    return text


def ocr_plate(plate_img: np.ndarray, reader: easyocr.Reader) -> str:
    variants   = preprocess_plate(plate_img)
    candidates: list[str] = []

    for v in variants:
        res  = reader.readtext(v, detail=0,
                               allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.',
                               paragraph=False)
        text = clean_text(' '.join(res))
        if text:
            candidates.append(text)

    if not candidates:
        return '???'

    for c in candidates:
        if PLATE_PATTERN.search(c):
            return c

    return max(candidates, key=len)


# ─────────────────────────────────────────────
#  Vẽ kết quả
# ─────────────────────────────────────────────
def draw_result(frame: np.ndarray, box: tuple,
                plate_text: str, conf: float,
                track_id: int = -1) -> np.ndarray:
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), CLR_BOX, 2)

    id_str = f"#{track_id} " if track_id >= 0 else ""
    label  = f"{id_str}{plate_text}  ({conf:.0%})"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.65, 2)

    cv2.rectangle(frame,
                  (x1, max(0, y1 - th - 10)),
                  (x1 + tw + 8, y1),
                  CLR_BG, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 6),
                FONT, 0.65, CLR_TEXT, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (x1+1, y1+1), (x2-1, y2-1), (180, 255, 180), 1)
    return frame


def draw_hud(frame: np.ndarray, frame_no: int,
             fps_real: float, total_plates: int) -> np.ndarray:
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (260, 80), CLR_BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, f"Frame: {frame_no}",
                (8, 22), FONT, 0.6, CLR_INFO, 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps_real:.1f}",
                (8, 45), FONT, 0.6, CLR_INFO, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Bien so: {total_plates}",
                (8, 68), FONT, 0.6, CLR_PLATE, 1, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────
#  Xử lý một frame
# ─────────────────────────────────────────────
def process_frame(frame: np.ndarray,
                  model: YOLO,
                  reader: easyocr.Reader) -> tuple[np.ndarray, list[dict]]:
    results_data = []
    yolo_res = model(frame, conf=CONF_THRESHOLD,
                     iou=IOU_THRESHOLD, verbose=False)[0]

    for box in yolo_res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])

        if (x2 - x1) < MIN_PLATE_W or (y2 - y1) < MIN_PLATE_H:
            continue

        plate_crop = frame[y1:y2, x1:x2]
        if plate_crop.size == 0:
            continue

        plate_text = ocr_plate(plate_crop, reader)
        results_data.append({
            'box' : (x1, y1, x2, y2),
            'text': plate_text,
            'conf': conf,
        })

    return frame, results_data


# ─────────────────────────────────────────────
#  Chạy trên ảnh tĩnh
# ─────────────────────────────────────────────
def run_image(image_path: str, model: YOLO, reader: easyocr.Reader,
              output_dir: str = '.') -> None:
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[LỖI] Không thể đọc ảnh: {image_path}")
        return

    annotated, data = process_frame(frame, model, reader)

    print(f"\n📸  Ảnh: {image_path}")
    if data:
        for d in data:
            draw_result(annotated, d['box'], d['text'], d['conf'])
            print(f"   🔖  Biển số: {d['text']}  |  Confidence: {d['conf']:.1%}")
    else:
        print("   ⚠️  Không phát hiện biển số.")

    out_path = os.path.join(output_dir, f"result_{Path(image_path).stem}.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"   💾  Kết quả lưu tại: {out_path}")

    cv2.imshow("Biển số xe – Kết quả", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Chạy trên video / webcam
# ─────────────────────────────────────────────
def run_video(source, model: YOLO, reader: easyocr.Reader,
              output_dir: str = '.', skip_n: int = 1) -> None:
    is_webcam = isinstance(source, int) or str(source).isdigit()
    cap_src   = int(source) if is_webcam else str(source)
    cap       = cv2.VideoCapture(cap_src)

    if not cap.isOpened():
        print(f"[LỖI] Không thể mở nguồn video: {source}")
        return

    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src      = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0

    if skip_n <= 1 and fps_src > 0:
        skip_n = max(1, round(fps_src / 10))
        print(f"ℹ️   FPS nguồn: {fps_src:.1f} → xử lý OCR cứ {skip_n} frame")

    out_writer = None
    if not is_webcam:
        out_path   = os.path.join(output_dir,
                                  f"result_{Path(str(source)).stem}.mp4")
        fourcc     = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(out_path, fourcc, fps_src, (width, height))
        print(f"🎬  Video đầu ra: {out_path}")

    pbar = None
    if HAS_TQDM and total_frames > 0:
        pbar = tqdm(total=total_frames, unit='frame',
                    desc='Đang xử lý video', ncols=80)

    tracker     = PlateTracker(max_age=int(fps_src * 2))
    frame_count = 0
    t_prev      = time.time()
    fps_real    = 0.0
    last_detections: list[dict] = []
    seen_plates_log: set[str]   = set()

    print("\n▶️   Đang chạy … Nhấn  Q  để thoát.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if pbar:
            pbar.update(1)

        now      = time.time()
        fps_real = 0.9 * fps_real + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev   = now

        if frame_count % skip_n == 0:
            annotated, raw_det  = process_frame(frame, model, reader)
            tracked             = tracker.update(raw_det)
            last_detections     = tracked
        else:
            annotated = frame.copy()
            tracked   = last_detections

        for d in tracked:
            draw_result(annotated,
                        d['box'],
                        d.get('stable_text', d['text']),
                        d['conf'],
                        d.get('track_id', -1))

            st = d.get('stable_text', d['text'])
            if st not in ('???', '') and st not in seen_plates_log:
                seen_plates_log.add(st)
                print(f"   🔖  Phát hiện biển số mới: {st}  "
                      f"(conf={d['conf']:.1%}, frame={frame_count})")

        draw_hud(annotated, frame_count, fps_real, len(seen_plates_log))

        if out_writer:
            out_writer.write(annotated)

        cv2.imshow("Biển số xe – Live", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⏹️   Người dùng dừng.")
            break

    if pbar:
        pbar.close()
    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()

    all_plates = seen_plates_log | tracker.get_seen_plates()
    print(f"\n✅  Hoàn thành!  Tổng biển số phát hiện được: {len(all_plates)}")
    for p in sorted(all_plates):
        print(f"   • {p}")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    global CONF_THRESHOLD   # khai báo trước mọi lần dùng CONF_THRESHOLD

    parser = argparse.ArgumentParser(
        description="🚗 Nhận diện biển số xe Việt Nam (YOLOv8 + EasyOCR)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--source', default='0',
                        help="Đường dẫn ảnh/video hoặc số webcam")
    parser.add_argument('--model',  default='yolov8n.pt',
                        help="File model YOLO (.pt)")
    parser.add_argument('--output', default='.',
                        help="Thư mục lưu kết quả")
    parser.add_argument('--skip',   type=int, default=0,
                        help="Bỏ qua N-1 frame giữa 2 lần OCR (0=tự động)")
    parser.add_argument('--gpu',    action='store_true',
                        help="Dùng GPU cho EasyOCR nếu có")
    parser.add_argument('--conf',   type=float, default=CONF_THRESHOLD,
                        help="Ngưỡng confidence YOLO")
    args = parser.parse_args()

    CONF_THRESHOLD = args.conf

    os.makedirs(args.output, exist_ok=True)

    print("🔄  Đang tải model YOLO …")
    model = YOLO(args.model)

    print(f"🔄  Đang khởi tạo EasyOCR (gpu={'on' if args.gpu else 'off'}) …")
    reader = easyocr.Reader(OCR_LANGS, gpu=args.gpu)

    src        = args.source
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

    if Path(src).suffix.lower() in image_exts and os.path.isfile(src):
        run_image(src, model, reader, args.output)
    else:
        skip = args.skip if args.skip > 0 else 1
        run_video(src, model, reader, args.output, skip_n=skip)


if __name__ == '__main__':
    main()
