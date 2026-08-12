import argparse
import os
import sys

import cv2
from ultralytics import YOLO

# Locate trained weights automatically (supports default and custom run names)
WEIGHTS_PATH = 'weights/best.pt'

if not os.path.exists(WEIGHTS_PATH):
    detect_dir = 'runs/detect'
    if os.path.exists(detect_dir):
        found_weights = []
        for root, _, files in os.walk(detect_dir):
            if 'best.pt' in files:
                full_path = os.path.join(root, 'best.pt')
                found_weights.append(full_path)
        if found_weights:
            WEIGHTS_PATH = max(found_weights, key=os.path.getctime)

# Fall back to the repo root best.pt if present
if not os.path.exists(WEIGHTS_PATH) and os.path.exists('best.pt'):
    WEIGHTS_PATH = 'best.pt'

if not os.path.exists(WEIGHTS_PATH):
    print(f"[ERROR] Trained weights not found at '{WEIGHTS_PATH}'.")
    print("Please ensure your 'best.pt' file is placed inside the 'runs/detect/' directory, or the repo root.")
    sys.exit(1)

print(f'[INFO] Loading model weights from: {WEIGHTS_PATH}')
model = YOLO(WEIGHTS_PATH)
model = YOLO(WEIGHTS_PATH)

DEFAULT_CONF = 0.25


def _load_class_names():
    """Try to obtain class names from the loaded `model` object, then
    fall back to parsing `data.yaml` if present. Returns a dict mapping
    class index -> class name.
    """

    names = None
    try:
        # model is defined below in global scope; guard access
        global model
        if model is not None:
            names = getattr(model, 'names', None)
            if names is None and hasattr(model, 'model'):
                names = getattr(model.model, 'names', None)
    except Exception:
        names = None

    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}


    yaml_path = 'data.yaml'
    if os.path.exists(yaml_path):
        parsed = {}
        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                in_names = False
                for line in f:
                    stripped = line.rstrip('\n')
                    if stripped.strip().startswith('names:'):
                        in_names = True
                        continue
                    if in_names:
                        if not stripped.strip():
                            break
                        if ':' in stripped:
                            key, val = stripped.split(':', 1)
                            key = key.strip()
                            val = val.strip()
                            try:
                                idx = int(key)
                            except Exception:
                                continue
                            parsed[idx] = val
        except Exception:
            parsed = {}

        if parsed:
            return parsed


    try:
        nc = getattr(model, 'nc', None) or getattr(getattr(model, 'model', None), 'nc', None)
        if isinstance(nc, int) and nc > 0:
            return {i: f'Class_{i}' for i in range(nc)}
    except Exception:
        pass

    return {}


# Default color palette (BGR). Will be assigned to classes in order.
_DEFAULT_PALETTE = [
    (0, 255, 255),
    (0, 140, 255),
    (255, 0, 0),
    (0, 255, 0),
    (255, 0, 255),
    (0, 128, 255),
    (128, 0, 128),
]

# These will be populated at runtime after the model is loaded.
CLASS_NAMES = None
CLASS_COLORS = None


try:
    CLASS_NAMES = _load_class_names()
except Exception:
    CLASS_NAMES = {}

if not CLASS_NAMES:
    try:
        names = getattr(model, 'names', None) or getattr(getattr(model, 'model', None), 'names', None)
        if isinstance(names, (list, tuple)):
            CLASS_NAMES = {i: str(n) for i, n in enumerate(names)}
        elif isinstance(names, dict):
            CLASS_NAMES = {int(k): str(v) for k, v in names.items()}
    except Exception:
        CLASS_NAMES = {}

# Assign colors for each class index (cycles the default palette)
num_classes = max(CLASS_NAMES.keys()) + 1 if CLASS_NAMES else 0
CLASS_COLORS = {}
for i in range(num_classes):
    CLASS_COLORS[i] = _DEFAULT_PALETTE[i % len(_DEFAULT_PALETTE)]

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}


def draw_detections(frame, results, threshold, boots_min_conf=0.12, glove_min_conf=0.50):
    """Draws bounding boxes, class labels, and confidence scores onto a frame."""
    for r in results:
        boxes = r.boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf < threshold:
                continue
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            class_name = CLASS_NAMES.get(cls_id, 'Unknown')
            # Apply a small set of class-specific minimum confidence thresholds
            # to reduce common false positives (e.g., hair boxed as Helmet).
            # Mapping is substring-based so it works with slightly different names.
            CLASS_MIN_CONF = {
                'helmet': 0.50,
                'mask': 0.50,
                'boots': float(boots_min_conf),
                'glove': float(glove_min_conf),
            }
            class_key = str(class_name).lower()
            skip_detection = False
            for k, v in CLASS_MIN_CONF.items():
                if k in class_key:
                    if conf < v:
                        skip_detection = True
                    break
            if skip_detection:
                continue
            label = f'{class_name} {conf:.2f}'

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(y1 - 20, 0)), (x1 + w, max(y1, 20)), color, -1)
            cv2.putText(
                frame, label, (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA,
            )
    return frame


def run_on_image(source, save, out_dir, conf, imgsz=0, debug=False, boots_min_conf=0.12, glove_min_conf=0.50):
    """Runs detection on a single image and displays/saves the annotated result."""
    frame = cv2.imread(source)
    if frame is None:
        print(f'[ERROR] Could not read image: {source}')
        sys.exit(1)
    src_frame = frame.copy()

    print(f'[INFO] Inference confidence threshold: {conf}  imgsz: {imgsz}  debug: {debug}')
    kwargs = {'conf': conf}
    if imgsz and isinstance(imgsz, int) and imgsz > 0:
        kwargs['imgsz'] = imgsz
    results = model(frame, **kwargs)

    if debug:
        print('[DEBUG] Raw detections:')
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                class_name = CLASS_NAMES.get(cls_id, str(cls_id))
                conf_v = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                print(f'  - {class_name} conf={conf_v:.3f} bbox=({x1},{y1},{x2},{y2})')

    frame = draw_detections(frame, results, conf, boots_min_conf=boots_min_conf, glove_min_conf=glove_min_conf)

    # Save debug crops if requested
    if debug:
        debug_dir = os.path.join(out_dir, 'debug_crops')
        os.makedirs(debug_dir, exist_ok=True)
        idx = 0
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop = src_frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                crop_path = os.path.join(debug_dir, f'crop_{idx}.jpg')
                cv2.imwrite(crop_path, crop)
                idx += 1

    if save:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, os.path.basename(source))
        cv2.imwrite(out_path, frame)
        print(f'[INFO] Saved annotated image to: {out_path}')

    cv2.imshow('YOLOv8 + OpenCV Safety Gear Detection', frame)
    print('[INFO] Press any key to close the window.')
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_video(source, save, out_dir, conf, is_webcam=False, imgsz=0, debug=False, boots_min_conf=0.12, glove_min_conf=0.50):
    """Runs detection on a video file or webcam stream."""
    if is_webcam:
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f'[ERROR] Unable to open video source: {source if not is_webcam else "webcam"}')
        sys.exit(1)

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    writer = None
    if save and not is_webcam:
        os.makedirs(out_dir, exist_ok=True)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(out_dir, os.path.basename(source))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f'[INFO] Saving annotated video to: {out_path}')

    print('[INFO] Starting video stream. Press "q" in the window to quit.')
    while True:
        ret, frame = cap.read()
        if not ret:
            if not is_webcam:
                print('[INFO] End of video.')
            else:
                print('[WARN] Failed to grab frame.')
            break

        src_frame = frame.copy()
        kwargs = {'stream': True, 'conf': conf}
        if imgsz and isinstance(imgsz, int) and imgsz > 0:
            kwargs['imgsz'] = imgsz
        results = model(frame, **kwargs)

        if debug:
            print(f'[DEBUG] Frame {int(cap.get(cv2.CAP_PROP_POS_FRAMES))} detections:')
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    class_name = CLASS_NAMES.get(cls_id, str(cls_id))
                    conf_v = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    print(f'  - {class_name} conf={conf_v:.3f} bbox=({x1},{y1},{x2},{y2})')

        frame = draw_detections(frame, results, conf, boots_min_conf=boots_min_conf, glove_min_conf=glove_min_conf)

        # Save debug crops for streaming mode
        if debug:
            debug_dir = os.path.join(out_dir, 'debug_crops')
            os.makedirs(debug_dir, exist_ok=True)
            idx = 0
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crop = src_frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    crop_path = os.path.join(debug_dir, f'frame_{cap.get(cv2.CAP_PROP_POS_FRAMES)}_crop_{idx}.jpg')
                    cv2.imwrite(crop_path, crop)
                    idx += 1

        if writer is not None:
            writer.write(frame)

        cv2.imshow('YOLOv8 + OpenCV Safety Gear Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description='YOLOv8 detection for Helmet / Jacket / Boots — webcam, image, or video.'
    )
    parser.add_argument(
        'source', nargs='?', default=None,
        help='Path to an image or video file. Omit this to use the live webcam.',
    )
    parser.add_argument(
        '--save', action='store_true',
        help='Save the annotated output (image/video) to --out-dir instead of just displaying it.',
    )
    parser.add_argument(
        '--out-dir', default='detection_results',
        help='Directory to save annotated output when --save is set (default: detection_results/).',
    )
    parser.add_argument(
        '--conf', type=float, default=DEFAULT_CONF,
        help=f'Minimum confidence threshold for inference/drawing detections (default: {DEFAULT_CONF}).',
    )
    parser.add_argument(
        '--imgsz', type=int, default=0,
        help='Optional inference image size to pass to the model (e.g. 640, 1280). 0 = auto/default.',
    )
    parser.add_argument(
        '--debug', action='store_true',
        help='Save debug crops of all detections to --out-dir/debug_crops for inspection.',
    )
    parser.add_argument(
        '--boots-min-conf', type=float, default=0.12,
        help='Minimum confidence to accept a detection for classes matching "boots" (default: 0.12).',
    )
    parser.add_argument(
        '--glove-min-conf', type=float, default=0.50,
        help='Minimum confidence to accept a detection for classes matching "glove" (default: 0.50).',
    )
    args = parser.parse_args()

    if args.source is None:
        run_on_video(None, args.save, args.out_dir, args.conf, is_webcam=True, imgsz=args.imgsz, debug=args.debug, boots_min_conf=args.boots_min_conf, glove_min_conf=args.glove_min_conf)
        return

    if not os.path.exists(args.source):
        print(f'[ERROR] Source not found: {args.source}')
        sys.exit(1)

    ext = os.path.splitext(args.source)[1].lower()
    if ext in IMAGE_EXTS:
        run_on_image(args.source, args.save, args.out_dir, args.conf, imgsz=args.imgsz, debug=args.debug, boots_min_conf=args.boots_min_conf, glove_min_conf=args.glove_min_conf)
    elif ext in VIDEO_EXTS:
        run_on_video(args.source, args.save, args.out_dir, args.conf, is_webcam=False, imgsz=args.imgsz, debug=args.debug, boots_min_conf=args.boots_min_conf, glove_min_conf=args.glove_min_conf)
    else:
        print(f'[ERROR] Unsupported file type: {ext}')
        sys.exit(1)


if __name__ == '__main__':
    main()
