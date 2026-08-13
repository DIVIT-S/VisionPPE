import argparse
import os
import sys
import cv2
from ultralytics import YOLO

WEIGHTS_PATH = 'weights/best.pt'
if not os.path.exists(WEIGHTS_PATH):
    found = [os.path.join(r, 'best.pt') for r, _, f in os.walk('runs/detect') if 'best.pt' in f]
    WEIGHTS_PATH = max(found, key=os.path.getctime) if found else ('best.pt' if os.path.exists('best.pt') else WEIGHTS_PATH)

if not os.path.exists(WEIGHTS_PATH):
    sys.exit(1)

model = YOLO(WEIGHTS_PATH)
DEFAULT_CONF = 0.25

def _load_class_names(model):
    if hasattr(model, 'names') and model.names:
        return {int(k): str(v) for k, v in model.names.items()} if isinstance(model.names, dict) else {i: str(n) for i, n in enumerate(model.names)}
    
    parsed = {}
    if os.path.exists('data.yaml'):
        with open('data.yaml', 'r', encoding='utf-8') as f:
            in_names = False
            for line in f:
                line = line.strip()
                if line.startswith('names:'): 
                    in_names = True
                    continue
                if in_names and ':' in line:
                    try: parsed[int(line.split(':')[0])] = line.split(':')[1].strip()
                    except: pass
                elif in_names and not line: 
                    break
    if parsed: return parsed

    nc = getattr(model, 'nc', getattr(getattr(model, 'model', None), 'nc', 0))
    return {i: f'Class_{i}' for i in range(nc)} if nc else {}

CLASS_NAMES = _load_class_names(model)
_DEFAULT_PALETTE = [(0, 255, 255), (0, 140, 255), (255, 0, 0), (0, 255, 0), (255, 0, 255), (0, 128, 255), (128, 0, 128)]
CLASS_COLORS = {i: _DEFAULT_PALETTE[i % len(_DEFAULT_PALETTE)] for i in range(max(CLASS_NAMES.keys()) + 1 if CLASS_NAMES else 0)}

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv'}

def draw_detections(frame, results, threshold, boots_min_conf=0.12, glove_min_conf=0.50):
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < threshold: continue
            
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_name = CLASS_NAMES.get(cls_id, 'Unknown')
            
            CLASS_MIN_CONF = {'helmet': 0.50, 'mask': 0.50, 'boots': boots_min_conf, 'glove': glove_min_conf}
            if any(k in str(class_name).lower() and conf < v for k, v in CLASS_MIN_CONF.items()):
                continue
                
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            label = f'{class_name} {conf:.2f}'
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(y1 - 20, 0)), (x1 + w, max(y1, 20)), color, -1)
            cv2.putText(frame, label, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return frame

def process_debug(results, src_frame, out_dir, prefix=""):
    os.makedirs(os.path.join(out_dir, 'debug_crops'), exist_ok=True)
    idx = 0
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = src_frame[y1:y2, x1:x2]
            if crop.size > 0:
                cv2.imwrite(os.path.join(out_dir, 'debug_crops', f'{prefix}crop_{idx}.jpg'), crop)
                idx += 1

def run_on_image(source, save, out_dir, conf, imgsz=0, debug=False, boots_min_conf=0.12, glove_min_conf=0.50):
    frame = cv2.imread(source)
    if frame is None: sys.exit(1)
    
    kwargs = {'conf': conf}
    if imgsz > 0: kwargs['imgsz'] = imgsz
    results = model(frame, **kwargs)

    if debug: process_debug(results, frame.copy(), out_dir)
    frame = draw_detections(frame, results, conf, boots_min_conf, glove_min_conf)

    if save:
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, os.path.basename(source)), frame)

    cv2.imshow('YOLOv8 + OpenCV Safety Gear Detection', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_on_video(source, save, out_dir, conf, is_webcam=False, imgsz=0, debug=False, boots_min_conf=0.12, glove_min_conf=0.50):
    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION) if is_webcam else cv2.VideoCapture(source)
    if is_webcam and not cap.isOpened(): cap = cv2.VideoCapture(0)
    if not cap.isOpened(): sys.exit(1)

    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    writer = None
    if save and not is_webcam:
        os.makedirs(out_dir, exist_ok=True)
        writer = cv2.VideoWriter(
            os.path.join(out_dir, os.path.basename(source)),
            cv2.VideoWriter_fourcc(*'mp4v'),
            cap.get(cv2.CAP_PROP_FPS) or 25,
            (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        )

    kwargs = {'stream': True, 'conf': conf}
    if imgsz > 0: kwargs['imgsz'] = imgsz

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        results = list(model(frame, **kwargs))

        if debug: 
            process_debug(results, frame.copy(), out_dir, f'frame_{int(cap.get(cv2.CAP_PROP_POS_FRAMES))}_')
            
        frame = draw_detections(frame, results, conf, boots_min_conf, glove_min_conf)
        if writer: writer.write(frame)

        cv2.imshow('YOLOv8 + OpenCV Safety Gear Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', nargs='?', default=None)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--out-dir', default='detection_results')
    parser.add_argument('--conf', type=float, default=DEFAULT_CONF)
    parser.add_argument('--imgsz', type=int, default=0)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--boots-min-conf', type=float, default=0.12)
    parser.add_argument('--glove-min-conf', type=float, default=0.50)
    args = parser.parse_args()

    if args.source is None:
        run_on_video(None, args.save, args.out_dir, args.conf, True, args.imgsz, args.debug, args.boots_min_conf, args.glove_min_conf)
        return

    if not os.path.exists(args.source): sys.exit(1)

    ext = os.path.splitext(args.source)[1].lower()
    if ext in IMAGE_EXTS:
        run_on_image(args.source, args.save, args.out_dir, args.conf, args.imgsz, args.debug, args.boots_min_conf, args.glove_min_conf)
    elif ext in VIDEO_EXTS:
        run_on_video(args.source, args.save, args.out_dir, args.conf, False, args.imgsz, args.debug, args.boots_min_conf, args.glove_min_conf)
    else:
        sys.exit(1)

if __name__ == '__main__':
    main()