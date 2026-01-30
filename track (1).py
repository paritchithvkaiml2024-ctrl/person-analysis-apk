"""
person_yolo_tkinter_roi.py

Thread-safe YOLOv8 Person Tracker with Tkinter UI (CUDA-aware)
Adds: larger video display area and ROI polygon drawing (any number of points)

Run:
python person_yolo_tkinter_roi.py

"""

import os
import cv2
import threading
import time
import csv
from datetime import datetime
from ultralytics import YOLO
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from face_identity_lock import FaceIdentityLock



# Try to detect CUDA availability via torch
try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = torch.cuda.is_available()
except Exception:
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False

# Allow forcing CPU via environment variable
FORCE_CPU = os.environ.get('YOLO_FORCE_CPU', '0') == '1'
USE_CUDA = (CUDA_AVAILABLE and not FORCE_CPU)

# -------- CONFIG --------
DEFAULT_VIDEO_SRC = 1  # webcam
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
LOG_DIR = "logs"
MODEL_NAME = "yolo12x.pt"  # lightweight model; change to yolov8s.pt etc if desired
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
DETECTION_SKIP = 2  # run detection every N frames to balance speed (1 = every frame)
MAX_DISAPPEARED = 90
MAX_DISTANCE = 120
os.makedirs(LOG_DIR, exist_ok=True)

# -------- Helpers --------
def format_timedelta(seconds):
    """Format seconds as H:MM:SS or M:SS"""
    seconds = int(round(seconds))
    hrs = seconds // 3600
    mins = (seconds % 3600) // 60
    secs = seconds % 60
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"

# -------- Simple centroid tracker for unique, never-reused IDs (thread-safe) --------
class TrackedPerson:
    def __init__(self, object_id, bbox, centroid, start_frame, start_time):
        self.id = object_id
        self.bbox = bbox
        self.centroid = centroid
        self.name = None
        self.start_frame = start_frame
        self.in_time = start_time
        self.last_seen_frame = start_frame
        self.last_seen_time = start_time
        self.out_time = None
        self.disappeared = 0
        self.exited = False

    def time_spent_seconds(self):
        end = self.out_time if self.out_time is not None else self.last_seen_time
        return (end - self.in_time).total_seconds()


class CentroidTracker:
    def __init__(self, max_disappeared=MAX_DISAPPEARED, max_distance=MAX_DISTANCE):
        self.next_object_id = 1
        self.objects = dict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.frame_no = 0
        self.history = []
        self.lock = threading.Lock()  # protect objects/history/next_object_id

    def _centroid_from_bbox(self, bbox):
        (startX, startY, endX, endY) = bbox
        cX = int((startX + endX) / 2.0)
        cY = int((startY + endY) / 2.0)
        return (cX, cY)

    def register(self, bbox):
        with self.lock:
            now = datetime.now()
            c = self._centroid_from_bbox(bbox)
            tp = TrackedPerson(self.next_object_id, bbox, c, self.frame_no, now)
            self.objects[self.next_object_id] = tp
            self.next_object_id += 1
            return tp.id

    def deregister(self, object_id):
        with self.lock:
            tp = self.objects.get(object_id)
            if tp:
                tp.exited = True
                tp.out_time = tp.last_seen_time

                self.history.append(tp)
                try:
                    del self.objects[object_id]
                except KeyError:
                    pass

    def update(self, rects):
        """Thread-safe update: returns a snapshot list of (id, TrackedPerson)."""
        with self.lock:
            self.frame_no += 1
            now = datetime.now()

            if len(rects) == 0:
                to_deregister = []
                for object_id, tp in list(self.objects.items()):
                    tp.disappeared += 1
                    if tp.disappeared > self.max_disappeared:
                        to_deregister.append(object_id)
                for oid in to_deregister:
                    tp = self.objects.get(oid)
                    if tp:
                        tp.exited = True
                        tp.out_time = tp.last_seen_time

                        self.history.append(tp)
                        try:
                            del self.objects[oid]
                        except KeyError:
                            pass
                return list(self.objects.items())

            input_centroids = [self._centroid_from_bbox(b) for b in rects]

            if len(self.objects) == 0:
                for bbox in rects:
                    now_reg = datetime.now()
                    c = self._centroid_from_bbox(bbox)
                    tp = TrackedPerson(self.next_object_id, bbox, c, self.frame_no, now_reg)
                    self.objects[self.next_object_id] = tp
                    self.next_object_id += 1
                return list(self.objects.items())

            object_ids = list(self.objects.keys())
            object_centroids = [self.objects[oid].centroid for oid in object_ids]

            D = np.linalg.norm(np.array(object_centroids)[:, None, :] - np.array(input_centroids)[None, :, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                object_id = object_ids[row]
                bbox = rects[col]
                c = input_centroids[col]
                tp = self.objects[object_id]
                tp.bbox = bbox
                tp.centroid = c
                tp.last_seen_frame = self.frame_no
                tp.last_seen_time = now
                tp.disappeared = 0
                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(0, D.shape[0])).difference(used_rows)
            for row in unused_rows:
                object_id = object_ids[row]
                tp = self.objects[object_id]
                tp.disappeared += 1
                if tp.disappeared > self.max_disappeared:
                    tp.exited = True
                    tp.out_time = tp.last_seen_time

                    self.history.append(tp)
                    try:
                        del self.objects[object_id]
                    except KeyError:
                        pass

            unused_cols = set(range(0, D.shape[1])).difference(used_cols)
            for col in unused_cols:
                bbox = rects[col]
                now_reg = datetime.now()
                c = self._centroid_from_bbox(bbox)
                tp = TrackedPerson(self.next_object_id, bbox, c, self.frame_no, now_reg)
                self.objects[self.next_object_id] = tp
                self.next_object_id += 1

            return list(self.objects.items())

    def save_history_csv(self, path=None):
        with self.lock:
            if path is None:
                path = os.path.join(LOG_DIR, f"yolo_person_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            with open(path, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['id','in_time','out_time','time_spent'])
                for p in self.history:
                    in_t = p.in_time.strftime('%Y-%m-%d %H:%M:%S') if p.in_time else ''
                    out_t = p.out_time.strftime('%Y-%m-%d %H:%M:%S') if p.out_time else ''
                    ts = format_timedelta(p.time_spent_seconds())
                    w.writerow([p.id, in_t, out_t, ts])
                for oid, p in self.objects.items():
                    in_t = p.in_time.strftime('%Y-%m-%d %H:%M:%S') if p.in_time else ''
                    out_t = ''
                    ts = format_timedelta(p.time_spent_seconds())
                    w.writerow([p.id, in_t, out_t, ts])

            return path

# -------- YOLOv8 detector wrapper (CUDA-aware) --------
class YoloDetector:
    def __init__(self, model_name=MODEL_NAME, conf_thresh=CONF_THRESHOLD, iou_thresh=IOU_THRESHOLD):
        self.model_name = model_name
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.device = 'cpu'
        if USE_CUDA:
            self.device = 'cuda'
        try:
            self.model = YOLO(self.model_name)
            try:
                if self.device == 'cuda':
                    self.model.to('cuda')
            except Exception:
                pass
        except Exception as e:
            raise RuntimeError(f'Failed to load YOLO model: {e}')

    def detect_persons(self, frame):
        results = self.model(frame, imgsz=640, conf=self.conf_thresh, iou=self.iou_thresh, verbose=False)
        boxes = []
        if len(results) == 0:
            return boxes
        r = results[0]
        if not hasattr(r, 'boxes') or r.boxes is None:
            return boxes
        for box in r.boxes:
            try:
                cls_tensor = box.cls
                cls_val = int(cls_tensor.cpu().numpy()[0]) if hasattr(cls_tensor, 'cpu') else int(cls_tensor[0])
            except Exception:
                try:
                    cls_val = int(box.cls[0])
                except Exception:
                    cls_val = -1
            if cls_val != 0:
                continue
            try:
                xy = box.xyxy.cpu().numpy()[0]
            except Exception:
                try:
                    xy = box.xyxy.numpy()[0]
                except Exception:
                    continue
            x1, y1, x2, y2 = map(int, xy)
            x1 = max(0, min(x1, frame.shape[1]-1))
            x2 = max(0, min(x2, frame.shape[1]-1))
            y1 = max(0, min(y1, frame.shape[0]-1))
            y2 = max(0, min(y2, frame.shape[0]-1))
            boxes.append((x1, y1, x2, y2))
        return boxes

# -------- GUI --------
class App:
    def __init__(self, root):
        self.root = root
        root.title('YOLO12x Person Tracker (Thread-safe, CUDA-aware)')

        # Video control variables
        self.video_src = DEFAULT_VIDEO_SRC
        self.vs = None
        self.running = False
        self.thread = None
        self.frame = None
        self.frame_lock = threading.Lock()

        # Detector & tracker
        try:
            self.detector = YoloDetector()
        except Exception as e:
            messagebox.showerror('Model error', f'Could not load YOLO model: {e}')
            raise
        self.tracker = CentroidTracker()
        # 🔑 Face identity lock (GLOBAL)
        self.face_id = FaceIdentityLock(
            model_path="face_model.yml",
            labels_path="labels.txt"
)

        # ROI
        self.roi_points = []  # list of (x,y) in frame coords
        self.roi_lock = threading.Lock()
        self.drawing_roi = False
        self.roi_canvas_items = []

        # UI Layout
        top = tk.Frame(root)
        top.pack(fill='x')
        tk.Button(top, text='Webcam (0)', command=self.use_webcam).pack(side='left', padx=4)
        tk.Button(top, text='Add Video File', command=self.add_video).pack(side='left', padx=4)
        tk.Button(top, text='Add Stream URL', command=self.add_stream_url).pack(side='left', padx=4)
        tk.Button(top, text='Start', command=self.start).pack(side='left', padx=4)
        tk.Button(top, text='Stop', command=self.stop).pack(side='left', padx=4)
        tk.Button(top, text='Save Log', command=self.save_log).pack(side='left', padx=4)
        tk.Button(top, text='Show Logs', command=self.show_logs_page).pack(side='left', padx=4)

        # ROI buttons
        tk.Button(top, text='Draw ROI', command=self.start_roi_drawing).pack(side='left', padx=4)
        tk.Button(top, text='Finish ROI', command=self.finish_roi).pack(side='left', padx=4)
        tk.Button(top, text='Clear ROI', command=self.clear_roi).pack(side='left', padx=4)

        # Status label showing whether CUDA is used
        status_txt = 'CUDA' if USE_CUDA else 'CPU'
        self.status_label = tk.Label(top, text=f'Device: {status_txt}')
        self.status_label.pack(side='right', padx=8)

        # Canvas area - larger display now
        self.canvas = tk.Canvas(root, width=FRAME_WIDTH, height=FRAME_HEIGHT, bg='black')
        self.canvas.pack()
        self.canvas_img_id = None
        self.canvas.bind('<Button-1>', self.on_canvas_click)
        self.canvas.bind('<Double-Button-1>', self.on_canvas_double_click)

        bottom = tk.Frame(root)
        bottom.pack(fill='both', expand=True)

        # Active table
        self.active_tv = ttk.Treeview(
    bottom,
    columns=('id','name','in_time','time_spent'),
    show='headings',
    height=8
)
        self.active_tv.heading('name', text='Name')   # 👈 ADD THIS       
        self.active_tv.heading('id', text='ID')
        self.active_tv.heading('in_time', text='In Time')
        self.active_tv.heading('time_spent', text='Time Spent')
        self.active_tv.pack(side='left', fill='both', expand=True)

        # History table
        self.hist_tv = ttk.Treeview(
    bottom,
    columns=('id','name','in_time','out_time','time_spent'),
    show='headings',
    height=8
)
        self.hist_tv.heading('name', text='Name')

        self.hist_tv.heading('id', text='ID')
        self.hist_tv.heading('in_time', text='In Time')
        self.hist_tv.heading('out_time', text='Out Time')
        self.hist_tv.heading('time_spent', text='Time Spent')
        self.hist_tv.pack(side='left', fill='both', expand=True)

        root.protocol('WM_DELETE_WINDOW', self.on_close)

    def add_stream_url(self):
        def on_ok():
            url = entry.get().strip()
            if not url:
                messagebox.showerror("Error", "Stream URL cannot be empty")
                return
            self.video_src = url
            win.destroy()
            messagebox.showinfo("Stream Loaded", f"Loaded stream:\n{url}")

        win = tk.Toplevel(self.root)
        win.title("Add Camera Stream URL")
        win.geometry("500x120")

        tk.Label(win, text="Enter Camera / Stream URL (RTSP / HTTP):").pack(pady=5)
        entry = tk.Entry(win, width=60)
        entry.pack(pady=5)

        tk.Button(win, text="OK", command=on_ok).pack(pady=5)

    def use_webcam(self):
        self.video_src = 0
        messagebox.showinfo("Webcam", "Webcam (0) selected")

    def add_video(self):
        path = filedialog.askopenfilename(title='Select video file', filetypes=[('Video files','*.mp4 *.avi *.mov *.mkv'), ('All files','*.*')])
        if not path:
            return
        self.video_src = path
        messagebox.showinfo('Video Loaded', f'Loaded: {path}')

    def start(self):
        if self.running:
            return
        src = self.video_src

        if src == 0 or src == "0":
            cap_src = 0                          # Webcam
        elif isinstance(src, str):
            cap_src = src                        # File path or stream URL
        else:
            cap_src = 0


        try:
            self.vs = cv2.VideoCapture(cap_src)
            self.vs.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            self.vs.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        except Exception as e:
            messagebox.showerror('Error', f'Could not open video source: {e}')
            return
        self.running = True
        self.thread = threading.Thread(target=self._video_loop, daemon=True)
        self.thread.start()
        self._ui_loop()

    def stop(self):
        self.running = False
        if self.vs is not None:
            try:
                self.vs.release()
            except Exception:
                pass
            self.vs = None

    def _video_loop(self):
        frame_count = 0
        while self.running and self.vs is not None:
            ret, frame = self.vs.read()
            if not ret:
                if isinstance(self.video_src, str):
                    self.running = False
                    break
                else:
                    time.sleep(0.05)
                    continue
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
            frame_count += 1
            draw_frame = frame.copy()
            rects = []
            if frame_count % DETECTION_SKIP == 0:
                try:
                    rects = self.detector.detect_persons(frame)
                except Exception as e:
                    print('Detection error:', e)
                    rects = []

            # If ROI defined, filter rects to those whose centroid lies inside polygon
            with self.roi_lock:
                roi_pts = list(self.roi_points)
            if len(roi_pts) > 2 and len(rects) > 0:
                mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
                roi_np = np.array(roi_pts, dtype=np.int32)
                cv2.fillPoly(mask, [roi_np], 1)
                filtered = []
                for b in rects:
                    cX = int((b[0] + b[2]) / 2.0)
                    cY = int((b[1] + b[3]) / 2.0)
                    if mask[cY, cX] == 1:
                        filtered.append(b)
                rects = filtered

            # tracker.update is thread-safe and returns a snapshot
            try:
                tracked = self.tracker.update(rects)
            except Exception as e:
                print('Tracker update error:', e)
                tracked = []

            # draw tracked objects
            for oid, tp in tracked:
                x1, y1, x2, y2 = tp.bbox

                # 🔥 Try face recognition only once
                name = self.face_id.identify(draw_frame, oid, tp.bbox)
                if name and tp.name is None:
                    tp.name = name

                name = self.face_id.get_name(oid)
                if name is None:
                    label = f"ID {oid}"
                else:
                    label = f"{name} | ID {oid}"

                cv2.rectangle(draw_frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(draw_frame, label,
                            (x1, max(y1-8, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0,255,0), 2)

            # draw ROI polygon on output frame
            with self.roi_lock:
                roi_pts = list(self.roi_points)
            if len(roi_pts) > 1:
                pts = np.array(roi_pts, np.int32)
                if len(pts.shape) == 2:
                    cv2.polylines(draw_frame, [pts], isClosed=True if len(pts) > 2 else False, color=(0,0,255), thickness=2)
                    for (x,y) in roi_pts:
                        cv2.circle(draw_frame, (int(x), int(y)), 4, (0,0,255), -1)

            with self.frame_lock:
                self.frame = draw_frame
            time.sleep(0.01)
        if self.vs is not None:
            try:
                self.vs.release()
            except Exception:
                pass
            self.vs = None

    def _ui_loop(self):
        if not self.running:
            return
        img = None
        with self.frame_lock:
            if self.frame is not None:
                img = self.frame.copy()
        if img is not None:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img_rgb).resize((FRAME_WIDTH, FRAME_HEIGHT))
            imgtk = ImageTk.PhotoImage(pil)
            # reuse canvas image id to avoid creating many images
            if self.canvas_img_id is None:
                self.canvas_img_id = self.canvas.create_image(0,0,anchor='nw', image=imgtk)
            else:
                self.canvas.itemconfig(self.canvas_img_id, image=imgtk)
            # keep reference
            self.canvas.imgtk = imgtk

        # draw ROI on canvas overlay
        self._draw_roi_on_canvas()

        # take snapshots of tracker data under lock to avoid races
        with self.tracker.lock:
            active_items = list(self.tracker.objects.items())
            history_items = list(self.tracker.history)
        # update tables using snapshots
        for i in self.active_tv.get_children():
            self.active_tv.delete(i)
        for oid, tp in active_items:
            in_t = tp.in_time.strftime('%Y-%m-%d %H:%M:%S')
            ts = format_timedelta((datetime.now() - tp.in_time).total_seconds())
            display_name = tp.name if tp.name else "—"
            self.active_tv.insert('', 'end', values=(tp.id, display_name, in_t, ts))


        for i in self.hist_tv.get_children():
            self.hist_tv.delete(i)
        for p in history_items:
            in_t = p.in_time.strftime('%Y-%m-%d %H:%M:%S') if p.in_time else ''
            out_t = p.out_time if p.out_time else ''
            ts = format_timedelta(p.time_spent_seconds())
            display_name = p.name if p.name else "—"
            self.hist_tv.insert(
                '',
                'end',
                values=(p.id, display_name, in_t, out_t, ts)
            )


        self.root.after(30, self._ui_loop)

    def save_log(self):
        default_path = os.path.join(LOG_DIR, f'yolo_person_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
        path = filedialog.asksaveasfilename(defaultextension='.csv', initialfile=os.path.basename(default_path), filetypes=[('CSV files','*.csv')])
        if not path:
            return
        try:
            with self.tracker.lock:
                with open(path, 'w', newline='', encoding='utf-8') as f:
                    w = csv.writer(f)
                    w.writerow(['id','in_time','out_time','time_spent'])
                    for p in list(self.tracker.history):
                        in_t = p.in_time.strftime('%Y-%m-%d %H:%M:%S') if p.in_time else ''
                        out_t = p.out_time if p.out_time else ''
                        ts = format_timedelta(p.time_spent_seconds())
                        w.writerow([p.id, in_t, out_t, ts])
                    for oid, p in list(self.tracker.objects.items()):
                        in_t = p.in_time.strftime('%Y-%m-%d %H:%M:%S') if p.in_time else ''
                        out_t = ''
                        ts = format_timedelta((datetime.now() - p.in_time).total_seconds())
                        w.writerow([p.id, in_t, out_t, ts])
            messagebox.showinfo('Saved', f'Log saved to {path}')
        except Exception as e:
            messagebox.showerror('Error', f'Could not save log: {e}')

    def show_logs_page(self):
        win = tk.Toplevel(self.root)
        win.title('Saved Logs')
        files = sorted([f for f in os.listdir(LOG_DIR) if f.endswith('.csv')], reverse=True)
        if not files:
            tk.Label(win, text='No logs found in logs/').pack(padx=10, pady=10)
            return
        listbox = tk.Listbox(win, width=80, height=10)
        listbox.pack(padx=8, pady=8)
        for f in files:
            listbox.insert('end', f)

        content = tk.Text(win, width=100, height=25)
        content.pack(padx=8, pady=8)

        def on_select(evt):
            sel = listbox.curselection()
            if not sel:
                return
            fname = listbox.get(sel[0])
            path = os.path.join(LOG_DIR, fname)
            with open(path, 'r', encoding='utf-8') as fh:
                txt = fh.read()
            content.delete('1.0', 'end')
            content.insert('1.0', txt)

        listbox.bind('<<ListboxSelect>>', on_select)

    def on_close(self):
        self.stop()
        self.root.quit()

    # ---------- ROI functions ----------
    def start_roi_drawing(self):
        with self.roi_lock:
            self.drawing_roi = True
            self.roi_points = []
            # clear canvas roi items
            for it in self.roi_canvas_items:
                try:
                    self.canvas.delete(it)
                except Exception:
                    pass
            self.roi_canvas_items = []
        messagebox.showinfo('ROI', 'Click on the video to add ROI points. Double-click to finish.')

    def on_canvas_click(self, event):
        if not self.drawing_roi:
            return
        x = int(event.x)
        y = int(event.y)
        # clamp
        x = max(0, min(x, FRAME_WIDTH-1))
        y = max(0, min(y, FRAME_HEIGHT-1))
        with self.roi_lock:
            self.roi_points.append((x,y))
        self._draw_roi_on_canvas()

    def on_canvas_double_click(self, event):
        if not self.drawing_roi:
            return
        # finish polygon
        self.finish_roi()

    def finish_roi(self):
        with self.roi_lock:
            if len(self.roi_points) < 3:
                # if less than 3 points, still accept line but warn
                if len(self.roi_points) == 0:
                    self.drawing_roi = False
                    return
            self.drawing_roi = False
        messagebox.showinfo('ROI', f'ROI finished with {len(self.roi_points)} points.')
        self._draw_roi_on_canvas()

    def clear_roi(self):
        with self.roi_lock:
            self.roi_points = []
            self.drawing_roi = False
        for it in self.roi_canvas_items:
            try:
                self.canvas.delete(it)
            except Exception:
                pass
        self.roi_canvas_items = []

    def _draw_roi_on_canvas(self):
        # remove previous items
        for it in self.roi_canvas_items:
            try:
                self.canvas.delete(it)
            except Exception:
                pass
        self.roi_canvas_items = []
        with self.roi_lock:
            pts = list(self.roi_points)
            drawing = self.drawing_roi
        if len(pts) == 0:
            return
        # draw lines
        if len(pts) == 1:
            x,y = pts[0]
            cid = self.canvas.create_oval(x-3,y-3,x+3,y+3, fill='red')
            self.roi_canvas_items.append(cid)
            return
        # draw connecting lines
        for i in range(len(pts)-1):
            x1,y1 = pts[i]
            x2,y2 = pts[i+1]
            lid = self.canvas.create_line(x1,y1,x2,y2, width=2, dash=() if not drawing else (3,5))
            self.roi_canvas_items.append(lid)
        # if finished and >2 points, close polygon
        if not drawing and len(pts) > 2:
            xid = self.canvas.create_line(pts[-1][0], pts[-1][1], pts[0][0], pts[0][1], width=2)
            self.roi_canvas_items.append(xid)
            pid = self.canvas.create_polygon(pts, outline='', fill='', stipple='gray12')
            self.roi_canvas_items.append(pid)
        # draw points
        for (x,y) in pts:
            cid = self.canvas.create_oval(x-4,y-4,x+4,y+4, fill='red')
            self.roi_canvas_items.append(cid)


if __name__ == '__main__':
    root = tk.Tk()
    app = App(root)
    root.mainloop()
