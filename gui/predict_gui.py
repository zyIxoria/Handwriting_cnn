"""
EMNIST Handwriting Recognition — Dark Neon UI (Smart Dynamic Bars)
"""

import tkinter as tk
from unicodedata import digit
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import tensorflow as tf
import os, math, tempfile
from tkinter import filedialog
import cv2

# ─── Constants & Mapping ──────────────────────────────────────────────────────
CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

BG         = "#0d0d14"
PANEL_BG   = "#12121e"
CANVAS_BG  = "#000000"
ACCENT     = "#7c3aed"
ACCENT2    = "#06b6d4"
SUCCESS    = "#10b981"
WARN       = "#f59e0b"
FG         = "#e2e8f0"
FG_DIM     = "#64748b"
FONT_TITLE = ("Consolas", 22, "bold")
FONT_HEAD  = ("Consolas", 13, "bold")
FONT_BODY  = ("Consolas", 11)
FONT_DIGIT = ("Consolas", 56, "bold")
FONT_SMALL = ("Consolas", 9)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "../models/emnist_cnn.h5")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    MODEL_LOADED = True
except Exception as e:
    MODEL_LOADED = False
    LOAD_ERROR   = str(e)


def canvas_to_mnist_array(canvas):
    W, H = canvas.winfo_width(), canvas.winfo_height()
    img = None
    try:
        ps = canvas.postscript(colormode="color", width=W, height=H)
        import subprocess, shutil
        if shutil.which("gswin64c") or shutil.which("gswin32c") or shutil.which("gs"):
            gs = shutil.which("gswin64c") or shutil.which("gswin32c") or shutil.which("gs")
            with tempfile.NamedTemporaryFile(suffix=".ps",  delete=False) as f_ps:
                f_ps.write(ps.encode("latin-1"))
                ps_path = f_ps.name
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f_png:
                png_path = f_png.name
            subprocess.run([gs, "-dNOPAUSE", "-dBATCH", "-dSAFER",
                            "-sDEVICE=pngalpha", "-r144",
                            f"-dDEVICEWIDTH={W*2}", f"-dDEVICEHEIGHT={H*2}",
                            f"-sOutputFile={png_path}", ps_path],
                           check=True, capture_output=True)
            img = Image.open(png_path).convert("RGB").resize((W, H), Image.LANCZOS)
            os.unlink(ps_path); os.unlink(png_path)
    except Exception:
        pass

    if img is None:
        from PIL import ImageGrab
        canvas.update_idletasks()
        rx, ry = canvas.winfo_rootx(), canvas.winfo_rooty()
        try:
            import ctypes
            scale = ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100
        except Exception:
            scale = 1.0
        img = ImageGrab.grab(
            bbox=(int(rx * scale), int(ry * scale),
                  int((rx + W) * scale), int((ry + H) * scale)),
            all_screens=True
        ).resize((W, H), Image.LANCZOS)

    gray = img.convert("L")
    arr = np.array(gray, dtype=np.float32)
    binary = (arr > 50).astype(np.uint8) * 255
    bimg = Image.fromarray(binary)
    bbox = bimg.getbbox()
    if bbox is None: return None

    bimg = bimg.crop(bbox)
    dw, dh = bimg.size
    scale_f = 20.0 / max(dw, dh)
    new_w   = max(1, int(round(dw * scale_f)))
    new_h   = max(1, int(round(dh * scale_f)))
    bimg    = bimg.resize((new_w, new_h), Image.LANCZOS)

    canvas28 = Image.new("L", (28, 28), 0)
    px, py = (28 - new_w) // 2, (28 - new_h) // 2
    canvas28.paste(bimg, (px, py))

    m = np.array(canvas28, dtype=np.float32)
    total = m.sum()
    if total > 0:
        cx = int(round((m * np.arange(28)).sum(axis=None) / (m.sum(axis=0) * np.ones(28)).sum() ))
        cy = int(round((m.T * np.arange(28)).sum(axis=None) / (m.sum(axis=1) * np.ones(28)).sum() ))
        dx, dy = 14 - cx, 14 - cy
        canvas28 = canvas28.transform((28, 28), Image.AFFINE, (1, 0, -dx, 0, 1, -dy), resample=Image.BILINEAR)

    canvas28 = canvas28.filter(ImageFilter.GaussianBlur(radius=0.8))
    out = np.array(canvas28, dtype=np.float32) / 255.0
    return out.reshape(1, 28, 28, 1)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("✦ Alphanumeric Recogniser")
        self.configure(bg=BG)
        self.resizable(False, False)

        self._drawing = False
        self._last_xy = None
        self._strokes = []

        self._build_ui()
        self._center()

        if not MODEL_LOADED:
            self._show_error(f"Model not found:\n{LOAD_ERROR}\n\nRun train_model.py first.")

    def _build_ui(self):
        top = tk.Frame(self, bg=BG)
        top.pack(fill="x", padx=20, pady=(18, 6))
        tk.Label(top, text="✦", font=("Consolas", 18, "bold"), fg=ACCENT, bg=BG).pack(side="left")
        tk.Label(top, text=" ALPHANUMERIC AI", font=FONT_TITLE, fg=FG, bg=BG).pack(side="left")
        tk.Label(top, text="  EMNIST 62-Class", font=FONT_SMALL, fg=FG_DIM, bg=BG).pack(side="left", pady=(6, 0))

        tk.Frame(self, bg=ACCENT, height=1).pack(fill="x", padx=20)

        row = tk.Frame(self, bg=BG)
        row.pack(padx=20, pady=14, fill="both")
        self._build_canvas(row)
        self._build_panel(row)

    def _build_canvas(self, parent):
        col = tk.Frame(parent, bg=BG)
        col.pack(side="left")

        tk.Label(col, text="DRAW A LETTER OR DIGIT", font=FONT_SMALL, fg=FG_DIM, bg=BG).pack(anchor="w", pady=(0, 4))

        outer = tk.Frame(col, bg=ACCENT, padx=2, pady=2)
        outer.pack()
        inner = tk.Frame(outer, bg=CANVAS_BG, padx=4, pady=4)
        inner.pack()

        self.canvas = tk.Canvas(inner, width=300, height=300, bg=CANVAS_BG, cursor="crosshair", highlightthickness=0)
        self.canvas.pack()

        self.canvas.bind("<ButtonPress-1>",   self._on_press)
        self.canvas.bind("<B1-Motion>",       self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        self._hint = self.canvas.create_text(
            150, 150, text="Draw here\n(A-Z, a-z, 0-9)", font=("Consolas", 16), fill="#2a2a3e", justify="center",
        )

        btn_row = tk.Frame(col, bg=BG)
        btn_row.pack(pady=10, fill="x")
        self._make_btn(btn_row, "⚡ PREDICT", self._predict, ACCENT, "white").pack(side="left", padx=(0, 8))
        self._make_btn(btn_row,"IMPORT 🖼️", self._import_image, PANEL_BG,FG).pack(side="left", padx=(0, 8))
        self._make_btn(btn_row, "⌫ UNDO", self._undo, PANEL_BG, FG_DIM).pack(side="left", padx=(0, 8))
        self._make_btn(btn_row, "✕ CLEAR", self._clear, PANEL_BG, FG_DIM).pack(side="left")

    def _build_panel(self, parent):
        col = tk.Frame(parent, bg=BG)
        col.pack(side="left", padx=(20, 0), fill="y")

        box = tk.Frame(col, bg=PANEL_BG, padx=20, pady=16)
        box.pack(fill="x")
        tk.Label(box, text="PREDICTION", font=FONT_SMALL, fg=FG_DIM, bg=PANEL_BG).pack(anchor="w")

        self._digit_var = tk.StringVar(value="—")
        self._conf_var  = tk.StringVar(value="")
        tk.Label(box, textvariable=self._digit_var, font=FONT_DIGIT, fg=ACCENT2, bg=PANEL_BG).pack()
        self._conf_lbl = tk.Label(box, textvariable=self._conf_var, font=FONT_HEAD, fg=SUCCESS, bg=PANEL_BG)
        self._conf_lbl.pack()

        tk.Frame(col, bg=PANEL_BG, height=1).pack(fill="x", pady=(6, 0))

        bar_box = tk.Frame(col, bg=PANEL_BG, padx=14, pady=10)
        bar_box.pack(fill="x")
        tk.Label(bar_box, text="TOP DETECTIONS", font=FONT_SMALL, fg=FG_DIM, bg=PANEL_BG).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))

        self._bars    = []
        self._bar_pct = []
        self._bar_lbl = []

        # Chuẩn bị sẵn 6 hàng ẩn (blank)
        for i in range(6):
            lbl_var = tk.StringVar(value="")
            tk.Label(bar_box, textvariable=lbl_var, font=FONT_HEAD, fg=FG_DIM, bg=PANEL_BG, width=2).grid(row=i+1, column=0, sticky="e", padx=(0, 6))
            self._bar_lbl.append(lbl_var)

            c = tk.Canvas(bar_box, width=160, height=14, bg="#1e1e2e", highlightthickness=0)
            c.grid(row=i+1, column=1, pady=1)
            self._bars.append(c)

            sv = tk.StringVar(value="")
            tk.Label(bar_box, textvariable=sv, font=FONT_SMALL, fg=FG_DIM, bg=PANEL_BG, width=6, anchor="w").grid(row=i+1, column=2, padx=(4, 0))
            self._bar_pct.append(sv)

        self._status_var = tk.StringVar(value="Ready to draw")
        tk.Label(col, textvariable=self._status_var, font=FONT_SMALL, fg=FG_DIM, bg=BG, wraplength=220, justify="left").pack(anchor="w", pady=(10, 0))

    def _make_btn(self, parent, text, cmd, bg, fg):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, font=FONT_BODY, relief="flat",
                         cursor="hand2", padx=12, pady=6, activebackground=ACCENT, activeforeground="white", bd=0)

    def _center(self):
        self.update_idletasks()
        w, h = self.winfo_width(), self.winfo_height()
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"+{(sw-w)//2}+{(sh-h)//2}")

    def _show_error(self, msg):
        self._digit_var.set("!")
        self._conf_var.set("")
        self._status_var.set(msg)

    def _on_press(self, e):
        self._drawing = True
        self._last_xy = (e.x, e.y)
        if self._hint is not None:
            self.canvas.delete(self._hint)
            self._hint = None

    def _on_drag(self, e):
        if not self._drawing: return
        x0, y0 = self._last_xy
        x1, y1 = e.x, e.y
        r = 9
        dist = math.hypot(x1 - x0, y1 - y0) or 1
        steps = max(1, int(dist / 3))
        batch = []
        for s in range(steps + 1):
            t = s / steps
            xi, yi = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            oid = self.canvas.create_oval(xi-r, yi-r, xi+r, yi+r, fill="white", outline="white")
            batch.append(oid)
        self._strokes.append(batch)
        self._last_xy = (x1, y1)

    def _on_release(self, e):
        self._drawing = False
        self._last_xy = None

    def _undo(self):
        if self._strokes:
            for oid in self._strokes.pop():
                self.canvas.delete(oid)

    def _clear(self):
        self.canvas.delete("all")
        self._strokes.clear()
        self._digit_var.set("—")
        self._conf_var.set("")
        self._status_var.set("Canvas cleared")
        # Xoá toàn bộ các thanh
        for i in range(6):
            self._bars[i].delete("all")
            self._bar_pct[i].set("")
            self._bar_lbl[i].set("")

    def _predict(self):
        if not MODEL_LOADED:
            self._show_error("Model not loaded — run train_model.py first.")
            return
        try:
            arr = canvas_to_mnist_array(self.canvas)
            if arr is None:
                self._status_var.set("Nothing drawn.")
                return

            probs = model.predict(arr, verbose=0)[0]
            
            # 1. Sắp xếp kết quả từ cao xuống thấp
            sorted_indices = np.argsort(probs)[::-1]
            
            # 2. LỌC: Chỉ giữ lại những ký tự có xác suất >= 1% (0.01)
            # Tối đa vẫn giữ 6 thanh để không phá vỡ UI
            valid_indices = [idx for idx in sorted_indices if probs[idx] >= 0.01][:6]
            
            # Đề phòng trường hợp AI cực kỳ phân vân, không có cái nào > 1%
            if not valid_indices:
                valid_indices = [sorted_indices[0]]

            best_idx = valid_indices[0]
            conf = float(probs[best_idx]) * 100

            self._digit_var.set(CLASSES[best_idx])
            self._conf_var.set(f"{conf:.1f}%")
            conf_color = SUCCESS if conf >= 80 else WARN if conf >= 50 else "#ef4444"
            self._conf_lbl.configure(fg=conf_color)
            
            # Cập nhật dòng status nhỏ ở dưới cùng
            if len(valid_indices) >= 2:
                self._status_var.set(f"Top-2: {CLASSES[valid_indices[0]]} ({probs[valid_indices[0]]*100:.1f}%) | {CLASSES[valid_indices[1]]} ({probs[valid_indices[1]]*100:.1f}%)")
            else:
                self._status_var.set(f"Top-1: {CLASSES[valid_indices[0]]} ({probs[valid_indices[0]]*100:.1f}%)")

            # 3. Vẽ UI động: Chỉ hiện thanh của các valid_indices, ẩn số còn lại
            for i in range(6):
                c = self._bars[i]
                c.delete("all")
                
                if i < len(valid_indices):
                    # Hiện thanh %
                    idx = valid_indices[i]
                    pct = probs[idx] * 100
                    c.create_rectangle(0, 0, int(1.60 * pct), 14, fill=ACCENT2 if i == 0 else ACCENT, outline="")
                    self._bar_pct[i].set(f"{pct:5.1f}%")
                    self._bar_lbl[i].set(CLASSES[idx])
                else:
                    # Ẩn (xóa trắng) các thanh rác
                    self._bar_pct[i].set("")
                    self._bar_lbl[i].set("")

        except Exception as exc:
            self._show_error(f"Error: {exc}")
    

    def _import_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp *.tiff"), ("All Files", "*.*")]
        )
        if not file_path:
            return

        img = Image.open(file_path).convert("L")
        img = np.array(img)
        img_gray = np.array(Image.open(file_path).convert("L"))

        mean_val = np.mean(img_gray)
        if mean_val > 127:
            # Chữ đen nền trắng → Otsu tự tính ngưỡng tối ưu + invert
            _, img = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        else:
            _, img = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
                # Sau bước threshold, thêm dilate để làm dày nét
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        img = cv2.dilate(img, kernel, iterations=2)
        
        
        # ✅ Fix 1: Dùng THRESH_BINARY_INV để chữ = trắng, nền = đen
        _, img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)

        contours_info = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]

        if len(contours) == 0:
            self._status_var.set("No character detected")
            return

        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        digit = img[y:y+h, x:x+w]

        size = 20
        h2, w2 = digit.shape
        if h2 > w2:
            new_h, new_w = size, max(1, int(w2 * size / h2))
        else:
            new_w, new_h = size, max(1, int(h2 * size / w2))

        digit = cv2.resize(digit, (new_w, new_h))

        canvas28 = np.zeros((28, 28), dtype=np.uint8)
        x_off = (28 - new_w) // 2
        y_off = (28 - new_h) // 2
        canvas28[y_off:y_off+new_h, x_off:x_off+new_w] = digit

        arr = canvas28.astype("float32") / 255.0
        arr = arr.reshape(1, 28, 28, 1)

        probs = model.predict(arr, verbose=0)[0]
        sorted_indices = np.argsort(probs)[::-1]
        valid_indices = [idx for idx in sorted_indices if probs[idx] >= 0.01][:6]
        if not valid_indices:
            valid_indices = [sorted_indices[0]]

        best_idx = valid_indices[0]
        conf = float(probs[best_idx]) * 100

        # ✅ Fix 2: Dùng CLASSES[] như _predict
        self._digit_var.set(CLASSES[best_idx])
        self._conf_var.set(f"{conf:.1f}%")
        conf_color = SUCCESS if conf >= 80 else WARN if conf >= 50 else "#ef4444"
        self._conf_lbl.configure(fg=conf_color)

        # ✅ Fix 3: Cập nhật bars giống _predict
        for i in range(6):
            c_bar = self._bars[i]
            c_bar.delete("all")
            if i < len(valid_indices):
                idx = valid_indices[i]
                pct = probs[idx] * 100
                c_bar.create_rectangle(0, 0, int(1.60 * pct), 14,
                                    fill=ACCENT2 if i == 0 else ACCENT, outline="")
                self._bar_pct[i].set(f"{pct:5.1f}%")
                self._bar_lbl[i].set(CLASSES[idx])
            else:
                self._bar_pct[i].set("")
                self._bar_lbl[i].set("")

        self._status_var.set(
            f"Imported: {CLASSES[best_idx]} ({conf:.1f}%) | Top-2: {CLASSES[valid_indices[1]]} ({probs[valid_indices[1]]*100:.1f}%)"
            if len(valid_indices) >= 2 else f"Imported: {CLASSES[best_idx]} ({conf:.1f}%)"
        )
        
        # Debug
        debug_img = (arr.reshape(28, 28) * 255).astype(np.uint8)
        Image.fromarray(debug_img).save("debug_final28.png")
if __name__ == "__main__":
    app = App()
    app.mainloop()