"""Captura y organiza rostros con IDs persistentes usando YuNet y SFace."""

import base64
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import urllib.request

import cv2
import numpy as np


class RegistroRostrosApp:
    YUNET_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    SFACE_URL = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    COSINE_MODE = 0
    DEFAULT_THRESHOLD = 0.363

    def __init__(self, root):
        self.root = root
        self.root.title("Almacenar rostros con ID | Proyecto 5")
        self.root.geometry("1080x720")
        self.root.minsize(880, 600)
        self.root.configure(bg="#111827")

        self.project_dir = Path(__file__).resolve().parent
        self.faces_dir = self.project_dir / "Rostros encontrados"
        self.database_path = self.faces_dir / "personas.json"
        self.faces_dir.mkdir(parents=True, exist_ok=True)

        self.detector = None
        self.recognizer = None
        self.people = []
        self.next_id = 1
        self.camera = None
        self.camera_running = False
        self.camera_mode = None
        self.last_frame = None
        self.last_display = None
        self.photo = None
        self.current_image = None

        self.mirror = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Elige Foto, Captura o Tiempo real.")
        self.people_count = tk.StringVar(value=f"Rostros guardados: {len(self.people)}")
        self.gallery_photos = []

        self._configure_style()
        self._load_database()
        self._build_menu()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Escape>", lambda _event: self.close())

    def _configure_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#111827")
        style.configure("Panel.TFrame", background="#1f2937")
        style.configure("TLabel", background="#111827", foreground="#e5e7eb", font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background="#1f2937", foreground="#e5e7eb", font=("Segoe UI", 9))
        style.configure("Title.TLabel", background="#111827", foreground="#f9fafb", font=("Segoe UI", 17, "bold"))
        style.configure("Hint.TLabel", background="#1f2937", foreground="#9ca3af", font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 9), padding=(7, 4))
        style.configure("Accent.TButton", background="#2563eb", foreground="white", padding=(7, 4))
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])
        style.configure("Close.TButton", background="#991b1b", foreground="white", padding=(8, 4))
        style.map("Close.TButton", background=[("active", "#b91c1c")])
        style.configure("Panel.TCheckbutton", background="#1f2937", foreground="#e5e7eb", font=("Segoe UI", 9))
        style.map("Panel.TCheckbutton", background=[("active", "#1f2937")])

    def _build_layout(self):
        header = ttk.Frame(self.root, padding=(20, 14, 20, 10))
        header.pack(fill="x")
        ttk.Label(header, text="Almacenar rostros con ID", style="Title.TLabel").pack(side="left")
        app_actions = ttk.Frame(header, style="TFrame")
        app_actions.pack(side="right")
        ttk.Button(app_actions, text="Cerrar", style="Close.TButton", command=self.close).pack(side="right")
        ttk.Button(app_actions, text="Detener", command=self.stop_camera).pack(side="right", padx=(0, 7))

        modes = ttk.Frame(header, style="TFrame")
        modes.pack(side="right", padx=(0, 14))
        ttk.Button(modes, text="Foto", command=self.load_image).pack(side="left", padx=(0, 7))
        ttk.Button(modes, text="Captura", command=self.start_capture_mode).pack(side="left", padx=(0, 7))
        ttk.Button(modes, text="Tiempo real", style="Accent.TButton", command=self.start_live).pack(side="left")

        body = ttk.Frame(self.root, padding=(20, 0, 20, 12))
        body.pack(fill="both", expand=True)
        preview = ttk.Frame(body, style="Panel.TFrame", padding=10)
        preview.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(preview, bg="#0b1220", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        panel = ttk.Frame(body, style="Panel.TFrame", padding=12, width=250)
        panel.pack(side="right", fill="y", padx=(12, 0))
        panel.pack_propagate(False)
        ttk.Checkbutton(panel, text="Modo espejo", variable=self.mirror, style="Panel.TCheckbutton").pack(anchor="w", pady=(0, 8))
        ttk.Label(panel, text="Rostros guardados", style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 3))
        ttk.Label(panel, textvariable=self.people_count, style="Hint.TLabel").pack(anchor="w", pady=(0, 7))
        gallery_frame = ttk.Frame(panel, style="Panel.TFrame")
        gallery_frame.pack(fill="both", expand=True)
        self.gallery_canvas = tk.Canvas(gallery_frame, bg="#1f2937", highlightthickness=0)
        gallery_scroll = ttk.Scrollbar(gallery_frame, orient="vertical", command=self.gallery_canvas.yview)
        self.gallery_canvas.configure(yscrollcommand=gallery_scroll.set)
        gallery_scroll.pack(side="right", fill="y")
        self.gallery_canvas.pack(side="left", fill="both", expand=True)
        self.gallery_inner = ttk.Frame(self.gallery_canvas, style="Panel.TFrame")
        self.gallery_window = self.gallery_canvas.create_window((0, 0), window=self.gallery_inner, anchor="nw")
        self.gallery_inner.bind("<Configure>", self._gallery_content_changed)
        self.gallery_canvas.bind("<Configure>", self._gallery_canvas_resized)
        self._refresh_gallery()

        footer = ttk.Frame(self.root, padding=(20, 0, 20, 12))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        ttk.Label(footer, text="Los rostros nuevos se guardan con un ID único.", style="Hint.TLabel").pack(side="right")

    def _build_menu(self):
        menu_bar = tk.Menu(self.root)
        file_menu = tk.Menu(menu_bar, tearoff=False)
        file_menu.add_command(label="Foto: abrir imagen…", command=self.load_image, accelerator="Ctrl+O")
        file_menu.add_command(label="Captura: abrir cámara", command=self.start_capture_mode)
        file_menu.add_command(label="Captura: tomar foto", command=self.capture_photo)
        file_menu.add_command(label="Tiempo real: iniciar", command=self.start_live)
        file_menu.add_separator()
        file_menu.add_command(label="Cerrar", command=self.close)
        menu_bar.add_cascade(label="Archivo", menu=file_menu)
        self.root.configure(menu=menu_bar)
        self.root.bind("<Control-o>", lambda _event: self.load_image())

    def _load_database(self):
        if not self.database_path.exists():
            return
        try:
            data = json.loads(self.database_path.read_text(encoding="utf-8"))
            self.people = data.get("people", [])
            numeric_ids = [int(person["id"].split("_")[-1]) for person in self.people]
            self.next_id = max(numeric_ids, default=0) + 1
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            self.people = []
            self.next_id = 1

    def _save_database(self):
        temp_path = self.database_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps({"people": self.people}, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(self.database_path)
        self.people_count.set(f"{len(self.people)} personas")
        if hasattr(self, "gallery_inner"):
            self._refresh_gallery()

    def _gallery_content_changed(self, _event=None):
        self.gallery_canvas.configure(scrollregion=self.gallery_canvas.bbox("all"))

    def _gallery_canvas_resized(self, event):
        self.gallery_canvas.itemconfigure(self.gallery_window, width=event.width)

    def _refresh_gallery(self):
        if not hasattr(self, "gallery_inner"):
            return
        for child in self.gallery_inner.winfo_children():
            child.destroy()
        self.gallery_photos.clear()
        self.people_count.set(f"{len(self.people)} personas")
        if not self.people:
            ttk.Label(
                self.gallery_inner,
                text="Aún no hay rostros guardados.\nUsa Foto, Captura o Tiempo real para registrar personas.",
                style="Hint.TLabel", wraplength=205, justify="left",
            ).pack(anchor="w", pady=8)
            return

        self.gallery_inner.columnconfigure(0, weight=1, uniform="gallery")
        self.gallery_inner.columnconfigure(1, weight=1, uniform="gallery")
        for index, person in enumerate(self.people):
            card = ttk.Frame(self.gallery_inner, style="Panel.TFrame", padding=3)
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=2, pady=3)
            image_path = self.faces_dir / person.get("image", "")
            image = cv2.imread(str(image_path)) if image_path.is_file() else None
            if image is not None:
                image = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
                overlay_y = 76
                cv2.rectangle(image, (0, overlay_y), (96, 96), (20, 26, 38), -1)
                label = person["id"]
                (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                text_x = max(2, (96 - text_width) // 2)
                cv2.putText(image, label, (text_x, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                success, encoded = cv2.imencode(".png", image)
                if success:
                    thumbnail = tk.PhotoImage(master=self.root, data=base64.b64encode(encoded.tobytes()))
                    self.gallery_photos.append(thumbnail)
                    ttk.Label(card, image=thumbnail, style="Panel.TLabel").pack(anchor="center")

    def _ensure_models(self):
        if self.detector is not None and self.recognizer is not None:
            return True
        if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
            messagebox.showerror(
                "OpenCV necesita actualizarse",
                "Este programa necesita OpenCV 4.8 o posterior. Ejecuta:\n\npython -m pip install --upgrade opencv-python",
            )
            return False

        yunet_path = self.project_dir / "face_detection_yunet_2023mar.onnx"
        sface_path = self.project_dir / "face_recognition_sface_2021dec.onnx"
        try:
            self._download_model(self.YUNET_URL, yunet_path)
            self._download_model(self.SFACE_URL, sface_path)
            self.detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), 0.75, 0.3, 5000)
            self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        except Exception as error:
            self.detector = None
            self.recognizer = None
            messagebox.showerror(
                "No se pudieron preparar los modelos",
                "Se necesita conexión a Internet la primera vez para descargar YuNet y SFace.\n\n"
                f"Detalle: {error}",
            )
            return False
        return True

    def _download_model(self, url, destination):
        if destination.exists() and destination.stat().st_size > 100_000:
            return
        self.status.set(f"Descargando modelo: {destination.name}…")
        self.root.update_idletasks()
        temporary = destination.with_suffix(destination.suffix + ".download")
        try:
            urllib.request.urlretrieve(url, temporary)
            if temporary.stat().st_size < 100_000:
                raise OSError("El archivo descargado parece incompleto.")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    def _face_embedding(self, frame, face):
        aligned_face = self.recognizer.alignCrop(frame, face)
        feature = self.recognizer.feature(aligned_face)
        return np.asarray(feature, dtype=np.float32).reshape(1, -1)

    def _find_person(self, feature):
        best_id = None
        best_score = -1.0
        for person in self.people:
            known_feature = np.asarray(person["embedding"], dtype=np.float32).reshape(1, -1)
            score = float(self.recognizer.match(feature, known_feature, self.COSINE_MODE))
            if score > best_score:
                best_id, best_score = person["id"], score
        if best_score >= self.DEFAULT_THRESHOLD:
            return best_id, best_score
        return None, best_score

    def _register_person(self, feature, aligned_face):
        person_id = f"ID_{self.next_id:04d}"
        filename = f"{person_id}.jpg"
        image_path = self.faces_dir / filename
        if not cv2.imwrite(str(image_path), aligned_face):
            raise OSError(f"No se pudo guardar el rostro en {image_path}")
        self.people.append({"id": person_id, "image": filename, "embedding": feature.flatten().tolist()})
        self.next_id += 1
        self._save_database()
        return person_id

    def _process_frame(self, frame, register_new):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        output = frame.copy()
        labels = []
        new_count = 0

        if faces is not None:
            for face in faces:
                x, y, box_width, box_height = [int(value) for value in face[:4]]
                feature = self._face_embedding(frame, face)
                person_id, similarity = self._find_person(feature)
                aligned = self.recognizer.alignCrop(frame, face)
                is_new = person_id is None
                if is_new and register_new:
                    person_id = self._register_person(feature, aligned)
                    new_count += 1
                label = person_id if person_id else "Nuevo"
                color = (55, 220, 90) if person_id else (0, 190, 255)
                cv2.rectangle(output, (x, y), (x + box_width, y + box_height), color, 2)
                label_y = max(24, y - 9)
                cv2.putText(output, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
                labels.append((label, similarity, is_new))

        if new_count:
            self.status.set(f"Registradas {new_count} persona(s) nueva(s). IDs asignados y rostros guardados.")
        elif faces is not None and len(faces) > 0:
            known_count = sum(1 for label, _score, _new in labels if label != "Nuevo")
            new_faces = sum(1 for label, _score, _new in labels if label == "Nuevo")
            self.status.set(f"Rostros detectados: {len(faces)}  ·  IDs reconocidos: {known_count}  ·  Nuevos: {new_faces}")
        return output

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Selecciona una foto",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos los archivos", "*.*")],
        )
        if not path:
            return
        image = cv2.imread(path)
        if image is None:
            messagebox.showerror("No se pudo abrir", "El archivo seleccionado no es una imagen compatible.")
            return
        self.stop_camera()
        if not self._ensure_models():
            return
        self.current_image = self._process_frame(image, register_new=True)
        self._show_frame(self.current_image)
        self.status.set(f"Foto analizada. Personas guardadas: {len(self.people)}.")

    def start_capture_mode(self):
        if self.camera_running and self.camera_mode == "capture":
            self.capture_photo()
            return
        self._open_camera("capture")

    def start_live(self):
        self._open_camera("live")

    def _open_camera(self, mode):
        if self.camera_running:
            self.stop_camera()
        if not self._ensure_models():
            return
        camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not camera.isOpened():
            camera.release()
            messagebox.showerror("Cámara no disponible", "No se pudo abrir la cámara. Comprueba la conexión y vuelve a intentarlo.")
            return
        self.camera = camera
        self.camera_running = True
        self.camera_mode = mode
        self.status.set("Captura: encuadra los rostros y pulsa Captura otra vez para tomar la foto." if mode == "capture" else "Tiempo real: cada rostro nuevo recibirá un ID y se guardará una vez.")
        self._camera_frame()

    def _camera_frame(self):
        if not self.camera_running or self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok:
            height, width = frame.shape[:2]
            frame = cv2.resize(frame, (640, max(1, int(height * 640 / width))))
            self.last_frame = frame.copy()
            display_frame = cv2.flip(frame, 1) if self.mirror.get() else frame
            self.last_display = self._process_frame(display_frame, register_new=self.camera_mode == "live")
            self._show_frame(self.last_display)
            if self.camera_mode == "capture":
                self.status.set("Modo captura: pulsa Tomar foto para registrar los rostros nuevos.")
        else:
            self.status.set("No se pudo leer la cámara.")
        self.root.after(20, self._camera_frame)

    def capture_photo(self):
        if not self.camera_running or self.last_frame is None:
            messagebox.showinfo("Capturar foto", "Abre primero el modo Captura o Tiempo real.")
            return
        frame = cv2.flip(self.last_frame, 1) if self.mirror.get() else self.last_frame.copy()
        self._release_camera()
        self.current_image = self._process_frame(frame, register_new=True)
        self._show_frame(self.current_image)
        self.status.set(f"Foto capturada. Personas guardadas: {len(self.people)}.")

    def _release_camera(self):
        self.camera_running = False
        self.camera_mode = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def stop_camera(self):
        self._release_camera()
        self.canvas.delete("all")
        self.status.set("Cámara detenida. Elige Foto, Captura o Tiempo real.")

    def _show_frame(self, frame):
        canvas_width = max(self.canvas.winfo_width(), 2)
        canvas_height = max(self.canvas.winfo_height(), 2)
        height, width = frame.shape[:2]
        factor = min(canvas_width / width, canvas_height / height)
        size = (max(1, int(width * factor)), max(1, int(height * factor)))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        success, encoded = cv2.imencode(".png", resized)
        if not success:
            return
        self.photo = tk.PhotoImage(master=self.root, data=base64.b64encode(encoded.tobytes()))
        self.canvas.delete("all")
        x = (canvas_width - size[0]) // 2
        y = (canvas_height - size[1]) // 2
        self.canvas.create_image(x, y, anchor="nw", image=self.photo)

    def close(self):
        self._release_camera()
        self.root.destroy()


if __name__ == "__main__":
    app_window = tk.Tk()
    app = RegistroRostrosApp(app_window)
    app_window.mainloop()
