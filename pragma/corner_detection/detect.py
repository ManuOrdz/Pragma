import threading
import time

import cv2
from recap import CfgNode as CN

from pragma.core.exceptions import ChessboardNotLocatedException

# Importar la versión segura
from pragma.corner_detection.detect_corners import find_corners


class ThreadedCamera:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.ret, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.running = True

        # Hilo para la captura
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.ret, self.frame = ret, frame
            else:
                print("[WARN] No se pudo leer frame")

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else (
                False,
                None,
            )

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()


if __name__ == "__main__":
    # Cargar configuración
    cfg = CN.load_yaml_with_base("config://corner_detection.yaml")

    cam = ThreadedCamera(0)  # 0 -> cámara por defecto
    last_time = time.time()
    process_interval = 5  # segundos
    corners = None
    # Crear ventana fija una sola vez
    cv2.namedWindow("Detección de esquinas")

    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            continue

        # Invertir frame

        frame = cv2.flip(frame, 0)
        frame = cv2.flip(frame, 1)

        current_time = time.time()

        if current_time - last_time >= process_interval:
            try:
                corners = find_corners(cfg, frame)
                last_time = current_time
            except ChessboardNotLocatedException as e:
                print(f"[WARN] {e}")
                corners = None

        if corners is not None:
            for x, y in corners.astype(int):
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Usar siempre el mismo nombre de ventana
        cv2.imshow("Detección de esquinas", frame)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

    cam.stop()
    cv2.destroyAllWindows()
