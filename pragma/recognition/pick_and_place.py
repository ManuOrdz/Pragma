import json
import threading
import time

import cv2
import numpy as np
from recap import URI
from recap import CfgNode as CN

from pragma.core.arm import Arm
from pragma.core.coordinates import transform_camera_to_arm_coordinates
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


def get_pick_pts(cx, cy):
    calibration_file = URI("config://arm/calibration") / "calibration.json"

    with open(calibration_file) as f:
        M = json.load(f)

    x, y = transform_camera_to_arm_coordinates(M, cx, cy)
    return x, y


if __name__ == "__main__":
    # Cargar configuración
    cfg = CN.load_yaml_with_base("config://corner_detection.yaml")

    cam = ThreadedCamera(0)  # 0 -> cámara por defecto
    last_time = time.time()
    process_interval = 5  # segundos
    corners = None

    detect = False

    arm = Arm()
    # Crear ventana fija una sola vez
    cv2.namedWindow("Detección de esquinas")

    while True:
        _, frame = cam.read()

        frame = cv2.flip(frame, 0)
        frame = cv2.flip(frame, 1)

        height = frame.shape[0]
        width = frame.shape[1]

        mask = np.zeros((height, width), dtype=np.uint8)

        res = frame.copy()

        current_time = time.time()

        if current_time - last_time >= process_interval:
            try:
                corners = find_corners(cfg, frame)
                last_time = current_time
            except ChessboardNotLocatedException as e:
                print(f"[WARN] {e}")
                corners = None

        if corners is not None:
            # for x, y in corners.astype(int):
            #     cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

            points = np.array([corners], dtype=np.int32)
            cv2.fillPoly(mask, points, (255))
            res = cv2.bitwise_and(frame, frame, mask=mask)

            hsv = cv2.cvtColor(res, cv2.COLOR_BGR2HSV)
            lower_boundary = np.array([50, 255, 0])
            upper_boundary = np.array([255, 255, 255])
            mask = cv2.inRange(hsv, lower_boundary, upper_boundary)
            res = cv2.bitwise_and(res, res, mask=mask)

            img_gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)

            blur = cv2.blur(img_gray, (10, 10))

            ret, im = cv2.threshold(blur, 1, 255, cv2.THRESH_OTSU)
            contours, hierarchy = cv2.findContours(
                im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            res = cv2.drawContours(frame, contours, -1, (0, 255, 75), 2)

            for i in contours:
                M = cv2.moments(i)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.circle(frame, (cx, cy), 7, (0, 0, 255), -1)
                    cv2.putText(
                        frame,
                        "center",
                        (cx - 20, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        2,
                    )
                # print(f"x: {cx} y: {cy}")

                x, y = get_pick_pts(cx, cy)
                print(x, y)

        # Usar siempre el mismo nombre de ventana
        cv2.imshow("Detección de esquinas", frame)

        key = cv2.waitKey(10)
        if key & 0xFF == ord("p"):
            arm.pick_and_place(x, y, 290, 80)

        if key & 0xFF == ord("q"):
            break

    cam.stop()
    cv2.destroyAllWindows()
