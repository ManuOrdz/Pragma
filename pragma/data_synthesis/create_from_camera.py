import json
import threading
import time
from io import BytesIO

import cairosvg
import chess
import chess.svg
import cv2
import numpy as np
from PIL import Image
from recap import URI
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


def load_fens(fens_path):
    with open(fens_path, "r") as f:
        return [line.strip() for line in f.readlines()]


def save_image(image, fen, output_dir, idx):
    save_img = f"{idx}".zfill(3) + ".png"
    save_fen = f"{idx}".zfill(3) + ".json"
    cv2.imwrite(output_dir / "train" / save_img, image)
    with open(output_dir / "train" / save_fen, "w", encoding="utf-8") as f:
        json.dump({"white_turn": True, "fen": fen}, f, indent=4, ensure_ascii=False)

    print("Image saved at", output_dir / "train" / save_img)
    print("Fen saved at", output_dir / "train" / save_fen)


def svg2png(svg_img):
    img_png = cairosvg.svg2png(svg_img)
    img = Image.open(BytesIO(img_png)).convert("RGB")
    return np.array(img)


def reference_img(fen):
    board = chess.Board(fen=fen)
    board_svg = chess.svg.board(board)
    board_img = svg2png(board_svg)
    board_rc = cv2.cvtColor(board_img, cv2.COLOR_BGR2RGB)

    board_rc = cv2.resize(
        board_rc, (int(board_rc.shape[1] / 1.5), int(board_rc.shape[0] / 1.5))
    )
    return board_rc


if __name__ == "__main__":
    # Cargar configuración
    cfg = CN.load_yaml_with_base("config://corner_detection.yaml")

    data_dir = URI("data://transfer_learning")
    fens_path = data_dir / "fens.txt"
    output_dir = data_dir / "images"

    fens = load_fens(fens_path)

    print(f"Found {len(fens)} fens")

    cam = ThreadedCamera(2)  # 0 -> cámara por defecto
    last_time = time.time()
    process_interval = 5  # segundos
    corners = None
    idx = 0  # indice del fen a capturar
    key = "aux"  # inicializamos con un valor que no se va a usar

    # Crear ventana fija una sola vez
    cv2.namedWindow(
        "Detección de esquinas",
    )

    while (idx <= len(fens)) or (key != ord("q")):
        while idx < len(fens):
            ret, frame = cam.read()
            if not ret or frame is None:
                continue

            # Invertir frame

            frame = cv2.flip(frame, 0)
            frame = cv2.flip(frame, 1)

            vis = frame.copy()
            board_rfc = reference_img(fens[idx])

            current_time = time.time()

            if current_time - last_time >= process_interval:
                try:
                    corners = find_corners(cfg, vis)
                    last_time = current_time
                except ChessboardNotLocatedException as e:
                    print(f"[WARN] {e}")
                    corners = None

            if corners is not None:
                for x, y in corners.astype(int):
                    cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)

            # Usar siempre el mismo nombre de ventana

            vis[: board_rfc.shape[0], : board_rfc.shape[1]] = board_rfc

            cv2.imshow("Detección de esquinas", vis)

            key = cv2.waitKey(5)

            if key == ord("s"):
                save_image(frame, fens[idx], output_dir, idx)
                idx += 1

            if key == ord("q"):
                idx = 100
                break

    cam.stop()
    cv2.destroyAllWindows()
