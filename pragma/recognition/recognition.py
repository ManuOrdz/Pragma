import time

import cv2
from recap import URI

from chesscog.recognition import ChessRecognizer
from pragma.corner_detection.detect import ThreadedCamera


def recognize_board(recognizer, img, color: bool = True):
    board, *_ = recognizer.predict(img, color)

    return board


if __name__ == "__main__":
    cap = ThreadedCamera(0)
    classifiers_folder = URI("models://transfer_learning")

    recognizer = ChessRecognizer(classifiers_folder)

    last_time = time.time()
    process_interval = 10

    cv2.namedWindow("Detect")

    while True:
        # _, frame = cap.read()
        # frame = cv2.flip(frame, 0)
        # frame = cv2.flip(frame, 1)
        #
        frame = cv2.imread(URI("data://transfer_learning/images/train/000.png"))
        current_time = time.time()
        if current_time - last_time >= process_interval:
            board = recognize_board(recognizer, frame)
            print(board)

            last_time = current_time

        cv2.imshow("Detect", frame)

        if cv2.waitKey(10) == ord("q"):
            break

    cap.stop()
