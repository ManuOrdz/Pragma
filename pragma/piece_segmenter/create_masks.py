"""Script to create the piece classification dataset.

Based on the four chessboard corner points which are supplied as labels, this module is responsible for warping the image and cutting out the squares.
Note that before running this module requires the rendered dataset to be downloaded and split (see the :mod:`chesscog.data_synthesis` module for more information).

Note that script is different to :mod:`chesscog.core.piece_classifier.create_dataset` because the squares are cropped differently.

.. code-block:: console

    $ python -m chesscog.piece_classifier.create_dataet --help p
    usage: create_dataset.py [-h]

    Create the dataset for piece classification.

    optional arguments:
      -h, --help  show this help message and exit
"""

import argparse
import json
from pathlib import Path

import chess
import cv2
import numpy as np
import torch
from PIL import Image
from recap import URI
from segment_anything import SamPredictor, sam_model_registry

from chesscog.core import DEVICE, sort_corner_points
from chesscog.core.dataset import piece_name

RENDERS_DIR = URI("data://render")
OUT_DIR = URI("data://masks")
SQUARE_SIZE = 50
BOARD_SIZE = 8 * SQUARE_SIZE
IMG_SIZE = BOARD_SIZE * 2
MARGIN = (IMG_SIZE - BOARD_SIZE) / 2
MIN_HEIGHT_INCREASE, MAX_HEIGHT_INCREASE = 1, 3
MIN_WIDTH_INCREASE, MAX_WIDTH_INCREASE = 0.25, 1
OUT_WIDTH = int((1 + MAX_WIDTH_INCREASE) * SQUARE_SIZE)
OUT_HEIGHT = int((1 + MAX_HEIGHT_INCREASE) * SQUARE_SIZE)


def crop_square(img: np.ndarray, square: chess.Square, turn: chess.Color) -> np.ndarray:
    """Crop a chess square from the warped input image for piece classification.

    Args:
        img (np.ndarray): the warped input image
        square (chess.Square): the square to crop
        turn (chess.Color): the current player

    Returns:
        np.ndarray: the cropped square
    """

    rank = chess.square_rank(square)
    file = chess.square_file(square)
    if turn == chess.WHITE:
        row, col = 7 - rank, file
    else:
        row, col = rank, 7 - file
    height_increase = MIN_HEIGHT_INCREASE + (
        MAX_HEIGHT_INCREASE - MIN_HEIGHT_INCREASE
    ) * ((7 - row) / 7)
    left_increase = (
        0
        if col >= 4
        else MIN_WIDTH_INCREASE
        + (MAX_WIDTH_INCREASE - MIN_WIDTH_INCREASE) * ((3 - col) / 3)
    )
    right_increase = (
        0
        if col < 4
        else MIN_WIDTH_INCREASE
        + (MAX_WIDTH_INCREASE - MIN_WIDTH_INCREASE) * ((col - 4) / 3)
    )
    x1 = int(MARGIN + SQUARE_SIZE * (col - left_increase))
    x2 = int(MARGIN + SQUARE_SIZE * (col + 1 + right_increase))
    y1 = int(MARGIN + SQUARE_SIZE * (row - height_increase))
    y2 = int(MARGIN + SQUARE_SIZE * (row + 1))
    width = x2 - x1
    height = y2 - y1
    cropped_piece = img[y1:y2, x1:x2]
    if col < 4:
        cropped_piece = cv2.flip(cropped_piece, 1)
    result = np.zeros((OUT_HEIGHT, OUT_WIDTH, 3), dtype=cropped_piece.dtype)
    result[OUT_HEIGHT - height :, :width] = cropped_piece
    return result


def warp_chessboard_image(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Warp the image of the chessboard onto a regular grid.

    Note: this method is different to :meth:`chesscog.core.piece_classifier.create_dataset.warp_chessboard_image` because the the warped image will be bigger.

    Args:
        img (np.ndarray): the image of the chessboard
        corners (np.ndarray): pixel locations of the four corner points

    Returns:
        np.ndarray: the warped image
    """

    src_points = sort_corner_points(corners)
    dst_points = np.array(
        [
            [MARGIN, MARGIN],  # top left
            [BOARD_SIZE + MARGIN, MARGIN],  # top right
            [BOARD_SIZE + MARGIN, BOARD_SIZE + MARGIN],  # bottom right
            [MARGIN, BOARD_SIZE + MARGIN],  # bottom left
        ],
        dtype=np.float32,
    )
    transformation_matrix, mask = cv2.findHomography(src_points, dst_points)
    warp_image = cv2.warpPerspective(img, transformation_matrix, (IMG_SIZE, IMG_SIZE))
    return warp_image, transformation_matrix


def _extract_mask_from_sample(
    img: np.ndarray, boxes: np.ndarray, predictor
) -> np.ndarray:
    predictor.set_image(img)

    input_boxes = torch.tensor(boxes).to(device=DEVICE)

    transformed_boxes = predictor.transform.apply_boxes_torch(
        input_boxes, img.shape[:2]
    )
    masks, _, _ = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )
    return masks.cpu().numpy().astype("uint8")


def _boxes_to_pts(boxes: list):
    boxes_pts = []
    transformed_boxes = []
    for x_min, y_min, w, h in boxes:
        pts = [
            [x_min, y_min],  # esquina superior izquierda
            [x_min + w, y_min],  # superior derecha
            [x_min + w, y_min + h],  # inferior derecha
            [x_min, y_min + h],  # inferior izquierda
        ]
        boxes_pts.append(pts)

    boxes_pts = np.array(boxes_pts, dtype=np.float32)

    return boxes_pts


def _pts_to_boxes(transformed_pts: np.ndarray):
    transformed_boxes = []
    for pts in transformed_pts:
        x_coords = pts[:, 0]
        y_coords = pts[:, 1]

        x_t = np.min(x_coords)
        y_t = np.min(y_coords)
        w_t = np.max(x_coords)
        h_t = np.max(y_coords)

        transformed_boxes.append([x_t, y_t, w_t, h_t])

    return np.array(transformed_boxes)


def _extract_transform_boxes(M: np.ndarray, boxes: list) -> np.ndarray:
    boxes_pts = _boxes_to_pts(boxes)
    transformed_boxes = cv2.perspectiveTransform(boxes_pts, M)
    return _pts_to_boxes(transformed_boxes)


def _extract_squares_from_sample(
    id: str,
    predictor,
    subset: str = "",
    input_dir: Path = RENDERS_DIR,
    output_dir: Path = OUT_DIR,
):
    img = cv2.imread(str(input_dir / subset / (id + ".png")))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with (input_dir / subset / (id + ".json")).open("r") as f:
        label = json.load(f)

    corners = np.array(label["corners"], dtype=np.float32)
    unwarped, transformation_matrix = warp_chessboard_image(img, corners)

    boxes = [piece["box"] for piece in label["pieces"]]
    boxes_unwarped = _extract_transform_boxes(transformation_matrix, boxes)

    board = chess.Board(label["fen"])
    masks = _extract_mask_from_sample(unwarped, boxes_unwarped, predictor)
    idx = 0

    for square, piece in board.piece_map().items():
        mask = masks[idx] * 255

        mask_img = mask.repeat(3, axis=0)
        mask_img = np.transpose(mask_img, (1, 2, 0))

        idx += 1
        piece_img = crop_square(mask_img, square, label["white_turn"])
        with Image.fromarray(piece_img) as piece_img:
            piece_img.save(
                output_dir
                / subset
                / piece_name(piece)
                / f"{id}_{chess.square_name(square)}.png"
            )


def _create_folders(subset: str, output_dir: Path):
    for piece_type in chess.PIECE_TYPES:
        for color in chess.COLORS:
            piece = chess.Piece(piece_type, color)
            folder = output_dir / subset / piece_name(piece)
            folder.mkdir(parents=True, exist_ok=True)


def create_dataset(input_dir: Path = RENDERS_DIR, output_dir: Path = OUT_DIR):
    """Create the piece classification dataset.

    Args:
        input_dir (Path, optional): the input folder of the rendered images. Defaults to ``data://render``.
        output_dir (Path, optional): the output folder. Defaults to ``data://pieces``.
    """
    sam_checkpoint = URI("models://piece_segmenter/SAM/sam_vit_b_01ec64.pth")
    model_type = "vit_b"

    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=DEVICE)

    predictor = SamPredictor(sam)

    for subset in ("train", "val", "test"):
        _create_folders(subset, output_dir)
        samples = list((input_dir / subset).glob("*.png"))
        for i, img_file in enumerate(samples):
            if len(samples) > 100 and i % int(len(samples) / 100) == 0:
                print(f"{i / len(samples) * 100:.0f}%")
            _extract_squares_from_sample(
                img_file.stem, predictor, subset, input_dir, output_dir
            )


if __name__ == "__main__":
    argparse.ArgumentParser(
        description="Create the dataset for piece classification."
    ).parse_args()
    create_dataset()
