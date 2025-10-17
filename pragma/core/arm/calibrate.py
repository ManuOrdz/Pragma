import argparse
import json
import sys
import time

import cv2
import numpy as np
import pygame
from recap import URI
from recap import CfgNode as CN

from pragma.core.arm import Arm
from pragma.core.exceptions import ChessboardNotLocatedException
from pragma.corner_detection.detect_corners import find_corners


def save_calibration_object(object: np.array, file_name, out_folder):
    """Save recorded points in JSON file."""
    uri = URI(out_folder)
    uri.mkdir(parents=True, exist_ok=True)
    filepath = uri / f"{file_name}.json"

    object = object.tolist()
    with open(str(filepath), "w") as f:
        json.dump(object, f, indent=4)
    print(f"{file_name} saved in {filepath}")


def draw_text(screen, text, pos, size=20, color=(0, 0, 0)):
    """Draw text on the pygame window."""
    font = pygame.font.SysFont("Arial", size)
    surface = font.render(text, True, color)
    screen.blit(surface, pos)


def capture_camera_calibration_points(args):
    """
    Capture and save calibration points detected from the camera feed using corner detection.

    This function initializes a video stream from the default camera device, periodically processes
    frames to detect chessboard or marker corners using the provided corner detection configuration,
    and visually displays the detected points in real-time. Once detected, the points are saved as
    part of the camera calibration data for later transformation mapping between the camera and the
    robotic arm coordinate systems.

    The detection loop continues until corners are successfully located or the user presses 'Q' to
    terminate the session manually.

    Args:
        args (Namespace): Command-line arguments object containing the output directory path for
                          saving the detected calibration points (e.g., `args.out`).

    Raises:
        ChessboardNotLocatedException: If the corner detection fails in the current frame.

    Side Effects:
        - Opens a real-time OpenCV window for visualization.
        - Saves calibration points to disk when detection succeeds.
        - Releases camera resources upon completion.
    """

    # Load configuration for corner detection
    cfg = CN.load_yaml_with_base("config://corner_detection.yaml")

    # Initialize camera stream
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_time = time.time()
    process_interval = 5  # seconds between frame processing
    corners = None

    # Create persistent OpenCV window for visualization
    cv2.namedWindow("Corner Detection", cv2.WINDOW_NORMAL)

    while corners is None:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        frame = cv2.flip(frame, 0)
        frame = cv2.flip(frame, 1)

        current_time = time.time()

        # Process frame periodically to reduce CPU load
        if current_time - last_time >= process_interval:
            try:
                corners = find_corners(cfg, frame)
                last_time = current_time
            except ChessboardNotLocatedException as e:
                print(f"[WARN] {e}")
                corners = None

        # Draw detected corner points on frame
        if corners is not None:
            for x, y in corners.astype(int):
                cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        # Display real-time video feed
        cv2.imshow("Corner Detection", frame)

        # Exit manually with 'Q' key
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    # Save calibration data once corners are successfully detected
    save_calibration_object(np.array(corners, dtype=int), "camera_pts", args.out)

    # Release camera and destroy OpenCV windows
    cap.release()
    cv2.destroyAllWindows()


def calibrate_arm_reference_points(arm, args):
    """
    Register or fine-tune up to three calibration points for the robotic arm.

    This function allows an operator to record or adjust reference points used for
    robot-to-camera calibration. If previous calibration data exists, the points
    are loaded and visited sequentially for fine adjustment. Otherwise, a new set of
    default reference points is created. The operator can move the robot manually
    using the arrow keys and save each adjusted position by pressing the SPACE key.

    The calibration process handles up to three points and overwrites previous
    calibration data upon saving. The function provides a simple visual interface
    using Pygame for real-time feedback.

    Args:
        arm (Arm): The robotic arm control object providing motion commands.
        args (Namespace): Command-line arguments containing the output folder path
                          where the calibration points will be saved.

    Workflow:
        1. Load existing calibration points if available.
        2. Move the robot sequentially to each point.
        3. Adjust fine position using keyboard arrow keys.
        4. Save adjusted points when confirmed by the operator.
        5. Save all points at the end of calibration.

    Controls:
        ↑ / ↓ / ← / → : Move robot incrementally.
        SPACE         : Save adjusted point and move to next.
        Q             : Quit calibration early.

    Notes:
        - Only three calibration points are used.
        - Existing calibration data is overwritten upon saving.
        - If the user quits early, unsaved points will be discarded.

    Side Effects:
        - Opens a Pygame window for calibration.
        - Saves updated calibration points to disk.
        - Moves the robotic arm in real-time.
    """

    arm_pts_path = URI(args.out) / "arm_pts.json"
    cal_pts = []

    # Attempt to load previous calibration points
    if arm_pts_path.exists():
        with open(str(arm_pts_path), "r") as f:
            data = json.load(f)
            cal_pts = np.array(data)
        print(
            f"🔄 {len(cal_pts)} previous calibration points found. Starting fine adjustment."
        )
    else:
        print("🆕 No existing calibration found. Starting new calibration sequence.")
        cal_pts = np.array(
            [[130, -90], [130, 70], [300, 70], [300, -90]]
        )  # Default reference points
        save_calibration_object(cal_pts, "arm_pts", args.out)

    intermedian_pt = (200, 0, 0, 0)

    # Initialize the Pygame interface
    pygame.init()
    screen = pygame.display.set_mode((400, 400))
    pygame.display.set_caption("Arm Calibration (up to 3 points)")

    running = True
    current_point = 0
    total_points = 4

    print("\n⚙️  Use arrow keys to move the robot.")
    print("🔘 Press SPACE to save the adjusted point.")
    print("❌ Press Q to exit without completing all points.\n")

    while running:
        arm.device.move_to(*intermedian_pt)
        # Move to the current calibration point
        target_x, target_y = cal_pts[current_point]
        print(
            f"➡️  Moving to point {current_point + 1}/{total_points}: ({target_x:.2f}, {target_y:.2f})"
        )
        arm.device.move_to(target_x, target_y, -35, 0)
        time.sleep(1.2)

        adjusting = True
        while adjusting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    adjusting = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_UP:
                        arm.device.move_rel(0, 1)
                    elif event.key == pygame.K_DOWN:
                        arm.device.move_rel(0, -1)
                    elif event.key == pygame.K_LEFT:
                        arm.device.move_rel(-1, 0)
                    elif event.key == pygame.K_RIGHT:
                        arm.device.move_rel(1, 0)

                    # Save adjusted calibration point
                    elif event.key == pygame.K_SPACE:
                        pose, joint = arm.device.get_pose()
                        cal_pts[current_point] = [pose.x, pose.y]
                        print(
                            f"✅ Point {current_point + 1} saved at ({pose.x:.2f}, {pose.y:.2f})"
                        )
                        adjusting = False
                        break

                    # Abort calibration process
                    elif event.key == pygame.K_q:
                        print("❌ Calibration interrupted by user.")
                        running = False
                        adjusting = False
                        break

            # Render calibration UI
            screen.fill((255, 255, 255))
            draw_text(screen, f"Adjusting point {current_point + 1}/3", (100, 60))
            draw_text(screen, "Use ↑ ↓ ← → to move", (80, 120))
            draw_text(screen, "Press SPACE to save", (80, 160))
            draw_text(screen, "Press Q to exit", (120, 200))
            pygame.display.flip()
            time.sleep(0.05)

        current_point += 1
        if current_point >= total_points or not running:
            running = False

    pygame.quit()

    # Save updated calibration points
    if len(cal_pts) > 0:
        save_calibration_object(cal_pts, "arm_pts", args.out)
        print(
            f"💾 Calibration completed. {len(cal_pts)} points saved in {arm_pts_path}"
        )
    else:
        print("⚠️ No calibration points were saved.")


def compute_affine_calibration_matrix(args):
    """
    Compute the affine transformation matrix between camera and robotic arm coordinate systems.

    This function loads two sets of corresponding calibration points — one from the camera
    coordinate space and another from the robotic arm coordinate space — and computes a
    2x3 affine transformation matrix that maps positions between both reference frames.
    The resulting matrix defines the linear transformation and translation parameters
    needed to convert points detected by the camera into equivalent coordinates for
    the robotic arm.

    Args:
        args (Namespace): Command-line arguments containing the output directory path where
                          the calibration files are stored.

    Input Files:
        - camera_pts.json : Contains camera-space calibration points (source points).
        - arm_pts.json    : Contains robotic arm-space calibration points (destination points).

    Output:
        - calibration.json : Stores the resulting 2x3 affine transformation matrix.

    Workflow:
        1. Load the source (camera) and destination (arm) calibration points.
        2. Compute the affine transformation using OpenCV.
        3. Save the resulting matrix for later coordinate mapping operations.

    Raises:
        FileNotFoundError: If any of the input JSON files are missing.
        ValueError: If the number of points is insufficient to compute an affine transformation.

    Returns:
        None: The computed transformation matrix is saved to disk.

    """

    src_pts = URI(args.out) / "camera_pts.json"
    dst_pts = URI(args.out) / "arm_pts.json"

    # Validate file existence
    if not src_pts.exists() or not dst_pts.exists():
        raise FileNotFoundError(
            "Missing calibration files: camera_pts.json or arm_pts.json"
        )

    # Load calibration points
    with open(str(src_pts), "r") as f:
        src = json.load(f)

    with open(str(dst_pts), "r") as f:
        dst = json.load(f)

    src = np.array(src, dtype=np.float32)
    dst = np.array(dst, dtype=np.float32)

    if src.shape[0] < 3 or dst.shape[0] < 3:
        raise ValueError(
            "At least three calibration points are required to compute the affine matrix."
        )

    # Compute 2x3 affine transformation
    M = cv2.getAffineTransform(src[:3, :], dst[:3, :])

    # Save transformation matrix
    save_calibration_object(M, "calibration", args.out)
    print(
        f"💾 Calibration matrix successfully saved to {URI(args.out) / 'calibration.json'}"
    )


if __name__ == "__main__":
    """
    Entry point for performing a full robot-to-camera calibration sequence.

    This script provides a command-line interface to execute the full calibration process
    between a camera system and a robotic arm. It supports loading existing calibration
    files, performing new calibrations, and saving the resulting affine transformation matrix.

    The process includes:
        1. Capturing calibration points from the camera.
        2. Recording corresponding calibration points from the robotic arm.
        3. Computing and saving the affine transformation matrix between both coordinate spaces.

    Command-line Arguments:
        --out (str): Output directory for calibration files (default: "config/arm/calibration").
        --config (str): Path to the YAML configuration for corner detection.

    Behavior:
        - If a calibration file already exists, the user will be prompted to confirm
          whether to reuse it or start a new calibration.
        - If no existing calibration is found, a new one will be performed automatically.

    Example:
        >>> python calibrate_arm_camera.py --out config/arm/calibration
    """

    parser = argparse.ArgumentParser(
        description="Keyboard-based interface to perform robot-to-camera calibration."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="config/arm/calibration",
        help="Output folder where calibration files will be saved.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config://corner_detection.yaml",
        help="Path to the configuration file for corner detection.",
    )
    args = parser.parse_args()

    # 🔍 Check for existing calibration
    calibration_file = URI(args.out) / "calibration.json"
    calibration_exists = calibration_file.exists()

    if calibration_exists:
        print(f"✅ Existing calibration found at: {calibration_file}")

        # Ask user whether to recalibrate
        user_input = (
            input("🔁 Do you want to perform a new calibration? (y/n): ")
            .strip()
            .lower()
        )
        if user_input not in ["y", "yes"]:
            print("✅ Using existing calibration. Exiting...")
            sys.exit(0)
        else:
            print("⚙️ Starting recalibration process...")
    else:
        print("⚙️ No existing calibration found. Starting new calibration process...")

    # 🦾 Initialize robotic arm connection
    arm = Arm()

    if not arm.device:
        print("❌ No Dobot device detected. Exiting...")
        sys.exit(1)

    # 🎯 Run calibration steps
    capture_camera_calibration_points(args)
    calibrate_arm_reference_points(arm, args)
    compute_affine_calibration_matrix(args)

    # 🔚 Close connection and finish
    arm.reset()
    arm.close()
    print("✅ Calibration process completed successfully.")
