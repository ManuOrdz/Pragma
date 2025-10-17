import time
import typing

from pydobotplus import Dobot
from serial.tools import list_ports


class Arm:
    """
    A high-level interface for controlling a Dobot robotic arm.

    This class provides methods to:
    - Initialize and connect to the robotic arm.
    - Reset the arm to a safe default position.
    - Detect and connect to an available communication port.
    - Access the underlying Dobot API interface.

    Attributes:
        port (str): The communication port used to connect with the robotic arm.
        device (Dobot): The Dobot device interface for sending commands.
    """

    def __init__(self):
        """Initialize the arm, connect to Dobot, and reset to a safe state."""
        self.port = self.get_available_port()
        self.device = self.get_arm_interface()
        if not self.device:
            raise ConnectionError("Failed to connect to Dobot device.")
        self.device._set_ptp_jump_params(35, 200)
        self.device.home()
        self.reset()

    def close(self):
        if self.device:
            self.device.close()

    def reset(self):
        """Reset the arm to a default neutral position and disable suction."""
        if not self.device:
            raise RuntimeError("Dobot device is not connected.")

        self.device.move_to(200, 0, 170, 0)
        time.sleep(1)
        self.device.grip(True)
        time.sleep(1)
        self.device.suck(False)

    def get_available_port(self):
        """Return the first available communication port for the Dobot."""

        available_ports = list_ports.comports()
        for port in available_ports:
            port_name = getattr(port, "name")
            if port_name.find("U") > 0:
                print(port_name)
                device_name = port.device

        return device_name

    def get_arm_interface(self):
        """Establish and return the Dobot device interface."""

        try:
            device = Dobot(self.port)
            print(f"Connected to Dobot on port: {self.port}")
            return device
        except Exception as e:
            print("Failed to connect with pydobot:", e)
            return None

    def pick_and_place(self, x1, y1, x2, y2, z=-35, r=-45):
        """
        Execute a complete pick-and-place movement sequence.

        This function performs a coordinated sequence of robotic arm actions:
        1. Move to an initial safe position.
        2. Move to the grip position (x1, y1, z, r) and close the gripper.
        3. Wait briefly to ensure the object is secured.
        4. Move to the drop position (x2, y2, z, r) and release the object.
        5. Return the arm to its reset state.

        Args:
            x1 (float): X-coordinate of the grip (pick) position.
            y1 (float): Y-coordinate of the grip (pick) position.
            x2 (float): X-coordinate of the drop position.
            y2 (float): Y-coordinate of the drop position.
            z (float, optional): Z-height for grip and drop operations. Defaults to 10.
            r (float, optional): Rotation angle for grip and drop operations. Defaults to 45.
        """

        if not self.device:
            raise RuntimeError("Dobot device is not connected.")

        # Define a safe initial position before starting the sequence
        init_pos = (200, 0, 0, 0)

        z_travel = 40

        # Ensure the gripper is open and move to the initial position
        self.device.grip(False)
        self.device.move_to(*init_pos)

        # Move to the grip (pick) position and close the gripper
        self.device.move_to(x=x1, y=y1, z=z + z_travel, r=r)
        self.device.move_to(x=x1, y=y1, z=z, r=r)
        time.sleep(1)
        self.device.grip(True)
        time.sleep(1)
        # Pause to ensure the object is firmly gripped
        self.device.move_to(x=x1, y=y1, z=z + z_travel, r=r)

        # Move to the drop position and release the object
        self.device.move_to(x=x2, y=y2, z=z + z_travel, r=r)
        self.device.move_to(x=x2, y=y2, z=z, r=r)
        time.sleep(1)
        self.device.grip(False)
        time.sleep(1)  # Pause to ensure the object is released
        self.device.move_to(x=x2, y=y2, z=z + z_travel, r=r)

        # Reset the robotic arm to its default state
        self.reset()
