"""ESP32 serial connection management."""

import serial
import serial.tools.list_ports
from typing import Optional, List
import time


class SerialConnection:
    """Manages serial connection to ESP32 robot controller."""

    BAUD_RATE = 115200
    TIMEOUT = 2.0
    RESET_DELAY = 2.0  # Wait for ESP32 to reset after connection

    def __init__(self, port: Optional[str] = None):
        """Initialize connection.

        Args:
            port: Serial port path. If None, will auto-detect.
        """
        self.port = port
        self._serial: Optional[serial.Serial] = None

    @staticmethod
    def list_ports() -> List[str]:
        """List all available serial ports."""
        return [port.device for port in serial.tools.list_ports.comports()]

    @staticmethod
    def find_esp32() -> Optional[str]:
        """Auto-detect ESP32 serial port.

        Returns:
            Port path if found, None otherwise.
        """
        # Priority patterns (checked in order)
        priority_patterns = [
            "cu.usbserial",   # macOS USB serial (highest priority)
            "ttyUSB",         # Linux USB
        ]

        # Find all potential candidates
        candidates = []

        for port_info in serial.tools.list_ports.comports():
            device = port_info.device
            description = port_info.description.lower()

            # Skip Bluetooth ports
            if "bluetooth" in device.lower() or "bluetooth" in description:
                continue

            # Check priority patterns first
            for i, pattern in enumerate(priority_patterns):
                if pattern.lower() in device.lower():
                    candidates.append((i, device))
                    break
            else:
                # Check for ESP32 in description
                if "cp210" in description or "ch340" in description or "esp" in description:
                    candidates.append((100, device))

        # Return highest priority match
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]

        return None

    @property
    def is_connected(self) -> bool:
        """Check if serial port is open."""
        return self._serial is not None and self._serial.is_open

    def connect(self, wait_ready: bool = True) -> bool:
        """Open serial connection.

        Args:
            wait_ready: If True, wait for "OK READY" from ESP32.

        Returns:
            True if connection successful, False otherwise.
        """
        # Auto-detect port if not specified
        if self.port is None:
            self.port = self.find_esp32()

        if self.port is None:
            return False

        try:
            self._serial = serial.Serial(
                self.port,
                self.BAUD_RATE,
                timeout=self.TIMEOUT
            )

            # Wait for ESP32 to reset
            time.sleep(self.RESET_DELAY)

            # Clear any pending boot garbage
            self._serial.reset_input_buffer()

            if wait_ready:
                # Wait for READY message (sent on boot)
                start = time.time()
                while time.time() - start < 3.0:
                    if self._serial.in_waiting:
                        try:
                            line = self._serial.readline().decode('utf-8', errors='ignore').strip()
                            if "READY" in line:
                                return True
                        except UnicodeDecodeError:
                            continue
                # If no READY, try ping with retries
                for _ in range(3):
                    self._serial.reset_input_buffer()
                    if self.ping():
                        return True
                    time.sleep(0.5)
                return False
            else:
                return self.ping()

        except serial.SerialException as e:
            print(f"Connection error: {e}")
            self._serial = None
            return False

    def disconnect(self) -> None:
        """Close serial connection."""
        if self._serial:
            self._serial.close()
            self._serial = None

    def send(self, command: str) -> str:
        """Send command and return response.

        Args:
            command: Command string (without newline).

        Returns:
            Response string.

        Raises:
            ConnectionError: If not connected.
            TimeoutError: If no response received.
        """
        if not self.is_connected:
            raise ConnectionError("Not connected to ESP32")

        # Send command
        self._serial.write(f"{command}\n".encode())
        self._serial.flush()

        # Read response (with decode error handling for boot garbage)
        try:
            response = self._serial.readline().decode('utf-8', errors='ignore').strip()
        except UnicodeDecodeError:
            response = ""

        if not response:
            raise TimeoutError(f"No response to command: {command}")

        return response

    def send_nowait(self, command: str) -> None:
        """Send command without waiting for response (fire-and-forget).

        Use for instant ESP32 commands (SERVO, LIFT) where we don't need
        to block on the response.  Clears stale buffer data first.
        """
        if not self.is_connected:
            return
        self._serial.reset_input_buffer()
        self._serial.write(f"{command}\n".encode())
        self._serial.flush()

    def send_raw(self, data: bytes) -> None:
        """Send raw bytes without waiting for response."""
        if not self.is_connected:
            raise ConnectionError("Not connected to ESP32")
        self._serial.write(data)
        self._serial.flush()

    def flush_input(self) -> None:
        """Clear any pending input data to prevent desync."""
        if self._serial and self._serial.is_open:
            self._serial.reset_input_buffer()

    def read_line(self, timeout: Optional[float] = None) -> Optional[str]:
        """Read a line from serial port.

        Args:
            timeout: Read timeout in seconds. None uses default.

        Returns:
            Line string or None if timeout.
        """
        if not self.is_connected:
            return None

        old_timeout = self._serial.timeout
        if timeout is not None:
            self._serial.timeout = timeout

        try:
            line = self._serial.readline().decode().strip()
            return line if line else None
        finally:
            if timeout is not None:
                self._serial.timeout = old_timeout

    def ping(self) -> bool:
        """Check if ESP32 is responding.

        Returns:
            True if ESP32 responds to PING.
        """
        try:
            response = self.send("PING")
            return "PONG" in response
        except (TimeoutError, ConnectionError):
            return False

    def __enter__(self) -> 'SerialConnection':
        """Context manager entry."""
        if not self.is_connected:
            self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.disconnect()
