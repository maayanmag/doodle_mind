"""Serial protocol wrapper with response parsing."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from .serial_connection import SerialConnection


@dataclass
class Response:
    """Parsed command response."""
    success: bool
    data: Dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    error: Optional[str] = None

    def __bool__(self) -> bool:
        """Allow using Response in boolean context."""
        return self.success

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from response data."""
        return self.data.get(key, default)


class RobotProtocol:
    """High-level protocol wrapper for robot commands."""

    def __init__(self, connection: SerialConnection):
        """Initialize protocol with connection.

        Args:
            connection: SerialConnection instance.
        """
        self.conn = connection

    def _parse_response(self, raw: str) -> Response:
        """Parse response string into structured data.

        Args:
            raw: Raw response string from ESP32.

        Returns:
            Parsed Response object.
        """
        parts = raw.split()
        if not parts:
            return Response(
                success=False,
                data={},
                raw=raw,
                error="Empty response"
            )

        success = parts[0] == "OK"
        data: Dict[str, Any] = {}
        error = None

        for part in parts[1:]:
            if "=" in part:
                key, value = part.split("=", 1)
                # Try to parse as int
                try:
                    data[key] = int(value)
                except ValueError:
                    data[key] = value
            else:
                # Flag-style value
                data[part] = True

        if not success:
            # Combine error message
            error = " ".join(parts[1:])

        return Response(
            success=success,
            data=data,
            raw=raw,
            error=error
        )

    def _send(self, command: str) -> Response:
        """Send command and parse response.

        Args:
            command: Command string.

        Returns:
            Parsed Response.
        """
        try:
            raw = self.conn.send(command)
            return self._parse_response(raw)
        except (TimeoutError, ConnectionError) as e:
            return Response(
                success=False,
                data={},
                raw="",
                error=str(e)
            )

    # ============== Basic Commands ==============

    def ping(self) -> bool:
        """Check connectivity.

        Returns:
            True if ESP32 responds.
        """
        return self.conn.ping()

    def info(self) -> Response:
        """Get firmware info.

        Returns:
            Response with VERSION and STATE.
        """
        return self._send("INFO")

    def stop(self) -> Response:
        """Emergency stop - lifts pen and goes idle.

        Returns:
            Response.
        """
        return self._send("STOP")

    # ============== Mode Commands ==============

    def set_mode(self, mode: str) -> Response:
        """Set operating mode.

        Args:
            mode: One of "IDLE", "CALIBRATE", "EXECUTE".

        Returns:
            Response with MODE value.
        """
        return self._send(f"MODE {mode}")

    def mode_calibrate(self) -> Response:
        """Enter calibration mode."""
        return self.set_mode("CALIBRATE")

    def mode_execute(self) -> Response:
        """Enter execute mode."""
        return self.set_mode("EXECUTE")

    def mode_idle(self) -> Response:
        """Enter idle mode."""
        return self.set_mode("IDLE")

    # ============== Servo Commands ==============

    def set_servo(self, channel: int, us: int) -> Response:
        """Set servo pulse width directly.

        Args:
            channel: Servo channel (0=BASE, 1=ELBOW, 2=LIFT).
            us: Pulse width in microseconds (500-2500).

        Returns:
            Response with channel and value.
        """
        return self._send(f"SERVO {channel} {us}")

    def set_base(self, us: int) -> Response:
        """Set base servo position."""
        return self.set_servo(0, us)

    def set_elbow(self, us: int) -> Response:
        """Set elbow servo position."""
        return self.set_servo(1, us)

    def set_lift_servo(self, us: int) -> Response:
        """Set lift servo position directly."""
        return self.set_servo(2, us)

    def get_position(self) -> Response:
        """Get current servo positions.

        Returns:
            Response with B, E, L values.
        """
        return self._send("POS")

    # ============== Motion Commands ==============

    def move(self, base_us: int, elbow_us: int, duration_ms: int = 500) -> Response:
        """Interpolated move to position.

        Args:
            base_us: Target base position in microseconds.
            elbow_us: Target elbow position in microseconds.
            duration_ms: Move duration in milliseconds (10-5000).

        Returns:
            Response (after move completes).
        """
        return self._send(f"MOVE {base_us} {elbow_us} {duration_ms}")

    def lift(self, up: bool) -> Response:
        """Raise or lower pen.

        Args:
            up: True to raise pen, False to lower.

        Returns:
            Response with LIFT value.
        """
        cmd = "LIFT UP" if up else "LIFT DOWN"
        return self._send(cmd)

    def pen_up(self) -> Response:
        """Raise pen."""
        return self.lift(True)

    def pen_down(self) -> Response:
        """Lower pen."""
        return self.lift(False)

    def center(self, channel: Optional[int] = None) -> Response:
        """Move to calibrated center.

        Args:
            channel: Specific channel (0 or 1), or None for both.

        Returns:
            Response.
        """
        if channel is None:
            return self._send("CENTER")
        return self._send(f"CENTER {channel}")

    def park(self) -> Response:
        """Move to park position (pen up first).

        Returns:
            Response.
        """
        return self._send("PARK")

    def home(self) -> Response:
        """Move to calibrated home/center (pen up first).

        Returns:
            Response.
        """
        return self._send("HOME")

    # ============== Calibration Commands ==============

    def set_calibration(self, param: str, value: int) -> Response:
        """Set calibration parameter.

        Args:
            param: Parameter name (BASE_CENTER, ELBOW_CENTER,
                   LIFT_UP, LIFT_DOWN, PARK_BASE, PARK_ELBOW).
            value: Microseconds value.

        Returns:
            Response.
        """
        return self._send(f"CAL {param} {value}")

    def get_calibration(self) -> Response:
        """Get all calibration values.

        Returns:
            Response with BC, EC, LU, LD, PB, PE values.
        """
        return self._send("GETCAL")

    def save_calibration(self) -> Response:
        """Save calibration to EEPROM.

        Returns:
            Response.
        """
        return self._send("SAVE")

    def load_calibration(self) -> Response:
        """Load calibration from EEPROM.

        Returns:
            Response.
        """
        return self._send("LOAD")

    # ============== Convenience Properties ==============

    @property
    def position(self) -> tuple:
        """Get current position as tuple (base, elbow, lift)."""
        resp = self.get_position()
        if resp.success:
            return (resp.get("B", 0), resp.get("E", 0), resp.get("L", 0))
        return (0, 0, 0)

    @property
    def calibration(self) -> dict:
        """Get calibration as dictionary."""
        resp = self.get_calibration()
        if resp.success:
            return {
                "base_center": resp.get("BC", 1550),
                "elbow_center": resp.get("EC", 1600),
                "lift_up": resp.get("LU", 1800),
                "lift_down": resp.get("LD", 2450),
                "park_base": resp.get("PB", 1200),
                "park_elbow": resp.get("PE", 1200),
            }
        return {}
