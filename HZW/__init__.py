"""HZW controller shared by the desktop preview and the robot-side runtime."""
import os
import platform

# The Orange Pi runs a single robot. Keep Numba / compilation out of its control loop.
if platform.machine().lower() in ("arm64", "aarch64", "armv7l") or os.environ.get("THUBO_HZW_NUMPY") == "1":
    def njit(**kw):
        return lambda fn: fn
else:
    try:
        from numba import njit
    except ImportError:
        def njit(**kw):
            return lambda fn: fn
