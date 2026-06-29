"""SITL (Software In The Loop) simulation harness.

Provides helpers to start, stop, and connect to an ArduPilot SITL
instance — the fastest way to test autonomous flight code without
hardware.

Usage::

    from xautonomousdrone.sim import sitl_bridge

    async def main():
        bridge = await sitl_bridge.start(mode="JMAVSim", plane=True)
        try:
            # ... run autonomy code ...
            pass
        finally:
            await bridge.stop()
"""

from __future__ import annotations

import asyncio
import contextlib
import pathlib
import subprocess


class SITLBridge:
    """Manage the lifecycle of an ArduPilot SITL instance."""

    def __init__(
        self,
        sitl_bin: str = "sim_vehicle",
        model: str = "Plane",
        frame: str = "quadplane",
        speedup: int = 10,
        console: bool = False,
        output_dir: pathlib.Path | None = None,
    ) -> None:
        self._sitl_bin = sitl_bin
        self._model = model
        self._frame = frame
        self._speedup = speedup
        self._console = console
        self._output_dir = output_dir or pathlib.Path.cwd() / "sim_output"
        self._process: subprocess.Popen[bytes] | None = None

    async def start(self) -> SITLBridge:
        """Start the SITL instance (non-blocking)."""
        cmd = [
            self._sitl_bin,
            "--model", self._model,
            "--frame", self._frame,
            "--outdir", str(self._output_dir),
            f"--speedup={self._speedup}",
        ]
        if not self._console:
            cmd.append("--disable-time-sync")

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Brief wait to confirm the process is still alive.
        await asyncio.sleep(1)
        if self._process.poll() is not None:
            _, err = self._process.communicate(timeout=5)
            raise RuntimeError(f"SITL exited unexpectedly: {err.decode(errors='replace')}")

        return self

    async def stop(self) -> None:
        """Gracefully terminate the SITL instance."""
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(None, self._process.wait),
                    timeout=10,
                )
            if self._process.poll() is None:
                self._process.kill()
        self._process = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None
