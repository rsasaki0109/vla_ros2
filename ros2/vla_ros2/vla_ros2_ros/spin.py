"""Shared ``main()`` body: spin one node until Ctrl+C or SIGTERM, then exit cleanly."""

from __future__ import annotations

import atexit
import signal
from collections.abc import Callable
from contextlib import suppress
from time import monotonic
from types import FrameType

import rclpy
from rclpy._rclpy_pybind11 import RCLError
from rclpy.exceptions import ROSInterruptException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class _SigintOnce:
    """Turn the first SIGINT into a KeyboardInterrupt and ignore its repeats.

    With ``ros2 launch`` a Ctrl+C arrives twice, from the terminal and from the launch process, and
    the second one would interrupt the cleanup. One that comes later is a new Ctrl+C: it ends the
    process at once, in case the cleanup hangs.
    """

    REPEAT_SEC = 1.0

    def __init__(self) -> None:
        self.stopped_at: float | None = None

    def stopping(self) -> None:
        if self.stopped_at is None:
            self.stopped_at = monotonic()

    def __call__(self, signum: int, _frame: FrameType | None) -> None:
        if self.stopped_at is None:
            self.stopping()
            raise KeyboardInterrupt
        if monotonic() - self.stopped_at > self.REPEAT_SEC:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)


def spin_node(create_node: Callable[[], Node], args: list[str] | None = None) -> None:
    """Spin the node from ``create_node``. Being stopped is not an error; a failing node is."""

    on_sigint = _SigintOnce()
    # Before rclpy.init, whose own handler calls the one it finds.
    signal.signal(signal.SIGINT, on_sigint)
    # Python takes its handlers down when it exits; a repeat in the last moment would then kill.
    atexit.register(signal.signal, signal.SIGINT, signal.SIG_IGN)
    rclpy.init(args=args)
    node: Node | None = None
    try:
        node = create_node()
        executor = rclpy.get_global_executor()
        executor.add_node(node)
        # Not rclpy.spin: it can miss a signal that comes just before it waits, and a node without
        # traffic would then never wake up.
        while rclpy.ok():
            executor.spin_once(timeout_sec=1.0)
    except (KeyboardInterrupt, ExternalShutdownException, ROSInterruptException):
        pass
    except RCLError:
        # The signal can arrive inside a callback, whose next publish then fails.
        if rclpy.ok():
            raise
    finally:
        on_sigint.stopping()
        if node is not None:
            with suppress(RCLError):
                node.destroy_node()
        rclpy.try_shutdown()
