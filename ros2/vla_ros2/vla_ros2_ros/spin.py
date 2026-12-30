"""Shared ``main()`` body: spin one node until Ctrl+C or SIGTERM, then exit cleanly."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress

import rclpy
from rclpy._rclpy_pybind11 import RCLError
from rclpy.exceptions import ROSInterruptException
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


def spin_node(create_node: Callable[[], Node], args: list[str] | None = None) -> None:
    """Spin the node from ``create_node``. Being stopped is not an error; a failing node is."""

    rclpy.init(args=args)
    node: Node | None = None
    try:
        node = create_node()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, ROSInterruptException):
        pass
    except RCLError:
        # The signal can arrive inside a callback, whose next publish then fails.
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            with suppress(RCLError):
                node.destroy_node()
        rclpy.try_shutdown()
