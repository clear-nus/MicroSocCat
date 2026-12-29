#!/usr/bin/env python3
"""Drive SoCCat with varied acceleration and a small walking-like bob.

DRIVE=loop is a closed rectangle. DRIVE=weave is a different out-and-back
path with a 180 deg turn. Both stay within about 0.15-0.28 m/s.
"""

from __future__ import annotations

import math
import os

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from std_msgs.msg import Float64

STILL_S = 2.5
BOB_M = 0.006
PITCH_RAD = 0.035
BOB_HZ = 1.6


class DriveLoop(Node):
    def __init__(self) -> None:
        super().__init__("soccat_drive_loop")
        self.profile = os.environ.get("DRIVE", "loop")
        self.oscillate = os.environ.get("OSCILLATE", "1") == "1"
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.bob_pub = self.create_publisher(Float64, "/soccat/bob_cmd", 10)
        self.pitch_pub = self.create_publisher(Float64, "/soccat/pitch_cmd", 10)
        self.t0 = None
        self.sim_t = None
        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.timer = self.create_timer(0.02, self._tick)
        self.done = False
        self.segments = self._segments()
        self.get_logger().info(f"waiting for /clock, drive={self.profile}")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if self.t0 is None:
            self.t0 = self.sim_t
            self.get_logger().info("drive started")

    def _segments(self):
        # (name, duration, vx, wz)
        segs = [("still", STILL_S, 0.0, 0.0)]
        if self.profile == "weave":
            segs += [
                ("accel", 1.4, 0.26, 0.0),
                ("slow", 1.6, 0.16, 0.0),
                ("pause", 0.5, 0.0, 0.0),
                ("turn", math.pi / 0.40, 0.06, 0.40),
                ("back_fast", 1.5, 0.24, 0.0),
                ("back_slow", 1.8, 0.15, 0.0),
                ("pause", 0.4, 0.0, 0.0),
                ("yaw", (math.pi / 2.0) / 0.35, 0.05, 0.35),
                ("side", 1.6, 0.20, 0.0),
                ("stop", 1.2, 0.0, 0.0),
            ]
        else:
            yaw_t = (math.pi / 2.0) / 0.35
            for _ in range(2):
                segs += [
                    ("long_fast", 0.55 / 0.26, 0.26, 0.0),
                    ("long_slow", 0.40 / 0.16, 0.16, 0.0),
                    ("pause", 0.35, 0.0, 0.0),
                    ("turn", yaw_t, 0.07, 0.35),
                    ("short_fast", 0.35 / 0.26, 0.26, 0.0),
                    ("short_slow", 0.28 / 0.16, 0.16, 0.0),
                    ("pause", 0.35, 0.0, 0.0),
                    ("turn", yaw_t, 0.07, 0.35),
                ]
            segs.append(("stop", 1.2, 0.0, 0.0))
        return segs

    def _cmd(self, vx: float, wz: float, bob: float, pitch: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self.pub.publish(msg)
        b = Float64()
        b.data = float(bob)
        self.bob_pub.publish(b)
        p = Float64()
        p.data = float(pitch)
        self.pitch_pub.publish(p)

    def _tick(self) -> None:
        if self.sim_t is None or self.t0 is None or self.done:
            return
        t = self.sim_t - self.t0
        acc = 0.0
        chosen = self.segments[-1]
        for seg in self.segments:
            if t < acc + seg[1]:
                chosen = seg
                break
            acc += seg[1]
        else:
            self._cmd(0.0, 0.0, 0.0, 0.0)
            self.done = True
            self.get_logger().info("drive finished")
            return

        moving = abs(chosen[2]) > 1e-3 or abs(chosen[3]) > 1e-3
        if moving and self.oscillate:
            phase = 2.0 * math.pi * BOB_HZ * t
            bob = BOB_M * math.sin(phase)
            pitch = PITCH_RAD * math.sin(phase + 0.5 * math.pi)
        else:
            bob = 0.0
            pitch = 0.0
        self._cmd(chosen[2], chosen[3], bob, pitch)


def main() -> None:
    rclpy.init()
    node = DriveLoop()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
        node._cmd(0.0, 0.0, 0.0, 0.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
