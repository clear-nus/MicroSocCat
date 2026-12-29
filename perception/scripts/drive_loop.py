#!/usr/bin/env python3
"""Drive a closed loop at SoCCat walking speed.

Sequence, using simulation time:
  1. hold still so OpenVINS can see a static window
  2. a short forward jerk to finish static initialization
  3. rectangle: 1.2 m, yaw 90 deg, 0.8 m, repeated
  4. stop

Linear speed stays inside 0.15-0.30 m/s. Yaw rate is modest so the
down-tilted camera keeps texture in view.
"""

from __future__ import annotations

import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rosgraph_msgs.msg import Clock


SPEED = 0.20  # m/s
YAW_RATE = 0.35  # rad/s
STILL_S = 2.5
# Speed changes give the IMU the acceleration that monocular scale needs.
# A constant 0.20 m/s crawl left scale weakly observable on the first run.


class DriveLoop(Node):
    def __init__(self) -> None:
        super().__init__("soccat_drive_loop")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.t0 = None
        self.sim_t = None
        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        self.timer = self.create_timer(0.02, self._tick)
        self.done = False
        self.get_logger().info("waiting for /clock")

    def _on_clock(self, msg: Clock) -> None:
        self.sim_t = msg.clock.sec + msg.clock.nanosec * 1e-9
        if self.t0 is None:
            self.t0 = self.sim_t
            self.get_logger().info("loop drive started")

    def _cmd(self, vx: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self.pub.publish(msg)

    def _tick(self) -> None:
        if self.sim_t is None or self.t0 is None or self.done:
            return
        t = self.sim_t - self.t0
        # build timeline
        # A short speed change after the still window helped the previous
        # tracked run. Removing it produced a diverged estimate.
        segs = [("still", STILL_S), ("fast", 1.2), ("slow", 1.0)]
        for _ in range(2):
            segs.append(("long_fast", 0.7 / 0.26))
            segs.append(("long_slow", 0.5 / 0.16))
            segs.append(("pause", 0.4))
            segs.append(("turn", (math.pi / 2.0) / YAW_RATE))
            segs.append(("short_fast", 0.45 / 0.26))
            segs.append(("short_slow", 0.35 / 0.16))
            segs.append(("pause", 0.4))
            segs.append(("turn", (math.pi / 2.0) / YAW_RATE))
        segs.append(("stop", 1.5))

        acc = 0.0
        phase = "stop"
        for name, dur in segs:
            if t < acc + dur:
                phase = name
                break
            acc += dur
        else:
            self._cmd(0.0, 0.0)
            self.done = True
            self.get_logger().info("loop drive finished")
            return

        if phase in {"still", "stop", "pause"}:
            self._cmd(0.0, 0.0)
        elif phase in {"fast", "long_fast", "short_fast"}:
            self._cmd(0.26, 0.0)
        elif phase in {"slow", "long_slow", "short_slow"}:
            self._cmd(0.16, 0.0)
        elif phase == "turn":
            # slight forward speed while turning keeps features moving
            self._cmd(0.08, YAW_RATE)
        else:
            self._cmd(0.0, 0.0)


def main() -> None:
    rclpy.init()
    node = DriveLoop()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
        # publish a final stop
        node._cmd(0.0, 0.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
