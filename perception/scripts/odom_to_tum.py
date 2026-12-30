#!/usr/bin/env python3
"""Record nav_msgs/Odometry to a TUM trajectory file."""

from __future__ import annotations

import argparse
import os
import signal

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node

STOP = False


def _stop(signum, frame) -> None:
    global STOP
    STOP = True


class Recorder(Node):
    def __init__(self, topic: str, path: str) -> None:
        super().__init__("odom_to_tum")
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.fp = open(path, "w", encoding="utf-8")
        self.fp.write("# timestamp tx ty tz qx qy qz qw\n")
        self.fp.flush()
        self.n = 0
        self.create_subscription(Odometry, topic, self._cb, 50)

    def _cb(self, msg: Odometry) -> None:
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.fp.write(
            f"{t:.9f} {p.x:.9f} {p.y:.9f} {p.z:.9f} {q.x:.9f} {q.y:.9f} {q.z:.9f} {q.w:.9f}\n"
        )
        self.fp.flush()
        self.n += 1

    def close(self) -> None:
        self.fp.close()
        self.get_logger().info(f"wrote {self.n} poses to {self.path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    rclpy.init()
    node = Recorder(args.topic, args.out)
    try:
        while rclpy.ok() and not STOP:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
