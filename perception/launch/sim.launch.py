"""Launch Gazebo Harmonic, the SoCCat room, and the ROS 2 bridge."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
from pathlib import Path


def generate_launch_description():
    # This launch file is used from the source tree, not an installed package.
    here = Path(__file__).resolve().parent.parent
    world = here / "worlds" / "soccat_room.sdf"
    bridge = here / "bridge" / "bridge.yaml"
    models = here / "models"
    worlds = here / "worlds"

    headless = LaunchConfiguration("headless")
    resource = f"{models}:{worlds}"
    existing = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
    if existing:
        resource = resource + ":" + existing

    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="true"),
            SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH", resource),
            ExecuteProcess(
                cmd=[
                    "gz",
                    "sim",
                    "-r",
                    "-s",
                    "--headless-rendering",
                    str(world),
                ],
                output="screen",
                additional_env={"GZ_SIM_RESOURCE_PATH": resource},
            ),
            Node(
                package="ros_gz_bridge",
                executable="parameter_bridge",
                name="soccat_bridge",
                output="screen",
                parameters=[
                    {
                        "config_file": str(bridge),
                        "use_sim_time": True,
                    }
                ],
            ),
        ]
    )
