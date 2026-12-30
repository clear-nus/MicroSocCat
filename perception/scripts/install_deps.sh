#!/usr/bin/env bash
# Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic. Works on a native install and on WSL2.
set -euo pipefail

if [[ "$(. /etc/os-release && echo "$VERSION_ID")" != "24.04" ]]; then
  echo "This prototype is pinned to Ubuntu 24.04." >&2
  exit 1
fi

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y curl gnupg lsb-release software-properties-common ca-certificates

if [[ ! -f /usr/share/keyrings/ros-archive-keyring.gpg ]]; then
  sudo curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "$UBUNTU_CODENAME") main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  ros-jazzy-ros-base \
  ros-jazzy-ros-gz \
  ros-jazzy-rosbag2 \
  ros-jazzy-rosbag2-storage-mcap \
  ros-jazzy-cv-bridge \
  ros-jazzy-image-transport \
  ros-jazzy-tf2-ros \
  ros-jazzy-tf2-geometry-msgs \
  python3-colcon-common-extensions \
  python3-opencv \
  python3-numpy \
  python3-matplotlib \
  python3-yaml \
  libeigen3-dev \
  libboost-all-dev \
  libceres-dev \
  libopencv-dev \
  git cmake build-essential g++-13 gcc-13 libstdc++-13-dev

echo "Dependencies installed. Next: perception/scripts/install_openvins.sh"
