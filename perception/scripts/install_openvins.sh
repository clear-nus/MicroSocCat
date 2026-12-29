#!/usr/bin/env bash
# Fetch and build OpenVINS at a pinned commit. Does not vendor the source in git.
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WS="${OPENVINS_WS:-$ROOT/perception/.openvins_ws}"
PIN="69488123ed9362dd44b6f28e7f4680abbff1442b"

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo "ROS 2 Jazzy is not installed. Run perception/scripts/install_deps.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash

mkdir -p "$WS/src"
if [[ ! -d "$WS/src/open_vins/.git" ]]; then
  git clone https://github.com/rpng/open_vins.git "$WS/src/open_vins"
fi
git -C "$WS/src/open_vins" fetch --depth 1 origin "$PIN" || git -C "$WS/src/open_vins" fetch origin
git -C "$WS/src/open_vins" checkout --force "$PIN"

# ROS 2 Jazzy ships .hpp headers. Upstream master still includes the old .h names.
python3 - "$WS/src/open_vins" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
repls = {
    "image_transport/image_transport.h": "image_transport/image_transport.hpp",
    "tf2_geometry_msgs/tf2_geometry_msgs.h": "tf2_geometry_msgs/tf2_geometry_msgs.hpp",
    "cv_bridge/cv_bridge.h": "cv_bridge/cv_bridge.hpp",
}
n = 0
for path in root.rglob("*"):
    if path.suffix not in {".h", ".hpp", ".cpp"}:
        continue
    text = path.read_text(errors="ignore")
    new = text
    for a, b in repls.items():
        new = new.replace(a, b)
    if new != text:
        path.write_text(new)
        n += 1
print(f"patched {n} OpenVINS files for Jazzy headers")
PY

cd "$WS"
# This image's /usr/bin/c++ is clang and looks for a GCC 14 libstdc++ that is
# not installed. GCC 13 links cleanly on Ubuntu 24.04.
export CC="${CC:-gcc-13}"
export CXX="${CXX:-g++-13}"
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release -DENABLE_ARUCO_TAGS=OFF \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
  --packages-select ov_core ov_init ov_msckf ov_eval
echo "OpenVINS built in $WS"
