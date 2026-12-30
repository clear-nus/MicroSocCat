#!/usr/bin/env bash
# Record a loop drive, replay it through OpenVINS, and write evaluation metrics.
# Bags stay local under perception/bags and are not committed.
set -eo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PERC="$ROOT/perception"
DRIVE="${DRIVE:-loop}"
MODE="${MODE:-mono}"
if [[ "$MODE" != "mono" ]]; then
  echo "MODE=$MODE is not supported. Only MODE=mono works: the model has one camera." >&2
  exit 2
fi
BAG="$PERC/bags/${DRIVE}_${MODE}"
OUT="$PERC/eval/out/${DRIVE}_${MODE}"
WS="${OPENVINS_WS:-$PERC/.openvins_ws}"

# Check both installs now, not after a full recording.
if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo "ROS 2 Jazzy is not installed. Run perception/scripts/install_deps.sh first." >&2
  exit 1
fi
if [[ ! -f "$WS/install/setup.bash" ]]; then
  echo "OpenVINS is not built in $WS. Run perception/scripts/install_openvins.sh first." >&2
  exit 1
fi
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"

python3 "$PERC/scripts/link_meshes.py"
python3 "$PERC/scripts/generate_textures.py"
python3 "$PERC/scripts/write_openvins_calib.py"

export GZ_SIM_RESOURCE_PATH="$PERC/models:$PERC/worlds:${GZ_SIM_RESOURCE_PATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"

mkdir -p "$OUT" "$PERC/bags"
rm -rf "$BAG" "$OUT"/gt.tum "$OUT"/est.tum "$OUT"/metrics.json

# A previous run can leave a bridge behind. Two bridges duplicate every
# sensor message and break VIO timestamps.
pkill -f "ros_gz_bridge/parameter_bridge" 2>/dev/null || true
pkill -f "gz sim" 2>/dev/null || true
pkill -f "run_subscribe_msckf" 2>/dev/null || true
sleep 1

cleanup() {
  jobs -p | xargs -r kill 2>/dev/null || true
  pkill -f "ros_gz_bridge/parameter_bridge" 2>/dev/null || true
  pkill -f "gz sim" 2>/dev/null || true
  pkill -f "run_subscribe_msckf" 2>/dev/null || true
}
trap cleanup EXIT

echo "starting Gazebo"
gz sim -r -s --headless-rendering "$PERC/worlds/soccat_room.sdf" >"$OUT/gz.log" 2>&1 &
sleep 4

ros2 run ros_gz_bridge parameter_bridge --ros-args \
  -p config_file:="$PERC/bridge/bridge.yaml" \
  -p use_sim_time:=true >"$OUT/bridge.log" 2>&1 &
sleep 2

echo "recording $BAG"
ros2 bag record -o "$BAG" --storage mcap \
  /clock /soccat/camera/image /soccat/camera/camera_info /soccat/imu \
  /soccat/ground_truth/odom /cmd_vel /soccat/bob_cmd /soccat/pitch_cmd \
  >"$OUT/record.log" 2>&1 &
REC_PID=$!
sleep 1

DRIVE="$DRIVE" python3 "$PERC/scripts/drive_loop.py" >"$OUT/drive.log" 2>&1
sleep 1
kill "$REC_PID" 2>/dev/null || true
wait "$REC_PID" 2>/dev/null || true

echo "stopping sim for replay"
cleanup
trap - EXIT
sleep 1

# Replay the bag into OpenVINS. Ground truth is recorded for evaluation only.
source /opt/ros/jazzy/setup.bash
source "$WS/install/setup.bash"

ros2 bag play "$BAG" --clock --rate 1.0 >"$OUT/play.log" 2>&1 &
PLAY_PID=$!

python3 "$PERC/scripts/odom_to_tum.py" --topic /soccat/ground_truth/odom --out "$OUT/gt.tum" \
  >"$OUT/gt_rec.log" 2>&1 &
GT_PID=$!
python3 "$PERC/scripts/odom_to_tum.py" --topic /ov_msckf/odomimu --out "$OUT/est.tum" \
  >"$OUT/est_rec.log" 2>&1 &
EST_PID=$!

ros2 launch ov_msckf subscribe.launch.py \
  config_path:="$PERC/vio/config/estimator_config.yaml" \
  use_stereo:=false max_cameras:=1 \
  >"$OUT/openvins.log" 2>&1 &
OV_PID=$!

wait "$PLAY_PID" || true
sleep 2
kill -TERM "$OV_PID" "$GT_PID" "$EST_PID" 2>/dev/null || true
wait "$GT_PID" "$EST_PID" 2>/dev/null || true
sleep 1

python3 "$PERC/scripts/evaluate_vio.py" \
  --est "$OUT/est.tum" \
  --gt "$OUT/gt.tum" \
  --out-json "$OUT/metrics.json" \
  --out-plot "$OUT/trajectory.png" \
  --init-note "OpenVINS needs a still window, then a speed change. See openvins.log."

echo "metrics: $OUT/metrics.json"
echo "plot: $OUT/trajectory.png"
