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

# Every background job runs in its own session, recorded in PID_FILE. Killing the
# session also reaches grandchildren, such as the bridge that `ros2 run` spawns.
# The marker is inherited by all of them, so a recycled PID in a stale file never
# matches somebody else's process.
PID_FILE="$PERC/eval/out/pipeline.pids"
export SOCCAT_PIPELINE="$PERC"
# Keep our topics apart from any other Gazebo that is open on this machine.
# To watch this run: GZ_PARTITION=soccat_vio gz sim -g
export GZ_PARTITION="${GZ_PARTITION:-soccat_vio}"

# start LOGFILE COMMAND...: run in the background; the PID is left in $!.
start() {
  local log="$1"
  shift
  setsid "$@" >"$log" 2>&1 &
  echo "$!" >>"$PID_FILE"
}

# PIDs that are still alive in the given sessions and carry our marker.
our_pids() {
  local sid pid
  for sid in "$@"; do
    [[ "$sid" =~ ^[1-9][0-9]*$ ]] || continue
    for pid in $(pgrep -s "$sid" || true); do
      if { tr '\0' '\n' <"/proc/$pid/environ"; } 2>/dev/null \
        | grep -Fxq "SOCCAT_PIPELINE=$SOCCAT_PIPELINE"; then
        echo "$pid"
      fi
    done
  done
}

# Stop the given sessions: TERM, up to 5 s to exit, then KILL.
stop_sessions() {
  local pids i
  pids="$(our_pids "$@")"
  [[ -n "$pids" ]] || return 0
  xargs -r kill -TERM <<<"$pids" 2>/dev/null || true
  for ((i = 0; i < 50; i++)); do
    pids="$(our_pids "$@")"
    [[ -n "$pids" ]] || return 0
    sleep 0.1
  done
  xargs -r kill -KILL <<<"$pids" 2>/dev/null || true
}

cleanup() {
  local sids=()
  [[ -f "$PID_FILE" ]] || return 0
  mapfile -t sids <"$PID_FILE"
  stop_sessions "${sids[@]}"
  rm -f "$PID_FILE"
}

# A previous run that was killed can leave a bridge behind. Two bridges
# duplicate every sensor message and break VIO timestamps.
cleanup
trap cleanup EXIT

echo "starting Gazebo"
start "$OUT/gz.log" gz sim -r -s --headless-rendering "$PERC/worlds/soccat_room.sdf"
GZ_PID=$!
sleep 4

start "$OUT/bridge.log" ros2 run ros_gz_bridge parameter_bridge --ros-args \
  -p config_file:="$PERC/bridge/bridge.yaml" \
  -p use_sim_time:=true
BRIDGE_PID=$!
sleep 2

# Without /clock the drive script would wait forever.
if ! kill -0 "$GZ_PID" 2>/dev/null; then
  echo "Gazebo exited early. See $OUT/gz.log" >&2
  exit 1
fi
if ! kill -0 "$BRIDGE_PID" 2>/dev/null; then
  echo "ros_gz_bridge exited early. See $OUT/bridge.log" >&2
  exit 1
fi

echo "recording $BAG"
start "$OUT/record.log" ros2 bag record -o "$BAG" --storage mcap \
  /clock /soccat/camera/image /soccat/camera/camera_info /soccat/imu \
  /soccat/ground_truth/odom /cmd_vel /soccat/bob_cmd /soccat/pitch_cmd
REC_PID=$!
sleep 1

start "$OUT/drive.log" env DRIVE="$DRIVE" python3 "$PERC/scripts/drive_loop.py"
wait "$!"
sleep 1
kill "$REC_PID" 2>/dev/null || true
wait "$REC_PID" 2>/dev/null || true

echo "stopping sim for replay"
cleanup
sleep 1

# Replay the bag into OpenVINS. Ground truth is recorded for evaluation only.
start "$OUT/play.log" ros2 bag play "$BAG" --clock --rate 1.0
PLAY_PID=$!

start "$OUT/gt_rec.log" python3 "$PERC/scripts/odom_to_tum.py" \
  --topic /soccat/ground_truth/odom --out "$OUT/gt.tum"
GT_PID=$!
start "$OUT/est_rec.log" python3 "$PERC/scripts/odom_to_tum.py" \
  --topic /ov_msckf/odomimu --out "$OUT/est.tum"
EST_PID=$!

start "$OUT/openvins.log" ros2 launch ov_msckf subscribe.launch.py \
  config_path:="$PERC/vio/config/estimator_config.yaml" \
  use_stereo:=false max_cameras:=1

wait "$PLAY_PID" || true
sleep 2
kill -TERM "$GT_PID" "$EST_PID" 2>/dev/null || true
wait "$GT_PID" "$EST_PID" 2>/dev/null || true
cleanup

python3 "$PERC/scripts/evaluate_vio.py" \
  --est "$OUT/est.tum" \
  --gt "$OUT/gt.tum" \
  --out-json "$OUT/metrics.json" \
  --out-plot "$OUT/trajectory.png" \
  --init-note "OpenVINS needs a still window, then a speed change. See openvins.log."

echo "metrics: $OUT/metrics.json"
echo "plot: $OUT/trajectory.png"
