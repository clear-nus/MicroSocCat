#!/bin/sh
# Gives the Radxa Zero 3W's header serial port (UART2, /dev/ttyS2) to the servos. Run as root by `soccat.py setup`.
# On an RK3566 that port is the debug console: a login prompt on it eats the servos' answers and kernel messages garble them.
# Same steps as Pollen's microduck setup-board.sh (Apache-2.0). Prints "reboot" last if a restart is needed.
PORT=${1:-/dev/ttyS2}; ENV=${2:-/boot/armbianEnv.txt}
[ "$PORT" = /dev/ttyS2 ] || { echo "port $PORT: nothing to change"; exit 0; }
systemctl disable --now serial-getty@ttyS2.service >/dev/null 2>&1
systemctl mask serial-getty@ttyS2.service >/dev/null 2>&1 || echo "warning: could not turn off the login prompt on $PORT"
if [ ! -f "$ENV" ]; then
    echo "warning: not an Armbian system (no $ENV). Turn on the uart2-m0 overlay and take the kernel console off $PORT with this system's own tool (Radxa OS: rsetup)"
    exit 0
fi
cp -p "$ENV" "$ENV.new" || exit 1
# Armbian names the prefix rk35xx, but the RK3566's overlays are called rk3568-*: with the wrong one the port silently never appears
if grep -q '^overlay_prefix=' "$ENV.new"; then sed -i 's/^overlay_prefix=rk35xx$/overlay_prefix=rk3568/' "$ENV.new"
else echo 'overlay_prefix=rk3568' >> "$ENV.new"; fi
if ! grep -q '^overlays=' "$ENV.new"; then echo 'overlays=uart2-m0' >> "$ENV.new"
elif ! grep '^overlays=' "$ENV.new" | grep -qw uart2-m0; then sed -i 's/^overlays=\(.*\)$/overlays=\1 uart2-m0/' "$ENV.new"; fi
if grep -q '^console=' "$ENV.new"; then sed -i 's/^console=both$/console=display/; s/^console=serial$/console=display/' "$ENV.new"
else echo 'console=display' >> "$ENV.new"; fi
if cmp -s "$ENV" "$ENV.new"; then rm -f "$ENV.new"; echo "serial port already set up"; exit 0; fi
[ -e "$ENV.before-soccat" ] || cp -p "$ENV" "$ENV.before-soccat"
mv -f "$ENV.new" "$ENV"; sync
echo "serial port given to the servos (old settings kept in $ENV.before-soccat)"
echo reboot
