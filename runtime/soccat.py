#!/usr/bin/env python3
"""SoCCat from the laptop: put models on the robot, look after it, drive it.

    alias soccat="uv run --project soccat_rl python runtime/soccat.py"      # from the repository's root

    soccat setup user@robot            # once per robot: installs the runtime as a service
    soccat calibrate                   # once per build: servo directions, zeros, IMU mounting
    soccat push --main walk.onnx       # a new model: pack, test, install, switch over
    soccat connect                     # link + control page on http://127.0.0.1:8765
    soccat connect --agent             # ... and talk to it through the language model
    soccat doctor | rollback | log | set-id 7 | pack

The robot's address is remembered after `setup` (runtime/.robot); --host or $SOCCAT_ROBOT override it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REMEMBER = HERE / ".robot"
WHEELS = ["numpy", "onnxruntime", "pyyaml"]
KEEP = 5                            # packs kept on the robot for rollback
sys.path.insert(0, str(HERE))


def rl_dir() -> Path:
    d = Path(os.environ.get("SOCCAT_RL", ROOT / "soccat_rl"))
    if not (d / "src/mjlab_microduck/robot/specs.py").exists():
        sys.exit(f"no soccat_rl in {d}: run `git submodule update --init`, or set SOCCAT_RL")
    return d


# -- pack ------------------------------------------------------------------------------------------------
NAMES = {"command": ("twist", 3), "head_command": ("head_pose", 2), "posture": ("posture", 1), "body_command": ("body_pose", 6),
         "base_ang_vel": ("base_ang_vel", 3), "projected_gravity": ("projected_gravity", 3), "gait_clock": ("gait_clock", 2)}
LIMITS = {"vx": [-0.15, 0.25], "vy": [-0.1, 0.1], "wz": [-0.85, 0.85]}


def describe(path: Path, spec, period: float) -> dict:
    """What pack.json says about one ONNX, from the metadata the export wrote into it."""
    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta, n = sess.get_modelmeta().custom_metadata_map, len(spec.joints)
    names = meta.get("joint_names", "").split(",")
    if [x for x in names if not x.startswith("passive_")] != list(spec.joint_names):
        sys.exit(f"{path.name}: its joints are not SoCCat {spec.model_version}'s")
    dflt = dict(zip(names, map(float, meta["default_joint_pos"].split(","))))
    for j in spec.joints:
        if abs(dflt[j.name] - j.default) > 2e-3:
            sys.exit(f"{path.name}: trained with {j.name} at {dflt[j.name]}, this robot model stands at {j.default:.3f}")
    if meta.get("robot_model_version", spec.model_version) != spec.model_version:
        sys.exit(f"{path.name}: trained for {meta['robot_model_version']}, not {spec.model_version}")
    if float(meta.get("action_scale", "1").split(",")[0]) != 1.0:
        sys.exit(f"{path.name}: action scale {meta['action_scale']} is not supported")
    if "getup_flag_obs" in meta:
        sys.exit(f"{path.name}: needs to be told when to get up (older all-in-one); use a model that gets up unasked")
    obs = []
    for x in meta["observation_names"].split(","):
        if x in ("joint_pos", "joint_vel", "actions"):
            obs.append([x, n])
        elif x in NAMES:
            obs.append(list(NAMES[x]))
        else:
            sys.exit(f"{path.name}: unknown input {x!r}; add it to NAMES here and to BLOCKS in soccat_runtime/pack.py")
    width = int(sess.get_inputs()[0].shape[-1])
    if sum(s for _, s in obs) != width:
        sys.exit(f"{path.name}: {width} inputs, but its metadata adds up to {sum(s for _, s in obs)}")
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.3, (8, width)).astype(np.float32)
    x[0] = 0
    x[:, 3:6] = [0, 0, -1]
    d = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "obs": obs, "limits": LIMITS,
         "gets_up_unasked": meta.get("gets_up_unasked") == "1",
         "check": {"inputs": [[round(float(v), 5) for v in r] for r in x], "outputs": None},
         "trained": {k: meta[k] for k in ("task_id", "checkpoint", "export_commit") if k in meta}}
    xr = np.array(d["check"]["inputs"], np.float32)
    d["check"]["outputs"] = [[round(float(v), 5) for v in sess.run(None, {sess.get_inputs()[0].name: r[None]})[0][0]] for r in xr]
    if "sit_flag_obs" in meta:
        d["sit_index"] = int(meta["sit_flag_obs"])
    if ["gait_clock", 2] in obs:
        d["gait_period_s"] = period
    return d


def one_sided(path: Path) -> bool:
    """Does the manifest next to the model say it is better on one side (and should be mirrored on the other)?"""
    f = path.parent / "manifest.json"
    if not f.exists():
        return False
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return any(p.get("one_sided") and p.get("sha256") == sha for p in json.loads(f.read_text()).get("policies", []))


def mirror_table(spec, rl: Path, obs: list) -> dict:
    """How the inputs and joint offsets change under a left-right mirror: training's own tables, for pack.json."""
    import mujoco
    sys.path.insert(0, str(rl / "src"))
    s = importlib.util.spec_from_file_location("soccat_symmetry", rl / "src/mjlab_microduck/tasks/symmetry.py")
    m = importlib.util.module_from_spec(s)
    sys.modules["soccat_symmetry"] = m
    s.loader.exec_module(m)
    joints, joint_sign = m.joint_mirror(mujoco.MjModel.from_xml_path(str(spec.scene_xml)), list(spec.joint_names))
    order, sign = m.obs_mirror(len(joints), joints, joint_sign, spec.command)
    blocks = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", *(b.name for b in spec.command)]
    if [n for n, _ in obs] != blocks:
        sys.exit(f"cannot mirror this model: its inputs are {[n for n, _ in obs]}, the mirror is for {blocks}")
    return {"obs": list(order), "obs_sign": list(sign), "joints": list(joints), "joint_sign": list(joint_sign)}


def load_spec(version="v1.5"):
    import yaml
    rl = rl_dir()
    s = importlib.util.spec_from_file_location("soccat_specs", rl / "src/mjlab_microduck/robot/specs.py")
    m = importlib.util.module_from_spec(s)
    sys.modules["soccat_specs"] = m
    s.loader.exec_module(m)
    spec = m.get_spec("soccat", version)
    joints = yaml.safe_load((spec.scene_xml.parent / "robot.yaml").read_text())["joints"]
    return spec, {j["name"]: j["axis"] for j in joints}, rl


def build_pack(out: Path, name: str, roles: dict[str, Path]) -> Path:
    import numpy as np
    from soccat_runtime.pack import Pack
    spec, axes, rl = load_spec()
    period = float(np.load(rl / "src/mjlab_microduck/robot/soccat/ref_gait.npz")["period"])
    out.mkdir(parents=True, exist_ok=True)
    pol, files = {}, {}
    for role, p in roles.items():
        f = f"{role}.onnx"
        shutil.copyfile(p, out / f)
        pol[f], files[role] = describe(p, spec, period), f
        pol[f]["source_file"] = p.name
        if one_sided(p):
            pol[f]["mirror"] = mirror_table(spec, rl, pol[f]["obs"])
    digest = hashlib.sha256("".join(pol[f]["sha256"] for f in files.values()).encode()).hexdigest()[:8]
    meta = {"format": 1, "name": name, "version": f"{dt.datetime.now(dt.timezone.utc):%Y%m%d-%H%M%S}-{digest}",
            "robot": {"model": "soccat", "version": spec.model_version, "control_hz": spec.control_hz, "xl330_p_gain": spec.kp_fw,
                      "joints": [{"name": j.name, "servo": j.servo_id, "default": j.default + 0.0, "min": j.range[0],
                                  "max": j.range[1], "axis": axes[j.name]} for j in spec.joints]},
            "roles": files, "policies": pol}
    (out / "pack.json").write_text(json.dumps(meta))
    Pack(out).check()
    return out


def pack_from_args(a, tmp: Path) -> Path:
    from soccat_runtime.pack import Pack
    if a.pack:
        Pack(a.pack).check()
        return Path(a.pack)
    if not a.main:
        sys.exit("which model? --main walk.onnx [--stairs s.onnx] [--kick k.onnx], or --pack folder")
    roles = {r: Path(getattr(a, r)) for r in ("main", "stairs", "kick") if getattr(a, r)}
    for p in roles.values():
        if not p.exists():
            sys.exit(f"no file {p}")
    return build_pack(tmp / "pack", a.name or roles["main"].stem, roles)


# -- ssh -----------------------------------------------------------------------------------------------------
class Host:
    def __init__(self, name: str, opts=()):
        if name.startswith("-"):
            sys.exit(f"not an address: {name}")
        self.name, self.base = name, ["ssh", "-o", "ConnectTimeout=10", *opts, name]

    def run(self, cmd: str, stdin: bytes | None = None, check=True, show=False) -> str:
        r = subprocess.run([*self.base, cmd], input=stdin, stdout=None if show else subprocess.PIPE,
                           stderr=None if show else subprocess.PIPE)
        if check and r.returncode:
            err = "" if show else (r.stderr + r.stdout).decode(errors="replace").strip()
            sys.exit(f"on {self.name}: {err or 'failed'}")
        return "" if show else r.stdout.decode(errors="replace").strip()

    def tty(self, cmd: str) -> int:
        return subprocess.call([self.base[0], "-t", *self.base[1:], cmd])

    def send(self, files: dict[str, Path], dest: str):
        """files: name below dest -> local file or folder. Arrives completely or not at all."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            for name, p in files.items():
                t.add(p, name, filter=lambda i: None if "__pycache__" in i.name else i)
        q = shlex.quote(dest)
        self.run(f"set -e; rm -rf {q}.new; mkdir -p {q}.new; tar xzf - -C {q}.new; rm -rf {q}.old; "
                 f"[ ! -e {q} ] || mv -T {q} {q}.old; mv -T {q}.new {q}; rm -rf {q}.old", buf.getvalue())


PY = "cd ~/soccat && PYTHONPATH=$HOME/soccat/app:$HOME/soccat/lib python3 -m soccat_runtime"


def post(h: Host, route: str, body="{}") -> dict:
    """One API call made on the robot itself (no tunnel needed)."""
    code = ("import sys,urllib.request as u,urllib.error as e\n"
            f"try: print(u.urlopen(u.Request('http://127.0.0.1:8765/{route}',data=sys.argv[1].encode() or None),timeout=5).read().decode())\n"
            "except e.HTTPError as x: print(x.read().decode())\n"
            "except OSError as x: print('{\"unreachable\": true}')")
    return json.loads(h.run(f"python3 -c {shlex.quote(code)} {shlex.quote(body)}") or "{}")


def cmd_setup(a, h):
    p = h.run("uname -m; python3 -c 'import sys;print(\"%d.%d\"%sys.version_info[:2])'; ldd --version 2>&1 | head -1 | grep -oE '[0-9.]+$'; "
              "awk '/MemTotal/{print int($2/1024)}' /proc/meminfo; df -Pm ~ | awk 'NR==2{print $4}'; echo ~; id -un").split("\n")
    if len(p) < 7:
        sys.exit(f"could not read {h.name}'s details (is python3 installed?): {p}")
    arch, py, glibc, mem, disk, home, user = p[:7]
    print(f"{h.name}: {arch}, Python {py}, glibc {glibc}, {mem} MB memory, {disk} MB free on disk")
    if arch not in ("aarch64", "x86_64"):
        sys.exit(f"a {arch} system will not do: install a 64-bit (arm64) image")
    if int(disk) < 500:
        sys.exit("not enough disk space (500 MB)")
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        print("fetching the robot's libraries on this laptop (the robot needs no internet) ...")
        minor = int(glibc.split(".")[1])
        plats = [x for m in range(17, minor + 1) for x in ("--platform", f"manylinux_2_{m}_{arch}")]
        cmd = ["uvx", "--python", sys.executable, "--quiet", "pip", "download", "--quiet", "--disable-pip-version-check", "--no-deps", "--only-binary=:all:",
               "--python-version", py, *plats, "--platform", f"manylinux2014_{arch}", "-d", str(t / "wheels"), *WHEELS]
        if subprocess.run(cmd).returncode:
            sys.exit(f"no ready-made libraries for Python {py} on {arch} with glibc {glibc}")
        for w in (t / "wheels").glob("*.whl"):
            shutil.unpack_archive(w, t / "lib", "zip")
        h.run("mkdir -p ~/soccat/packs")
        h.send({".": t / "lib"}, f"{home}/soccat/lib")
    h.send({"soccat_runtime": HERE / "soccat_runtime"}, f"{home}/soccat/app")
    unit = (HERE / "soccat.service").read_text().replace("@USER@", user).replace("@HOME@", home)
    h.run("cat > ~/soccat/soccat.service", unit.encode())
    h.run("cat > ~/soccat/free_serial.sh", (HERE / "free_serial.sh").read_bytes())
    h.run("[ -e ~/soccat/robot.yaml ] || PYTHONPATH=$HOME/soccat/app:$HOME/soccat/lib python3 -c \"from soccat_runtime import config; "
          f"c=dict(config.DEFAULT); c['servo']=dict(c['servo'],kind='{a.servo}',port='{a.port}',bus_volts={a.bus_volts}); config.save('$HOME/soccat/robot.yaml', c)\"")
    print("installing the service (asks for the robot's sudo password if it has one) ...")
    if h.tty(f"sudo sh -c 'usermod -aG dialout {user}; cp {home}/soccat/soccat.service /etc/systemd/system/ && systemctl daemon-reload && systemctl enable soccat && "
             f"sh {home}/soccat/free_serial.sh {shlex.quote(a.port)} > {home}/soccat/serial.log'"):
        sys.exit("the service was not installed")
    REMEMBER.write_text(a.host + "\n")
    log = h.run("cat ~/soccat/serial.log")
    print(log.removesuffix("reboot").strip())
    if log.endswith("reboot"):
        print(f"RESTART THE ROBOT NOW, before connecting servos:  ssh {h.name} sudo reboot")
    print(f"done. Serial port for the servos: {a.port} (must exist: " + h.run(f"ls {shlex.quote(a.port)} 2>&1 || true") + ").\n"
          "next: push a model, then set-id for each servo, then calibrate and doctor")


def cmd_push(a, h):
    with tempfile.TemporaryDirectory() as t:
        pack = pack_from_args(a, Path(t))
        meta = json.loads((pack / "pack.json").read_text())
        ver, home = meta["version"], h.run("echo ~")
        if not re.fullmatch(r"[\w.-]+", ver):
            sys.exit(f"odd version {ver!r}")
        print(f"pack {meta['name']} {ver}: {', '.join(meta['roles'])}")
        st = post(h, "state", "")
        if st.get("mode", "limp") != "limp":
            sys.exit("the robot's motors are on. Switch them off first (control page, or disarm).")
        h.send({"soccat_runtime": HERE / "soccat_runtime"}, f"{home}/soccat/app.next")
        h.send({".": pack}, f"{home}/soccat/packs/{ver}")
    res = json.loads(h.run(PY.replace("/app:", "/app.next:") + f" check --pack packs/{ver}").split("\n")[-1])
    for role, r in res["policies"].items():
        print(f"  {role}: same answers as here (largest difference {r['max_error_rad']} rad), {r['median_ms']} ms per step on the robot")
    h.run("cd ~/soccat && rm -rf app.prev && { [ ! -e app ] || mv -T app app.prev; } && mv -T app.next app && "
          "{ [ ! -L current ] || ln -sfn \"$(readlink current)\" previous; } && "
          f"ln -sfn packs/{ver} current && ls -1t packs | tail -n +{KEEP + 1} | while read p; do "
          "[ \"packs/$p\" = \"$(readlink previous)\" ] || rm -rf \"packs/$p\"; done")
    if restart(h, ver):
        print("installed and running, motors off")
        return
    print("the new version did not come up:\n" + h.run("journalctl -u soccat -n 12 --no-pager -o cat 2>/dev/null || true", check=False))
    if swap_back(h):
        h.run("cd ~/soccat && rm -rf \"$(readlink previous)\" previous app.prev")      # nobody should roll back to it
        sys.exit("went back to the previous version")
    sys.exit("there is no previous version to go back to; `soccat.py log` shows more")


def restart(h, ver) -> bool:
    r = post(h, "reload")
    if "error" in r:
        sys.exit(f"robot: {r['error']}")
    if r.get("unreachable"):
        h.tty("sudo systemctl restart soccat")
    for _ in range(40):
        time.sleep(0.5)
        if post(h, "state", "").get("pack", {}).get("version") == ver:
            return True
    return False


def swap_back(h) -> str:
    h.run("cd ~/soccat; a=$(readlink previous) && b=$(readlink current) && ln -sfn $a current && ln -sfn $b previous; "
          "[ ! -e app.prev ] || { mv -T app app.x && mv -T app.prev app && mv -T app.x app.prev; }", check=False)
    ver = h.run("readlink ~/soccat/current || true").removeprefix("packs/")
    return ver if ver and restart(h, ver) else ""


def cmd_rollback(a, h):
    if not h.run("readlink ~/soccat/previous || true"):
        sys.exit("no earlier version on the robot")
    print(f"running {swap_back(h) or 'NOTHING: it did not start, see `soccat.py log`'}")


def with_bus(h, cmd):
    """The service lets go of the servo bus while a tool uses it."""
    r = post(h, "reload", '{"give_up_bus": true}')
    if "error" in r:
        sys.exit(f"robot: {r['error']}")
    time.sleep(1.5)
    try:
        return h.tty(f"{PY} {cmd}")
    finally:
        h.run("rm -f ~/soccat/pause", check=False)


def cmd_connect(a, h):
    """ssh tunnel + heartbeat. The robot stops moving half a second after the heartbeats stop."""
    tun = None
    if not a.local:
        tun = subprocess.Popen([*h.base[:-1], "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=2", "-o",
                                "ServerAliveCountMax=2", "-L", f"127.0.0.1:{a.port}:127.0.0.1:8765", h.name])
    url, ok, stop = f"http://127.0.0.1:{a.port}", threading.Event(), threading.Event()

    def beat():
        c = None
        while not stop.is_set():
            try:
                c = c or http.client.HTTPConnection("127.0.0.1", a.port, timeout=2)
                c.request("POST", "/heartbeat", b"{}")
                c.getresponse().read()
                ok.set()
            except (OSError, http.client.HTTPException):
                c = None
                if ok.is_set():
                    print("link lost; trying again", flush=True)
                ok.clear()
                time.sleep(0.5)
            time.sleep(0.1)
    threading.Thread(target=beat, daemon=True).start()
    agent = None
    try:
        if not ok.wait(20) or (tun and tun.poll() is not None):
            sys.exit("the robot's program does not answer: see `soccat.py log`")
        print(f"connected. Control page: {url}   (Ctrl-C to leave; the robot then stands still)", flush=True)
        if a.agent:
            agent = subprocess.Popen([sys.executable, str(rl_dir() / "playground/llm/agent.py"), "--api", url, *(a.agent_args or ["--listen"])])
        while (tun is None or tun.poll() is None) and (agent is None or agent.poll() is None):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for p in (agent, tun):
            if p and p.poll() is None:
                p.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="user@address of the robot")
    ap.add_argument("--ssh-option", action="append", default=[], help="passed to ssh, e.g. --ssh-option=-p2222")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("host_", metavar="user@robot")
    s.add_argument("--servo", choices=("xl330", "hd1910"), default="xl330")
    s.add_argument("--bus-volts", type=float, help="voltage of the converter that feeds the servos, e.g. 6 (leave out: battery)")
    s.add_argument("--port", default="/dev/ttyS2", help="serial port of the servo bus on the robot")
    for c in ("push", "pack"):
        s = sub.add_parser(c)
        for r in ("main", "stairs", "kick"):
            s.add_argument(f"--{r}", metavar="X.onnx")
        s.add_argument("--pack", help="an already built pack folder")
        s.add_argument("--name")
        if c == "pack":
            s.add_argument("-o", "--out", required=True)
    s = sub.add_parser("connect", allow_abbrev=False)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--local", action="store_true", help="the runtime runs on this computer (simulated robot)")
    s.add_argument("--agent", action="store_true", help="also start the language model agent; options this tool does not know go to it, e.g. --say or --voice")
    for c in ("doctor", "calibrate", "rollback", "log"):
        sub.add_parser(c)
    s = sub.add_parser("set-id")
    s.add_argument("new", type=int)
    s.add_argument("--old", type=int, default=1)
    a, a.agent_args = ap.parse_known_args()
    if a.agent_args and not (a.cmd == "connect" and a.agent):
        ap.error(f"unknown arguments: {' '.join(a.agent_args)}")
    if a.cmd == "pack":
        out = Path(a.out)
        if out.exists() and any(out.iterdir()):
            sys.exit(f"{out} is not empty")
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(pack_from_args(a, Path(t)), out, dirs_exist_ok=True)
        return print(f"wrote {out}")
    if a.cmd == "connect" and a.local:
        return cmd_connect(a, None)
    a.host = getattr(a, "host_", None) or a.host or os.environ.get("SOCCAT_ROBOT") or (REMEMBER.read_text().strip() if REMEMBER.exists() else None)
    if not a.host:
        sys.exit("which robot? Run `soccat.py setup user@address` first, or pass --host")
    h = Host(a.host, a.ssh_option)
    if a.cmd in ("doctor", "calibrate"):
        sys.exit(with_bus(h, a.cmd))
    if a.cmd == "set-id":
        c = h.run("grep -oE '(kind|port): *[^,}]+' ~/soccat/robot.yaml")
        kind, port = (re.search(rf"{k}: *(\S+)", c).group(1) for k in ("kind", "port"))
        sys.exit(with_bus(h, f"set-id {a.new} --old {a.old} --kind {kind} --port {port}"))
    if a.cmd == "log":
        sys.exit(h.tty("journalctl -u soccat -n 60 --no-pager -o cat || sudo journalctl -u soccat -n 60 --no-pager -o cat"))
    {"setup": cmd_setup, "push": cmd_push, "rollback": cmd_rollback, "connect": cmd_connect}[a.cmd](a, h)


if __name__ == "__main__":
    main()
