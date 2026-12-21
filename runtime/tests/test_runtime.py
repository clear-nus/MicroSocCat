"""uv run --project soccat_rl --with pytest pytest runtime/tests   (needs soccat_rl; SOCCAT_RL picks another checkout)"""
import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import sim_robot  # noqa: E402
import soccat  # noqa: E402
from soccat_runtime import __main__ as cli  # noqa: E402
from soccat_runtime import config, control  # noqa: E402
from soccat_runtime.bus import Body, BusError, Dxl2, Sensors, Sts  # noqa: E402
from soccat_runtime.pack import Pack, PackError  # noqa: E402

MODEL = HERE.parent / "policies/soccat-v15/walk-quiet.onnx"


@pytest.fixture(scope="session")
def packdir(tmp_path_factory):
    return soccat.build_pack(tmp_path_factory.mktemp("p") / "pack", "t", {"main": MODEL})


# -- packets ---------------------------------------------------------------------------------------------
def test_documented_packets():
    assert Dxl2.packet(1, 1).hex() == "fffffd00010300" + "01194e"          # ROBOTIS' ping example
    assert Sts.packet(1, 1).hex() == "ffff010201fb"                          # Feetech's
    assert Sts.sync_read([1, 2], 0x38, 8).hex() == "fffffe068238080102" + "36"


@pytest.mark.parametrize("P", [Dxl2, Sts])
def test_packets_survive_noise_and_pieces(P):
    good = [P.packet(i, 3, bytes([0xFF, 0xFF, 0xFD, i, 0xFF])) for i in (1, 2, 3)]
    bad = bytearray(good[1])
    bad[-1] ^= 1
    stream, buf, got = b"\x00\xff" + good[0] + b"\xff\x12" + bytes(bad) + good[2], bytearray(), []
    for b in stream:
        buf.append(b)
        while (p := P.parse(buf)) is not None:
            got.append(p[0])
    assert got == [1, 3]


# -- packs ---------------------------------------------------------------------------------------------------
def test_pack_refuses_what_it_should(packdir, tmp_path):
    import shutil

    def broken(change, name):
        d = tmp_path / name
        shutil.copytree(packdir, d)
        m = json.loads((d / "pack.json").read_text())
        change(m, d)
        (d / "pack.json").write_text(json.dumps(m))
        with pytest.raises(PackError) as e:
            Pack(d).check()
        return str(e.value)
    assert "checksum" in broken(lambda m, d: (d / "main.onnx").write_bytes(b"x"), "a")
    assert "update the runtime" in broken(lambda m, d: m["policies"]["main.onnx"]["obs"][5].__setitem__(0, "smell"), "b")
    assert "differ" in broken(lambda m, d: m["policies"]["main.onnx"]["check"]["outputs"][0].__setitem__(0, 9.0), "c")
    assert "update the runtime" in broken(lambda m, d: m.__setitem__("format", 99), "d")
    assert "names only" in broken(lambda m, d: m["roles"].__setitem__("main", "../main.onnx"), "e")


def test_older_all_in_one_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="told when to get up"):
        soccat.build_pack(tmp_path / "p", "t", {"main": HERE.parent / "policies/soccat-v15/all-in-one.onnx"})


# -- the loop, on a fake body and a fake clock ---------------------------------------------------------------------
class FakeBody:
    def __init__(self, pack):
        from soccat_runtime.bus import Health
        self.health, self.on, self.sent, self.fail = Health(7.4, [30] * 16), False, [], False
        self.s = Sensors(pack.default.copy(), np.zeros(16, np.float32), np.zeros(3, np.float32), np.array([0, 0, -1], np.float32), 0.0)

    def read(self):
        if self.fail:
            raise BusError("unplugged")
        return self.s

    def write(self, t):
        self.sent.append(np.array(t))

    def torque(self, on):
        self.on = on

    def slow(self):
        return self.health

    def setup(self):
        pass


@pytest.fixture
def robot(packdir):
    pack, t = Pack(packdir), [100.0]
    r = control.Robot(FakeBody(pack), pack, *config.limits(config.DEFAULT), clock=lambda: t[0])

    def run(seconds, touch=True):
        for _ in range(round(seconds / r.dt)):
            t[0] += r.dt
            if touch:
                r.touch()
            r.tick()
    r.go = run
    run(0.1)
    return r


def test_nothing_moves_before_arm(robot):
    with pytest.raises(control.Refused):
        robot.command(0.2, 0, 0, 1)
    robot.go(1)
    assert not robot.body.sent and not robot.body.on


def test_uncalibrated_or_impossible_pose_does_not_arm(robot):
    robot.calibrated = False
    with pytest.raises(control.Refused, match="calibrated"):
        robot.arm()
    robot.calibrated = True
    robot.body.s.pos[0] = 2.0
    with pytest.raises(control.Refused, match="left_hip_yaw"):
        robot.arm()
    assert not robot.body.on


def test_arm_starts_from_the_present_pose_and_targets_stay_in_range(robot):
    robot.body.s.pos = robot.pack.default + 0.2
    robot.arm()
    robot.go(0.02)
    assert np.abs(robot.body.sent[0] - robot.body.s.pos).max() < 1e-6
    assert np.abs(np.diff(robot.body.sent[:3], axis=0)).max() < 0.01
    robot.go(3)
    assert robot.mode == "on"
    robot.main.act = lambda *a, **k: np.full(16, 50.0, np.float32)
    robot.go(0.02)
    assert (robot.body.sent[-1] <= robot.pack.high).all()


def test_look_and_raise_hand(robot):
    from soccat_runtime.api import Api
    api = Api(robot, robot.pack)
    robot.arm()
    robot.go(3.0)
    idx = {n: robot.pack.joints.index(n) for n in ("neck_yaw", "right_shoulder_pitch")}
    api.routes["look"]({"yaw_deg": 20, "seconds": 2})
    robot.go(1.0)
    assert abs(robot.body.sent[-1][idx["neck_yaw"]] - math.radians(20)) < 0.01
    robot.go(3.0)
    assert abs(robot.body.sent[-1][idx["neck_yaw"]] - math.radians(20)) > 0.1
    api.routes["raise_hand"]({"arm": "right"})
    robot.go(2.0)
    assert robot.body.sent[-1][idx["right_shoulder_pitch"]] > 2.0
    robot.go(3.0)
    assert robot.action is None and robot.body.sent[-1][idx["right_shoulder_pitch"]] < 1.0
    with pytest.raises(control.Refused):
        api.routes["raise_hand"]({"arm": "tail"})


def test_head_is_not_turned_far_right_while_walking(robot):
    robot.arm()                                     # the trained walker freezes with its head more than ~20 deg to the right
    robot.go(3.0)
    i = robot.pack.joints.index("neck_yaw")
    robot.look(math.radians(-60), 0.0, 30)
    robot.go(1.0)
    assert robot.body.sent[-1][i] == pytest.approx(math.radians(-60), abs=0.01)      # standing: as asked
    robot.command(0.15, 0, 0, 30)
    robot.go(0.5)
    assert robot.body.sent[-1][i] == pytest.approx(0.0, abs=0.01)
    robot.go(1.0)
    assert robot.body.sent[-1][i] == pytest.approx(control.HEAD_RIGHT_MAX, abs=0.01)
    robot.look(math.radians(60), 0.0, 30)
    robot.go(1.0)
    assert robot.body.sent[-1][i] == pytest.approx(math.radians(60), abs=0.01)


@pytest.fixture(scope="session")
def mirror_pack(tmp_path_factory):
    return soccat.build_pack(tmp_path_factory.mktemp("m") / "pack", "m", {"main": HERE.parent / "policies/soccat-v15/main.onnx"})


@pytest.fixture
def lopsided(mirror_pack):
    pack, t = Pack(mirror_pack), [100.0]
    r = control.Robot(FakeBody(pack), pack, *config.limits(config.DEFAULT), clock=lambda: t[0])

    def run(seconds):
        for _ in range(round(seconds / r.dt)):
            t[0] += r.dt
            r.touch()
            r.tick()
    r.go = run
    run(0.1)
    r.arm()
    r.go(3.0)
    return r


def test_mirror_table_is_a_mirror(mirror_pack, packdir):
    assert Pack(packdir).policies["main"].mirror is None            # only for a model the manifest calls one_sided
    pack = Pack(mirror_pack)
    order, sign, joints, joint_sign = pack.policies["main"].mirror
    assert (order[order] == np.arange(68)).all() and (sign[order] * sign == 1).all()
    names = pack.joints
    assert names[joints[names.index("left_knee")]] == "right_knee" and joints[names.index("neck_yaw")] == names.index("neck_yaw")
    assert np.allclose(pack.default[joints] * joint_sign, pack.default, atol=1e-3)
    m = json.loads((mirror_pack / "pack.json").read_text())["policies"]["main.onnx"]
    m["mirror"]["obs"][0] = 5
    from soccat_runtime.pack import Policy
    with pytest.raises(PackError, match="mirror"):
        Policy(mirror_pack / "main.onnx", m, 16)


def test_mirrored_on_the_weak_side(lopsided):
    r = lopsided
    for ask, want in ((lambda: r.wave("right"), True), (lambda: r.wave("left"), False), (lambda: r.command(0, 0.1, 0, 5), True),
                      (lambda: r.command(0, -0.1, 0, 5), False)):
        ask()
        r.go(1.0)
        assert r.main.mirrored is want
    r.look(math.radians(-40), 0.0, 30)
    r.command(0.15, 0, 0, 30)
    r.go(1.0)
    assert r.main.mirrored and r.body.sent[-1][r.pack.joints.index("neck_yaw")] == pytest.approx(math.radians(-40), abs=0.01)


def test_holds_its_heading_when_told_to_walk_straight(robot):
    robot.arm()
    robot.go(3.0)
    told, act = [], robot.main.act
    robot.main.act = lambda *a, **k: (told.append(float(a[4][2])), act(*a, **k))[1]

    def face(deg):
        robot.body.s = Sensors(*[getattr(robot.body.s, f) for f in ("pos", "vel", "gyro", "gravity")], math.radians(deg))
    face(170)
    robot.command(0.15, 0, 0, 30)
    robot.go(0.1)
    assert told[-1] == 0
    face(-175)                              # 15 deg to the left, through 180: steer right
    robot.go(0.1)
    assert -0.45 < told[-1] < -0.3 and robot.cmd[2] == 0
    face(-60)                               # turned round by hand: keeps that
    robot.go(0.1)
    assert told[-1] == 0
    robot.command(0.15, 0, 0.5, 30)
    robot.go(0.1)
    assert told[-1] == 0.5                  # asked to turn: left alone
    robot.stop()
    robot.go(0.1)
    assert told[-1] == 0


def test_link_loss_stops_motion_but_not_the_balance(robot):
    robot.arm()
    robot.go(2.5)
    a = robot.command(0.2, 0, 0, 30)
    robot.go(1)
    assert robot.cmd[0] == pytest.approx(0.2)
    n = len(robot.body.sent)
    robot.go(0.7, touch=False)
    assert a.status == "failed" and "contact" in a.message and not robot.cmd.any()
    assert robot.mode == "on" and len(robot.body.sent) == n + 35


@pytest.mark.parametrize("trouble", ["nan", "unplugged", "flat"])
def test_trouble_lets_go(robot, trouble):
    robot.arm()
    robot.go(2.5)
    if trouble == "nan":
        robot.main.act = lambda *a, **k: np.full(16, np.nan, np.float32)
        robot.go(0.02)
        assert np.isfinite(robot.body.sent[-1]).all()
    elif trouble == "unplugged":
        robot.body.fail = True
        robot.go(0.1)
        assert robot.mode == "on"                    # a few lost reads are ridden out
        robot.go(0.2)
    else:
        robot.body.health.volts = 6.0
        robot.go(7)
    assert robot.mode == "limp" and not robot.body.on


# -- the real driver on the simulated bus -----------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["xl330", "hd1910"])
def test_guided_calibration_finds_the_scrambled_robot(packdir, tmp_path, monkeypatch, kind):
    """A 'hand' moves the joints of a simulated robot the way calibrate asks; it must find the hidden signs, zeros and mount."""
    pack = Pack(packdir)
    sim = sim_robot.SimRobot(pack.meta, kind, seed=5)
    q = np.zeros(16)
    pose = {"q": q, "tilt": 0.0}
    reads, move = [0], []

    def step():
        d = sim.data
        d.qpos[:7] = [0, 0, 0.3, math.cos(pose["tilt"] / 2), 0, math.sin(pose["tilt"] / 2), 0]
        cur = d.qpos[sim.qadr].copy()
        new = cur + np.clip(pose["q"] - cur, -0.01, 0.01)
        d.qpos[sim.qadr], d.qvel[:] = new, 0
        d.qvel[sim.dadr] = (new - cur) / sim_robot.PHYS_DT
        sim.mj.mj_forward(sim.model, d)
    sim.step = step
    stop = threading.Event()
    threading.Thread(target=sim.run, args=(stop.is_set,), daemon=True).start()
    cfg = sim.calibration()
    want = (cfg["directions"], cfg["zero_offsets"], cfg["imu_mount"])
    cfg.update(calibrated=False, directions={}, zero_offsets={}, imu_mount=config.DEFAULT["imu_mount"])
    path = tmp_path / "robot.yaml"
    config.save(path, cfg)

    def ask(text):
        if text.startswith("4."):
            pose["tilt"] = math.radians(45)
        time.sleep(1.5 if text[0] == "1" else 0.6)

    def words(name, axis):
        move.append((reads[0] + 45, pack.joints.index(name)))          # once its position at rest has been read
        return "up"
    monkeypatch.setattr("builtins.input", ask)
    monkeypatch.setattr(cli, "positive", words)
    real = cli.Body.read

    def lossy(body):
        reads[0] += 1
        if move and reads[0] >= move[0][0]:
            pose["q"][move.pop(0)[1]] = 0.16
        if reads[0] % 20 < 2:
            raise cli.BusError("lost answer")
        return real(body)
    monkeypatch.setattr(cli.Body, "read", lossy)
    cli.cmd_calibrate(type("A", (), {"pack": packdir, "config": path}))
    stop.set()
    got = config.load(path)
    assert got["calibrated"] and got["directions"] == want[0]
    assert max(abs(got["zero_offsets"][i] - want[1][i]) for i in want[1]) < 0.01
    assert np.abs(np.array(got["imu_mount"]) - want[2]).max() < 0.03
    if kind == "hd1910":
        assert got["servo"]["hd1910_speed_steps"] == 1


def answer(body, tries=10):
    """A reading. Single ones may be missed, as the control loop allows; any other trouble is passed on."""
    for k in range(tries):
        try:
            return body.read()
        except BusError as e:
            if "no answer" not in str(e) or k == tries - 1:
                raise


def answering(body, seconds=10.0):
    """Wait until the simulated robot's thread is up: on a busy computer that takes longer than the bus retries."""
    end = time.monotonic() + seconds
    while len(body.scan()) < len(body.ids) + body.has_imu:
        assert time.monotonic() < end, "the simulated robot does not answer"


def test_setup_writes_the_trained_gains_and_fast_answers(packdir):
    pack = Pack(packdir)
    sim = sim_robot.SimRobot(pack.meta, "xl330")
    stop = threading.Event()
    threading.Thread(target=sim.run, args=(stop.is_set,), daemon=True).start()
    b = Body(**config.body_args(sim.calibration(), pack))
    answering(b)
    b.setup()
    assert {b.get(i, 84, 2) for i in pack.servo_ids} == {400} and {b.get(i, 9, 1) for i in pack.servo_ids} == {0}
    b.close()
    stop.set()


@pytest.mark.parametrize("name,axis,word", [("left_hip_pitch", [0, 1, 0], "BACKWARD"), ("left_shoulder_pitch", [0, -1, 0], "FORWARD"),
                                            ("left_shoulder_roll", [1, 0, 0], "LEFT"), ("neck_yaw", [0, 0, 1], "LEFT"),
                                            ("head_pitch", [0, 1, 0], "DOWN")])
def test_direction_words_match_robot_yaml(name, axis, word):
    assert word in cli.positive(name, axis)


@pytest.mark.parametrize("before", ["verbosity=1\nconsole=both\noverlay_prefix=rk35xx\noverlays=i2c3-m0\n", "verbosity=1\n"])
def test_setup_frees_the_serial_port_once(tmp_path, before):
    import os
    import subprocess
    env, fake = tmp_path / "armbianEnv.txt", tmp_path / "bin"
    env.write_text(before)
    fake.mkdir()
    (fake / "systemctl").write_text("#!/bin/sh\n")
    (fake / "systemctl").chmod(0o755)

    def go():
        return subprocess.run(["sh", HERE / "free_serial.sh", "/dev/ttyS2", env], capture_output=True, text=True, check=True,
                              env={**os.environ, "PATH": f"{fake}:{os.environ['PATH']}"}).stdout
    assert go().endswith("reboot\n")
    got = dict(x.split("=", 1) for x in env.read_text().splitlines())
    assert got["console"] == "display" and got["overlay_prefix"] == "rk3568" and "uart2-m0" in got["overlays"].split()
    assert ("i2c3-m0" in before) == ("i2c3-m0" in got["overlays"])
    assert got["verbosity"] == "1" and (tmp_path / "armbianEnv.txt.before-soccat").read_text() == before
    assert "already" in go()


def test_supply_limit_follows_the_wiring(tmp_path):
    def limit(**servo):
        (tmp_path / "r.yaml").write_text(json.dumps({"servo": servo}))
        return config.limits(config.load(tmp_path / "r.yaml"))[0]["min_volts"]
    assert limit() == 6.4 and limit(bus_volts=6) == 5.4


@pytest.mark.parametrize("imu", ["dxl", "feetech"])
def test_imu_board_on_a_feetech_bus(packdir, imu):
    pack = Pack(packdir)
    sim = sim_robot.SimRobot(pack.meta, "hd1910", imu=imu, vin=6.0)
    stop = threading.Event()
    threading.Thread(target=sim.run, args=(stop.is_set,), daemon=True).start()
    b = Body(**config.body_args(sim.calibration(), pack))
    answering(b)
    s = answer(b)
    assert s.gravity[2] < -0.95 and abs(b.slow().volts - 6.0) < 0.11 and 200 in b.scan()
    if imu == "feetech":
        sim.imu_status = 2
        time.sleep(0.05)
        with pytest.raises(BusError, match="trouble"):
            answer(b)
    stop.set()
    b.close()
