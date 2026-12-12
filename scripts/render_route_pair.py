"""Render an audited pair of T800 square trials. No interpolation of robot poses."""

import argparse
from bisect import bisect_right
from contextlib import closing
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_routes import read_npz, verify  # Also locates the checkout's code/ directory.
from render_policy_states import build_scene_xml
from waypoints import DIRECTIONS, MODES, HZ, RADIUS, corners


WIDTH, HEIGHT = 728, 648
ACCENTS = ((191, 81, 16), (16, 85, 186))
STROKES = ((1., .49, .16, 1.), (.18, .67, 1., 1.))


def pair(panel, seed, direction, *, preview=False):
    trials = []
    # Keep the position-feedback baseline in the blue (right) panel in both comparisons.
    for mode in (("preview", "feedback") if preview else MODES):
        route = f"{mode}-{direction}"
        folder = panel / f"{route}-s{seed}"
        report = json.loads((folder / "metrics.json").read_bytes())
        states = read_npz(folder / "policy_states.npz")
        _, run, start = verify(seed, route, report, read_npz(folder / "rollout_metrics.npz"), states)
        if run["steps"] == 0:
            raise ValueError("No continuous pose was logged before the first reset")
        if trials and not np.array_equal(start, trials[0][2]):
            raise ValueError("The two simulations did not start together")
        trials.append((states, run, start))
    return trials


def load_scene(xml):
    # Relative SDK paths stay intact. Floor and lights are display-only.
    with NamedTemporaryFile(dir=xml.parent, suffix=".xml", delete=False) as f:
        temp = Path(f.name)
    try:
        build_scene_xml(xml, temp)
        tree = ET.parse(temp)
        tex = tree.find(".//texture[@name='policy_ground_tex']")
        tex.attrib.update(rgb1=".10 .145 .19", rgb2=".13 .19 .25")
        tree.find(".//light[@name='policy_directional_fill']").set("diffuse", ".52 .52 .52")
        tree.find(".//headlight").set("ambient", ".42 .42 .42")
        tree.write(temp, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(temp))
        # Avoid long moving shadows from the SDK's tracking spotlight.
        for index in range(model.nlight):
            if model.light(index).name == "spotlight":
                model.light_active[index] = False
        return model
    finally:
        temp.unlink(missing_ok=True)


def camera_for(trials, goals, fovy):
    xy = np.vstack([goals, *(s["root_pos"][:, :2] - origin[:2] for s, _, origin in trials)])
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 90., -56.
    cam.lookat[:2] = (xy.min(0) + xy.max(0)) / 2
    cam.lookat[1] -= .24
    cam.lookat[2] = .52
    # A single perspective and scale for both complete trajectories.
    dx, dy = np.ptp(xy, axis=0)
    cam.distance = max((dx + 2) * HEIGHT / WIDTH, .84 * dy + 2.15) / (1.90 * math.tan(math.radians(fovy/2)))
    return cam


def line(scene, a, b, radius, color):
    if scene.ngeom >= scene.maxgeom:
        raise ValueError("Trajectory exceeded the render scene capacity")
    geom = scene.geoms[scene.ngeom]
    kind = mj.mjtGeom.mjGEOM_CAPSULE
    mj.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(color, dtype=np.float32))
    mj.mjv_connector(geom, kind, radius, np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    scene.ngeom += 1


def marks(scene, goals, count, path, stroke):
    # Every line is a display object in mjvScene, never a physics or policy input.
    for i, (x, y) in enumerate(goals):
        color = (.29, .92, .68, 1.) if i < count else ((1., .89, .38, 1.) if i == count else (.61, .68, .77, 1.))
        angle = np.linspace(0, math.tau, 33)
        ring = np.column_stack([x + RADIUS*np.cos(angle), y + RADIUS*np.sin(angle), np.full(33, .012)])
        for a, b in zip(ring, ring[1:]):
            line(scene, a, b, .029 if i == count else .017, color)
        start = np.asarray(goals[i-1])
        end = np.array([x, y])
        axis = (end - start) / np.linalg.norm(end - start)
        side = np.array([-axis[1], axis[0]])
        mid = (start+end)/2
        for offset in (-.085, .085):
            line(scene, [*(mid - .064*axis + offset*side), .015], [*(mid + .064*axis), .015],
                 .017, (.76, .86, .93, 1.))
        for t in np.arange(.15, .85, .07):
            line(scene, [*(start+t*(end-start)), .006], [*(start+(t+.035)*(end-start)), .006],
                 .009, (.58, .66, .74, 1.))
    for a, b in zip(path, path[1:]):
        line(scene, [*a, .029], [*b, .029], .024, stroke)


def render_step(model, data, renderer, cam, trial, goals, step, index):
    states, run, origin = trial
    n = min(step, run["steps"])
    count = bisect_right(run["visits"], n)
    data.qpos[:3] = states["root_pos"][n-1]
    # Move both scenes to the same start. The data used for scoring is untouched.
    data.qpos[:2] -= origin[:2]
    data.qpos[3:7] = states["root_quat_wxyz"][n-1]
    for name, value in zip(states["joint_names"], states["joint_pos"][n-1]):
        data.qpos[model.joint(str(name)).qposadr[0]] = value
    mj.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    trace = np.vstack([[0., 0.], states["root_pos"][:n-1:5, :2] - origin[:2], data.qpos[:2]])
    marks(renderer.scene, goals, count, trace, STROKES[index])
    return Image.fromarray(renderer.render()), count


def make_frame(trials, scene, goals, step, seed, fonts):
    canvas = Image.new("RGB", (1536, 864), "#f7f9fc")
    draw = ImageDraw.Draw(canvas)
    title, body, small = fonts
    labels = ("提前转向", "进圆再转") if trials[0][1]["mode"] == "preview" else ("按时间转弯", "按位置纠偏")
    turn = "逆时针" if trials[0][1]["direction"] == "ccw" else "顺时针"
    draw.text((32, 38), f"T800    /    方形路线    ·    {turn}    ·    种子 {seed}", fill="#142636", font=title, anchor="lm")
    draw.text((1504, 40), f"仿真      {step / HZ:05.2f} s", fill="#30465a", font=body, anchor="rm")
    for i, trial in enumerate(trials):
        x, run = 32 + i * 744, trial[1]
        picture, count = render_step(*scene, trial, goals, step, i)
        canvas.paste(picture, (x, 126))
        label = labels[i]
        draw.rectangle((x, 83, x+7, 110), fill=ACCENTS[i])
        draw.text((x+19, 95), label, font=body, fill=ACCENTS[i], anchor="lm")
        state = f"已到 {count} / 4"
        if step >= run["steps"]:
            status = {"finished":"走完", "terminated":"提前终止", "timeout":"时间到"}[run["status"]]
            state += f"    {run['steps']/HZ:.2f} s {status}" + (" · 定格" if step > run["steps"] else "")
        draw.text((x+WIDTH, 96), state, font=small, fill="#264461", anchor="rm")
    draw.text((32, 811), "边长 3 m     ·     速度指令 0.75 m/s     ·     依次进入四个半径 0.40 m 的圆", font=small, fill="#314758", anchor="lm")
    draw.text((1504, 811), "黄色为下一目标     ·     绿色为已到达", font=small, fill="#314758", anchor="rm")
    draw.rectangle((32, 844, 1504, 849), fill="#dce3eb")
    end = max(run["steps"] for _, run, _ in trials)
    draw.rectangle((32, 844, 32+round(1472*step/end), 849), fill="#1558c3")
    return np.asarray(canvas)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, required=True)
    cli.add_argument("--xml", type=Path, required=True)
    cli.add_argument("--font", required=True, help="Path to a Chinese-capable TrueType or OpenType font")
    cli.add_argument("--seed", type=int, default=3001)
    cli.add_argument("--direction", choices=DIRECTIONS, default="ccw")
    cli.add_argument("--preview", action="store_true",
                     help="Compare early turn-in with position feedback instead of the timed schedule")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--step", type=int, help="One-based step for a still PNG instead of the MP4")
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    suffix = ".png" if args.step is not None else ".mp4"
    if args.output.suffix.lower() != suffix:
        cli.error(f"Choose a new {suffix} output")
    trials = pair(args.panel, args.seed, args.direction, preview=args.preview)
    end = max(run["steps"] for _, run, _ in trials)
    goals = corners(args.direction)
    model = load_scene(args.xml)
    data = mj.MjData(model)
    cam = camera_for(trials, goals, model.vis.global_.fovy)
    fonts = [ImageFont.truetype(args.font, size) for size in (33, 29, 25)]
    with closing(mj.Renderer(model, width=WIDTH, height=HEIGHT)) as renderer:
        def frame(step):
            return make_frame(trials, (model, data, renderer, cam), goals, step, args.seed, fonts)
        if args.step is not None:
            if not 1 <= args.step <= end:
                cli.error(f"Choose a step from 1 to {end}")
            imageio.imwrite(args.output, frame(args.step))
            return
        with imageio.get_writer(args.output, fps=HZ, codec="libx264", quality=6,
                                macro_block_size=None, output_params=["-movflags", "+faststart"]) as writer:
            for i in range(1, end+1):
                writer.append_data(frame(i))
                if i % HZ == 0:
                    print(i, "/", end, flush=True)


if __name__ == "__main__":
    main()
