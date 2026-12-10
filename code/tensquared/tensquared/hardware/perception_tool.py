"""Set up and check camera perception on your own machine (opens OpenCV windows).

    python -m tensquared.hardware.perception_tool cameras              # which camera index is which
    python -m tensquared.hardware.perception_tool mat --out mat.pdf    # printable calibration mat
    python -m tensquared.hardware.perception_tool tune --camera 1      # click the block, then the target
    python -m tensquared.hardware.perception_tool calibrate            # block on each mat cross, SPACE
    python -m tensquared.hardware.perception_tool check                # live overlay + the model's text

Keys in the windows: SPACE capture, s skip, q quit. Settings go to workspace/robot/perception.json.
See docs/real_arm_perception.md for the full procedure.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .perception import (MAT_EDGE_X, MAT_POINTS, PRESETS, PerceptionConfig, Perceiver, annotate, find_blob,
                         fit_homography, sample_color)


def _open(cfg: PerceptionConfig):
    from .cameras import Camera
    return Camera(int(cfg.camera), *cfg.size)


def _show(cv2, name, rgb):
    cv2.imshow(name, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return cv2.waitKey(15) & 0xFF


def cmd_cameras(args):
    from .cameras import list_cameras
    cams = list_cameras()
    if not cams:
        print("No cameras found. On macOS allow camera access for your terminal app (System Settings > "
              "Privacy & Security > Camera) and try again.")
    for c in cams:
        print(f"camera {c['index']}: {c['width']}x{c['height']}")
    print("On a MacBook, 0 is usually the built-in camera and 1 the USB camera.")


def cmd_mat(args):
    """A printable sheet with crosses at known robot-frame positions (print at 100% scale)."""
    from PIL import Image, ImageDraw
    dpi = 150
    w_cm, h_cm = 21.0, 29.7                      # A4 portrait (also fits on US Letter if centred)
    px = lambda cm: int(round(cm / 2.54 * dpi))
    img = Image.new("RGB", (px(w_cm), px(h_cm)), "white")
    d = ImageDraw.Draw(img)

    def to_img(x, y):                            # robot (x forward, y left) -> image (near edge at bottom)
        return px(w_cm / 2 - y), px(h_cm - (x - MAT_EDGE_X))

    for x, y in MAT_POINTS:
        u, v = to_img(x, y)
        r = px(1.0)
        d.line([u - r, v, u + r, v], fill="black", width=3)
        d.line([u, v - r, u, v + r], fill="black", width=3)
        d.text((u + px(0.4), v + px(0.3)), f"x={x:g} y={y:g}", fill="black")
    u0, v0 = to_img(MAT_EDGE_X + 1.5, 9.0)
    d.line([u0, v0, u0 + px(10), v0], fill="black", width=4)
    d.text((u0, v0 + px(0.3)), "10 cm: measure this after printing", fill="black")
    d.text((px(1), px(1)), "FAR EDGE (away from robot)", fill="black")
    d.text((px(1), px(h_cm) - px(1.5)),
           f"NEAR EDGE: place {MAT_EDGE_X:g} cm in front of the arm's pan axis, centred on the arm", fill="black")
    img.save(args.out, resolution=dpi)
    print(f"Wrote {args.out}. Print at 100% (no 'fit to page') and check the 10 cm bar.")


def _click_color(cv2, cam, title: str):
    clicked: list[tuple[int, int]] = []
    win = f"tune: {title}"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: clicked.append((x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    print(f"Click the {title} in the window (q to keep the current colour).")
    while not clicked:
        if _show(cv2, win, cam.latest()) == ord("q"):
            cv2.destroyWindow(win)
            return None
    frame = cam.latest()
    cv2.destroyWindow(win)
    return sample_color(frame, *clicked[-1])


def cmd_tune(args):
    import cv2
    cfg = PerceptionConfig.load()
    if args.camera is not None:
        cfg.camera = args.camera
    if args.height_cm:
        cfg.object_height_cm = args.height_cm
    if args.object_preset:
        cfg.object_color = PRESETS[args.object_preset]
    if args.target_preset:
        cfg.target_color = PRESETS[args.target_preset]
    cam = _open(cfg)
    try:
        if not args.object_preset:
            c = _click_color(cv2, cam, "BLOCK")
            cfg.object_color = c or cfg.object_color
        if not args.target_preset:
            c = _click_color(cv2, cam, "TARGET (flat coloured paper)")
            cfg.target_color = c or cfg.target_color
        cfg.save()
        print("Saved colours. Showing masks: the block and target should be the only white areas. q to finish.")
        from .perception import color_mask
        while True:
            f = cam.latest()
            m = color_mask(f, cfg.object_color) | color_mask(f, cfg.target_color)
            dets = {"object": find_blob(f, cfg.object_color, cfg.min_area_px),
                    "target": find_blob(f, cfg.target_color, cfg.min_area_px)}
            both = np.concatenate([annotate(f, dets), np.repeat(m[:, :, None], 3, 2)], 1)
            if _show(cv2, "tune: detections | mask", both) == ord("q"):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()


def cmd_calibrate(args):
    import cv2
    cfg = PerceptionConfig.load()
    which = args.which
    ranges = cfg.object_color if which == "object" else cfg.target_color
    points = MAT_POINTS
    if args.points:
        points = [tuple(float(v) for v in p.split(",")) for p in args.points.split(";")]
    cam = _open(cfg)
    px, cm = [], []
    print(f"Calibrating with the {'BLOCK' if which == 'object' else 'TARGET'}. Put the camera where it will stay.")
    if not args.points:
        print(f"Lay the printed mat with its near edge {MAT_EDGE_X:g} cm in front of the arm's pan axis, centred.")
    print("The arm must be out of view of the crosses (move it up and back). Keys: SPACE capture, s skip, q quit.")
    try:
        for x, y in points:
            print(f"  Put the {which} centre on x={x:g}, y={y:g} cm and press SPACE")
            while True:
                f = cam.latest()
                b = find_blob(f, ranges, cfg.min_area_px)
                key = _show(cv2, "calibrate", annotate(f, {"object": b}, [f"place on x={x:g} y={y:g}, SPACE"]))
                if key == ord(" ") and b is not None:
                    # Average a few frames for a steadier centre.
                    pts = []
                    for _ in range(8):
                        b2 = find_blob(cam.latest(), ranges, cfg.min_area_px)
                        if b2:
                            pts.append(b2["px"])
                        time.sleep(0.03)
                    px.append(np.mean(pts, axis=0).tolist())
                    cm.append([x, y])
                    print(f"    pixel ({px[-1][0]:.0f}, {px[-1][1]:.0f})")
                    break
                if key == ord(" "):
                    print("    not detected: run `tune` again or improve the lighting")
                if key == ord("s"):
                    break
                if key == ord("q"):
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        cam.close()
        cv2.destroyAllWindows()
    if len(px) < 4:
        sys.exit("Need at least 4 captured points; nothing saved.")
    H, err, rms = fit_homography(px, cm)
    for (x, y), e in zip(cm, err):
        print(f"  ({x:g}, {y:g}) error {e:.2f} cm")
    print(f"RMS error {rms:.2f} cm over {len(px)} points (under 0.5 cm is good; over 1 cm, recapture).")
    if which == "object":
        cfg.homography, cfg.calib_points, cfg.calib_rms_cm = H.tolist(), [{"px": p, "cm": c} for p, c in zip(px, cm)], rms
    else:
        cfg.target_homography = H.tolist()
    cfg.save()
    print(f"Saved to {cfg.path()}")


def cmd_check(args):
    import cv2
    from ..policies.llm_tools import LLMToolPolicy
    cfg = PerceptionConfig.load()
    per = Perceiver(cfg)
    cam = _open(cfg)
    fmt = LLMToolPolicy._fmt
    print("Move the block around: the overlay shows its robot-frame position. q to quit.")
    t_print = 0.0
    try:
        while True:
            f = cam.latest()
            dets = per.update(f)
            o, t = per.estimate("object"), per.estimate("target")
            lines = [f"red cube position: {fmt(o / 100)} cm" if o is not None else "block: not seen",
                     f"green target position: {fmt(t / 100)} cm" if t is not None else "target: not seen"]
            if time.time() - t_print > 1.0:
                print(" | ".join(lines))
                t_print = time.time()
            if _show(cv2, "check", annotate(f, dets, lines)) == ord("q"):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()


def main(argv=None):
    p = argparse.ArgumentParser(prog="perception_tool")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cameras")
    m = sub.add_parser("mat")
    m.add_argument("--out", default="calibration_mat.pdf")
    t = sub.add_parser("tune")
    t.add_argument("--camera", type=int)
    t.add_argument("--height-cm", type=float, help="height of your block (default 3)")
    t.add_argument("--object-preset", choices=sorted(PRESETS))
    t.add_argument("--target-preset", choices=sorted(PRESETS))
    c = sub.add_parser("calibrate")
    c.add_argument("--which", choices=["object", "target"], default="object")
    c.add_argument("--points", help="your own points instead of the mat, 'x,y;x,y;...' in cm")
    sub.add_parser("check")
    a = p.parse_args(argv)
    {"cameras": cmd_cameras, "mat": cmd_mat, "tune": cmd_tune, "calibrate": cmd_calibrate, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
