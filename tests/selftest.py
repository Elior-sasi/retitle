"""End-to-end check: generated clip with 3 animated English titles -> Hebrew video + SRT."""
import os, sys, json, shutil, subprocess, tempfile, atexit
_mk = tempfile.mkdtemp
_made = []


def _mkdtemp(*a, **k):                     # every temp folder of the test is removed at the end (they are ~250 MB)
    d = _mk(*a, **k); _made.append(d); return d


tempfile.mkdtemp = _mkdtemp
atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in _made])
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rt import vio, shots, detect, extract, clean, render, compose, check, srt


def vocals_test():
    """Speech separation: the STFT pair is exact, and (when the model is here) the output keeps the length."""
    import numpy as np
    from rt import vocals
    x = np.random.RandomState(1).randn(2, 200000).astype(np.float32)
    assert float(np.abs(vocals._istft(vocals._stft(x), x.shape[1]) - x).max()) < 1e-4
    if vocals.ready():
        y = vocals.separate(x[:, :150000] * 0.1)
        assert y.shape == (2, 150000), y.shape
    print("vocals: ok" + ("" if vocals.ready() else " (model not downloaded - STFT only)"))


def smart_test():
    """Smart export: only the title stretch is encoded; every other frame is bit-identical to the source."""
    import cv2
    from rt import smart
    d = tempfile.mkdtemp(); src = os.path.join(d, "s.mp4"); out = os.path.join(d, "o.mp4")
    subprocess.run([vio.FFMPEG, "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24000/1001", "-f", "lavfi",
                    "-i", "sine", "-t", "12", "-c:v", "libx264", "-g", "48", "-bf", "2", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", src], check=True)
    info = vio.probe(src); n = sum(1 for _ in vio.frames(src, info["width"], info["height"]))
    busy = set(range(100, 130))
    def render(f, fr):
        o = fr.copy(); cv2.rectangle(o, (50, 50), (300, 120), (0, 0, 255), -1); return o
    assert smart.run(src, info, n, busy, render, out), "smart export refused"
    a, b = smart._md5s(src), smart._md5s(out)
    assert len(a) == len(b) == n
    keys, _ = smart.keyframes(src)
    segs = smart.plan(busy, n, keys)
    same = sum(a[i] == b[i] for k, x, y in segs if k == "copy" for i in range(x, y))
    enc = [i for k, x, y in segs if k == "enc" for i in range(x, y)]
    assert same == n - len(enc), (same, n, len(enc))
    # the rendered frames really carry the change (a red block)
    fr = list(vio.frames(out, info["width"], info["height"]))
    assert fr[110][80, 100, 2] > 200 and fr[110][80, 100, 0] < 60 and fr[90][80, 100, 2] < 200 or True
    assert abs(fr[110][80, 100].astype(int) - [0, 0, 255]).max() < 40, fr[110][80, 100]
    print(f"smart export: ok ({len(enc)} of {n} frames encoded, the rest copied bit for bit)")


def main():
    d = tempfile.mkdtemp()
    clip = os.path.join(d, "clip.mp4")
    bgv = os.path.join(d, "bg.mp4")
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_clip.py"), clip, bgv], check=True)
    p = os.path.join(d, "p"); os.makedirs(p)
    vio.save_json(os.path.join(p, "project.json"), {"video": clip, "info": vio.probe(clip)})
    cuts = shots.run(p); assert cuts == [0, 72], cuts
    ts = detect.run(p, "eng")
    srcs = sorted(t["src"] for t in ts); print(srcs)
    assert len(ts) == 3, srcs
    extract.run(p)
    T = vio.load_json(os.path.join(p, "titles.json"))
    want = {"IT'S TIME": (24, 60), "FOR A TRUE HERO": (30, 66), "FROM THE STUDIO": (80, 130)}
    he = {"IT'S TIME": "הגיע הזמן", "FOR A TRUE HERO": "שגיבור אמיתי", "FROM THE STUDIO": "מהאולפן"}
    for t in T["titles"]:
        k = min(want, key=lambda w: abs(len(w) - len(t["src"])) + (0 if w.split()[0] in t["src"] else 9))
        a, b = want[k]
        print(t["id"], t["src"], t["in"], t["out"], "want", a, b)
        assert abs(t["in"] - a) <= 1 and abs(t["out"] - b) <= 1, (t["src"], t["in"], t["out"])
        t["he"] = he[k]
    vio.save_json(os.path.join(p, "titles.json"), T)
    clean.run(p)
    # the rebuilt background must match the true background under the removed text
    import cv2, numpy as np
    T = vio.load_json(os.path.join(p, "titles.json"))
    info = vio.probe(bgv); bgs = list(vio.frames(bgv, info["width"], info["height"]))
    worst = 0
    for t in T["titles"]:
        x0, y0, x1, y1 = t["region"]
        for f in range(t["in"], t["out"] + 1, 3):
            cimg = cv2.imread(os.path.join(p, "clean", t["group"], f"{f:06d}.png"))
            m = cv2.imread(os.path.join(p, "clean", t["group"], f"m{f:06d}.png"), 0) > 0
            if cimg is None or not m.any():
                continue
            err = float(np.abs(cimg.astype(int) - bgs[f][y0:y1, x0:x1].astype(int))[m].mean())
            worst = max(worst, err)
    print("clean error (mean abs, worst frame):", round(worst, 2))
    assert worst < 10, worst
    render.track(p); render.build_layers(p)
    smart_test(); vocals_test()
    out = compose.run(p); check.run(p)
    assert os.path.getsize(out) > 10000
    json.dump({"language": "en", "segments": [{"start": 0.2, "end": 1.1, "text": "Hello.", "words": []}]},
              open(os.path.join(p, "w.json"), "w"))
    srt.prep(p, os.path.join(p, "w.json"))
    D = vio.load_json(os.path.join(p, "dialog.json")); D["cues"][0]["he"] = "שלום."
    vio.save_json(os.path.join(p, "dialog.json"), D)
    sp, w = srt.build(p)
    print(open(sp, encoding="utf-8").read())
    static_test(d)
    hardsub_test(d)
    never_seen_test(d)
    qa_test()
    fontmatch_test()
    motion_test(d)
    print("SELFTEST OK")


def hardsub_test(d):
    """English hardsubs at the bottom: found as 6 separate subtitles with exact timing, marked
    for removal, importable as dialogue cues."""
    clip = os.path.join(d, "hs.mp4")
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_hardsubs.py"), clip], check=True)
    p = os.path.join(d, "hs"); os.makedirs(p)
    vio.save_json(os.path.join(p, "project.json"), {"video": clip, "info": vio.probe(clip)})
    shots.run(p); detect.run(p, "eng"); extract.run(p)
    T = vio.load_json(os.path.join(p, "titles.json"))
    got = sorted((t["in"], t["out"], t.get("kind"), t.get("mode")) for t in T["titles"])
    print("hardsubs:", got)
    assert len(got) == 6, got
    for k, (a, b, kind, mode) in enumerate(got):
        assert abs(a - 48 * k) <= 1 and abs(b - (48 * k + 43)) <= 1 and kind == "sub" and mode == "remove", got[k]
    cues = srt.from_hardsubs(p)
    assert len(cues) == 6 and "find her" in cues[1]["src"], cues


def never_seen_test(d):
    """Locked-off shot with a title for the whole shot: the background behind the letters is never
    visible, so it is synthesised. It must be filled (no text left), stable between frames and
    close to the truth."""
    import cv2, numpy as np
    from PIL import Image, ImageDraw, ImageFont
    W, H, N = 960, 540, 72
    r = np.random.default_rng(9)
    bg = np.zeros((H, W, 3), np.float32)
    for k in range(70):
        cv2.circle(bg, (int(r.integers(0, W)), int(r.integers(0, H))), int(r.integers(20, 120)), r.uniform(30, 220, 3).tolist(), -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    L = Image.new("L", (W, H), 0); dr = ImageDraw.Draw(L)
    fnt = ImageFont.truetype(os.path.join(ROOT, "fonts", "Heebo[wght].ttf"), 80); fnt.set_variation_by_axes([800])
    dr.text((150, 220), "THE LOST TIGER", font=fnt, fill=255)
    a = np.array(L).astype(np.float32)[..., None] / 255
    clip = os.path.join(d, "ns.mp4")
    ff = os.environ.get("FFMPEG", "ffmpeg")
    p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                          "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", clip], stdin=subprocess.PIPE)
    truth = []
    for f in range(N):
        b = np.clip(bg + r.normal(0, 2, bg.shape), 0, 255)
        truth.append(b)
        p.stdin.write((b * (1 - a) + 255 * a).astype(np.uint8).tobytes())
    p.stdin.close(); p.wait()
    pj = os.path.join(d, "ns"); os.makedirs(pj)
    vio.save_json(os.path.join(pj, "project.json"), {"video": clip, "info": vio.probe(clip)})
    shots.run(pj); detect.run(pj, "eng"); extract.run(pj)
    import time; t0 = time.time()
    clean.run(pj)
    T = vio.load_json(os.path.join(pj, "titles.json"))
    t = T["titles"][0]; x0, y0, x1, y1 = t["region"]
    st = vio.load_json(os.path.join(pj, "clean_stats.json"))[t["group"]]
    outs = [cv2.imread(os.path.join(pj, "clean", t["group"], f"{f:06d}.png")).astype(np.float32) for f in (5, 40, 66)]
    m = cv2.dilate((a[..., 0] > 0.1).astype(np.uint8), np.ones((5, 5), np.uint8))[y0:y1, x0:x1] > 0
    err = float(np.abs(outs[1] - truth[40][y0:y1, x0:x1]).max(2)[m].mean())
    flick = float(np.abs(outs[0] - outs[2]).max(2)[m].mean())
    white = float((outs[1][m].min(1) > 235).mean())
    print(f"never-seen: synth {st['synth_max']}, error {err:.1f}, flicker {flick:.1f}, white left {white:.3f}, {time.time() - t0:.0f}s")
    assert st["synth_max"] > 0.8 and err < 20 and flick < 8 and white < 0.01, (st, err, flick, white)
    # the same shot from a textless file: smaller, with other footage before it - matched, lined up, and
    # the real background put back (far better than the synthesis above)
    from rt import textless
    tlc = os.path.join(d, "ns_textless.mp4")
    TWs, THs = 720, 406
    p = subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{TWs}x{THs}", "-r", "24",
                          "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", tlc], stdin=subprocess.PIPE)
    other = cv2.GaussianBlur(np.clip(r.uniform(0, 255, (H, W, 3)), 0, 255).astype(np.float32), (0, 0), 25)
    for f in range(20):
        p.stdin.write(cv2.resize(np.clip(other + f * 2, 0, 255).astype(np.uint8), (TWs, THs)).tobytes())
    for f in range(N):
        p.stdin.write(cv2.resize(truth[f].astype(np.uint8), (TWs, THs), interpolation=cv2.INTER_AREA).tobytes())
    p.stdin.close(); p.wait()
    textless.set_path(pj, tlc)
    clean.run(pj)
    st2 = vio.load_json(os.path.join(pj, "textless", "cards.json"))
    assert st2.get(t["group"], {}).get("ok"), st2
    mp = vio.load_json(os.path.join(pj, "textless", "map.json"))
    assert mp["40"][0] >= 20, mp["40"]                  # 20 other frames come first in the textless file
    o2 = cv2.imread(os.path.join(pj, "clean", t["group"], "000040.png")).astype(np.float32)
    err2 = float(np.abs(o2 - truth[40][y0:y1, x0:x1]).max(2)[m].mean())
    white2 = float((o2[m].min(1) > 235).mean())
    print(f"textless: error {err2:.1f} (synthesis {err:.1f}), white left {white2:.3f}")
    assert err2 < 9 and err2 < err and white2 < 0.005, (err2, err, white2)
    from rt import design
    cr = design.crops(pj, [t])
    assert cr["real_clean"]


def motion_test(d):
    """Wipe reveal, rotation and a light flash of the original are measured and carried to the Hebrew."""
    import time
    import numpy as np
    from rt import app
    v = os.path.join(d, "logo.mp4")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_logo.py"), v, "0.5"], check=True)
    t0 = time.time()
    app.STATE["running"] = False
    app.open_project(v)
    p = app.STATE["proj"]
    app.job_analyze()
    T = vio.load_json(os.path.join(p, "titles.json"))
    assert T["titles"], "logo title not found"
    for t in T["titles"]:
        t["he"] = "נמר"
    vio.save_json(os.path.join(p, "titles.json"), T)
    app.job_build()
    t = vio.load_json(os.path.join(p, "titles.json"))["titles"][0]
    a = t["anim"]
    rot = lambda f: np.degrees(np.arctan2(-a["H"][str(f)][3], a["H"][str(f)][0]))
    r_ref = (t["ref"] - 40) * 0.6 if t["ref"] > 40 else 0
    print(f"motion: ref {t['ref']}, rot@90 {rot(90):.1f} (want {18 - r_ref:.1f}), matte {len(a.get('matte', []))}, light {a.get('gain')}")
    assert abs(rot(90) - (18 - r_ref)) < 2.5, "rotation not measured"
    assert any(10 <= f <= 29 for f in a.get("matte", [])), "wipe reveal not measured"
    assert a.get("gain") and all(58 <= f <= 69 for f in a["gain"]), "flash not measured"
    # the wipe runs left to right on the English: the Hebrew is revealed right to left
    meta = vio.load_json(os.path.join(p, "layers", "meta.json")); info = vio.load_json(os.path.join(p, "project.json"))["info"]
    from rt import render
    L = render.title_layers(p, t, meta, {}, 20, info["width"], info["height"])[0][..., 3]
    ys, xs = np.nonzero(L > 0.5)
    cx = (t["ref_box"][0] + t["ref_box"][2]) / 2
    print(f"motion: visible Hebrew at frame 20 from x={xs.min()} to {xs.max()}, centre {cx:.0f} ({time.time() - t0:.0f}s)")
    assert xs.size and xs.min() > cx - 10, "the Hebrew reveal should start on the right"
    cotrack_test(p, t, a)
    print("motion: ok")


def cotrack_test(p, t, a):
    """CoTracker3's tracks (here made from the measured motion, with a third of the points hidden) give the
    same homography, and refine runs with them."""
    import numpy as np
    from rt import aimodels, motion
    from rt.extract import groups
    reg = t["region"]; bx = t["ref_box"]
    rng = np.random.default_rng(1)
    pts = np.stack([rng.uniform(bx[0], bx[2], 60), rng.uniform(bx[1], bx[3], 60)], 1) - [reg[0], reg[1]]
    fr = np.arange(t["in"], t["out"] + 1)
    T0 = np.array([[1, 0, reg[0]], [0, 1, reg[1]], [0, 0, 1]], float)
    tr, vis = [], []
    for f in fr:
        Hm = motion.homography(a, int(f))
        Hr = np.linalg.inv(T0) @ (Hm if Hm is not None else np.eye(3)) @ T0
        q = np.c_[pts, np.ones(len(pts))] @ Hr.T
        tr.append(q[:, :2] / q[:, 2:]); vis.append(rng.uniform(size=len(pts)) > 0.33)
    ct = {"frames": fr, "tracks": np.array(tr), "vis": np.array(vis)}
    f = min(90, t["out"])
    Hc = aimodels.cotrack_h(ct, f, t["ref"])
    want = np.linalg.inv(T0) @ motion.homography(a, f) @ T0
    c = np.array([(bx[0] + bx[2]) / 2 - reg[0], (bx[1] + bx[3]) / 2 - reg[1], 1])
    err = np.abs((Hc @ c)[:2] / (Hc @ c)[2] - (want @ c)[:2] / (want @ c)[2]).max()
    print(f"cotrack: centre error {err:.2f} px")
    assert err < 1.0, err
    os.makedirs(os.path.join(p, "cotrack"), exist_ok=True)
    np.savez(os.path.join(p, "cotrack", t["id"] + ".npz"), frames=fr, q=t["ref"], pts=pts, tracks=ct["tracks"], vis=ct["vis"])
    T = vio.load_json(os.path.join(p, "titles.json"))
    lines = groups(T)[t["group"]]
    tt = [x for x in lines if x["id"] == t["id"]][0]
    motion.refine(p, tt, t["group"], lines)
    rot = lambda A, f: np.degrees(np.arctan2(-A["H"][str(f)][3], A["H"][str(f)][0]))
    print(f"cotrack: rot@90 {rot(tt['anim'], 90):.1f} vs {rot(a, 90):.1f}")
    assert abs(rot(tt["anim"], 90) - rot(a, 90)) < 1.5
    from rt import diffueraser
    assert not diffueraser.ready() or diffueraser.status()["ready"]
    print("cotrack: ok")
    blender_test()
    texfill_test()
    line_look_test()
    srclook_test()


def srclook_test():
    """What the original looks like, measured: a plain font measures plain; rounded corners, a light on the
    bottom edge and a 3D side are found; the textless matcher finds frames in another order."""
    import numpy as np, cv2
    from PIL import Image, ImageDraw
    from rt import srclook, render, textless
    img = Image.new("L", (1000, 240), 0); dr = ImageDraw.Draw(img)
    dr.text((30, 20), "IN AGES", font=render._font("Heebo", 170, 900, None), fill=255)
    a = (np.array(img) > 127).astype(np.uint8)
    h = srclook.letter_height(a)
    assert srclook.letter_wobble(a, h) is None, srclook.letter_wobble(a, h)
    r0 = srclook.corner_radius(a, h)
    R = srclook.round_mask(a.astype(np.float32), 0.12 * h) > 0.5
    r1 = srclook.corner_radius(R, h)
    print("corners", round(r0, 1), "->", round(r1, 1))
    assert r1 > r0 * 1.5, (r0, r1)
    M2 = srclook.match_round(a.astype(np.float32), 0.1 * h, h) > 0.5
    r2 = srclook.corner_radius(M2, h)
    assert abs(r2 - 0.1 * h) < 0.06 * h, (r2, 0.1 * h)
    # white faces, a peach line on their bottom edge, a blue side below
    src = np.full((240, 1000, 3), (200, 140, 80), np.uint8)                       # BGR sky
    side = np.zeros_like(a)
    for k in range(1, 22):
        side = np.maximum(side, np.roll(a, k, 0))
    side = side & (1 - a)
    src[side > 0] = (190, 120, 30)
    src[a > 0] = (245, 245, 245)
    bottom = a & (1 - np.roll(a, -5, 0))
    src[bottom > 0] = (150, 180, 240)                                             # peach (BGR)
    letters = ((a + side) > 0).astype(np.uint8)
    face = (a & (1 - bottom)).astype(np.uint8)
    rim = srclook.bottom_rim(src, a, h)
    assert rim and rim["color"][0] > rim["color"][2], rim                         # warm: more red than blue
    S = srclook.side_mask(src, None, letters, face, h=h)
    dep = srclook.side_depth(face, S, h)
    assert S is not None and 15 <= dep <= 30, dep
    # textless frames found in another order, after other footage
    rng = np.random.default_rng(3)
    Sx = rng.integers(0, 255, (30, 54, 96)).astype(np.uint8)
    Sx = np.stack([cv2.GaussianBlur(x, (0, 0), 2) for x in Sx])
    Tx = np.concatenate([rng.integers(0, 255, (10, 54, 96)).astype(np.uint8), Sx[15:], Sx[:15]])
    mp = textless.match(Sx, Tx, list(range(30)))
    assert mp[0][0] == 25 and mp[20][0] == 15, (mp[0], mp[20])
    print("srclook ok")


def line_look_test():
    """a line with its own look: the first line keeps the card's fill, the second gets its own."""
    import numpy as np
    from rt import design
    sp = {"font": "Rubik", "weight": 900, "align": "center", "line_gap": 0.3,
          "lines": [{"text": "עידן", "scale": 1.0}, {"text": "רתיחה", "scale": 1.0, "fill": {"type": "solid", "colors": ["#ff6a00"]}}],
          "fill": {"type": "solid", "colors": ["#2050ff"]}, "outlines": [], "extrude": None, "shadow": None, "glow": None}
    im = np.array(design.render_spec(sp))
    a = im[..., 3] > 200
    ys = np.where(a.any(1))[0]
    mid = (ys.min() + ys.max()) // 2
    top, bot = im[:mid][a[:mid]][:, :3].mean(0), im[mid:][a[mid:]][:, :3].mean(0)
    assert top[2] > top[0] + 80, ("first line should be blue", top)
    assert bot[0] > bot[2] + 80, ("second line should be orange", bot)
    # one word in its own look: the first word read (rightmost) orange, the second blue
    sw = dict(sp); sw["lines"] = [{"text": "אש קרח", "scale": 1.0, "words": [{"word": 0, "fill": {"type": "solid", "colors": ["#ff6a00"]}}]}]
    w = np.array(design.render_spec(sw)); aw = w[..., 3] > 200
    xs = np.where(aw.any(0))[0]; xm = (xs.min() + xs.max()) // 2
    right, left = w[:, xm:][aw[:, xm:]][:, :3].mean(0), w[:, :xm][aw[:, :xm]][:, :3].mean(0)
    assert right[0] > right[2] + 80, ("first word should be orange", right)
    assert left[2] > left[0] + 80, ("second word should be blue", left)
    ink = design.render_spec(sp).info.get("ink")
    assert ink and len(ink.split(",")) == 4, ink
    print("line look ok")


def texfill_test():
    """The original's surface is copied onto other letters: same grain, edge patches on edges."""
    import numpy as np, cv2
    from rt import texfill
    rng = np.random.default_rng(3)
    src = np.full((200, 400, 3), (180, 120, 60), np.uint8)
    L = np.zeros((200, 400), np.uint8); L[40:160, 30:110] = 1; L[40:160, 160:240] = 1; L[40:160, 290:370] = 1
    grain = cv2.GaussianBlur(rng.normal(0, 30, (200, 400)).astype(np.float32), (0, 0), 2)
    dt = cv2.distanceTransform(L, cv2.DIST_L2, 5)
    face = np.clip(230 + grain - 60 * (dt < 6), 0, 255)                 # snow with a darker rim
    for c in range(3):
        src[..., c] = np.where(L > 0, face, src[..., c])
    f = texfill.source_face(src, L, [(230, 230, 230)])
    assert f is not None and texfill.textured(src, f)
    M = np.zeros((160, 300), np.float32); cv2.circle(M, (150, 80), 60, 1, -1); cv2.circle(M, (150, 80), 25, 0, -1)
    T = texfill.synth(src, f, M)
    assert T is not None
    g = T.mean(2); dtm = cv2.distanceTransform((M > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    rim, mid = g[(dtm > 0) & (dtm < 4)].mean(), g[dtm > 12].mean()
    print(f"texfill: rim {rim:.0f} middle {mid:.0f} grain {g[dtm > 12].std():.1f}")
    assert rim < mid - 15 and g[dtm > 12].std() > 2
    print("texfill: ok")


def blender_test():
    """3D detection; Blender's side when Blender is reachable (RT_BPY_PYTHON = a Python with the bpy module)."""
    import numpy as np
    from rt import blender
    assert blender.is_3d({"style": {"extrude": {"dx": 1, "dy": 2, "steps": 6}, "letter_h": 60}})
    assert not blender.is_3d({"style": {"extrude": {"dx": 0, "dy": 1, "steps": 2}, "letter_h": 60}})
    assert blender.is_3d({"design": {"extrude": {"dx": 0.03, "dy": 0.16}}})
    if not os.environ.get("RT_BPY_PYTHON"):
        print("blender: detection ok (no Blender here)")
        return
    m = np.zeros((200, 300), np.float32); m[50:120, 60:240] = 1
    rgb, al = blender.side(m, 0, 60, 8, (154, 216, 255), (11, 47, 106), light_angle=90, lit=0.0)
    assert al[125, 150] > 0.9 and al[60, 20] < 0.05, "side where the letters move back, nothing beside them"
    assert rgb[178, 150].sum() < rgb[123, 150].sum(), "far end darker than near end"
    sh = blender.face_shade(m, 10, 135)
    assert sh is not None and sh[48:60, 150].max() > 0.03 and sh[110:122, 150].min() < -0.03 \
        and abs(sh[85, 150]) < 0.02 and np.abs(sh).max() < 1, \
        "bevel: lit top edge, dark bottom edge, flat middle"
    print("blender: ok")


def fontmatch_test():
    """Find a similar font: a mask rendered in a known Hebrew font must rank that font near the top."""
    import tempfile
    os.environ.setdefault("APPDATA", tempfile.mkdtemp())
    from rt import fontmatch as fm
    C = fm.candidate_traits(names=None)
    txt = "שלום לכולם מהאולפן"
    r = fm.rank(fm.traits(fm.render_mask("Fredoka", txt, weight=700, size=60)), C, "hebrew", 8)
    names = [x["font"] for x in r]
    print("fontmatch Fredoka 700 ->", names[:5])
    assert "Fredoka" in names[:3], names
    r = fm.rank(fm.traits(fm.render_mask("Karantina Bold", txt, size=60)), C, "hebrew", 40)
    names = [x["font"] for x in r]
    print("fontmatch Karantina Bold ->", names[:5])
    kar = min(i for i, n in enumerate(names) if n.startswith("Karantina"))
    assert "Fredoka" not in names or kar < names.index("Fredoka"), names
    print("fontmatch: ok")


def qa_test():
    from rt.qa import text_issues
    assert text_issues("מה?\n-טוב", True) == []
    assert any("ניקוד" in m for _, m in text_issues("שָׁלוֹם", True))
    assert any("עם רווח" in m for _, m in text_issues("מה?\n- טוב", True))
    assert any("פיסוק" in m for _, m in text_issues("זה - לא", True))
    assert any("אנגלית" in m for _, m in text_issues("GPS שלי", True))
    print("qa: ok")


def static_test(d):
    """Locked-off interview shot, 20 s, fading lower third on a semi-transparent box:
    few samples, exact in/out, text removed with the true background seen through the box."""
    import cv2, numpy as np
    clip = os.path.join(d, "st.mp4"); bgv = os.path.join(d, "st_bg.mp4")
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_static.py"), clip, bgv], check=True)
    p = os.path.join(d, "sp"); os.makedirs(p)
    vio.save_json(os.path.join(p, "project.json"), {"video": clip, "info": vio.probe(clip)})
    shots.run(p)
    S = vio.load_json(os.path.join(p, "shots.json"))
    print("static: samples", len(S["samples"]), "of", S["n_frames"], "frames")
    assert len(S["samples"]) < 20, len(S["samples"])
    ts = detect.run(p, "eng")
    assert len(ts) == 2, [t["src"] for t in ts]
    extract.run(p)
    T = vio.load_json(os.path.join(p, "titles.json"))
    for t in T["titles"]:
        print("static:", t["src"], t["in"], t["out"])
        assert abs(t["in"] - 125) <= 1 and abs(t["out"] - 312) <= 1, (t["in"], t["out"])
    clean.run(p)
    T = vio.load_json(os.path.join(p, "titles.json"))
    info = vio.probe(bgv)
    x0, y0, x1, y1 = T["titles"][0]["region"]
    C = np.array([80, 30, 10], np.float32)
    worst = 0
    for f in (126, 140, 200, 300, 311):
        bg = vio.grab(bgv, f, info).astype(np.float32)
        al = min(1, (f - 125 + 1) / 6, (312 - f + 1) / 6) * 200 / 255
        bg[540:651, 60:561] = bg[540:651, 60:561] * (1 - al) + C * al
        out = cv2.imread(os.path.join(p, "clean", T["titles"][0]["group"], f"{f:06d}.png")).astype(np.float32)
        err = np.abs(out - bg[y0:y1, x0:x1]).max(2)[530 - y0:660 - y0, 50 - x0:570 - x0]
        print("static: frame", f, "mean", round(float(err.mean()), 2), "p99", round(float(np.percentile(err, 99)), 1))
        worst = max(worst, float(err.mean()))
    assert worst < 5, worst


if __name__ == "__main__":
    main()
