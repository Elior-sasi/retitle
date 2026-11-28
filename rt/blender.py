"""Blender (blender.org, free, GPL) as the 3D engine for titles with depth: the letters' side is built as real
geometry from the exact letter shape the design engine drew (its contours, holes included), extruded towards the
measured direction (with perspective towards a vanishing point when the original has it), lit by a light from
the original's light direction, and rendered by Cycles with a transparent background.
The face, outlines, texture and decorations stay with the design engine; only the side is Blender's.

Portable Blender (no installer) in %LOCALAPPDATA%/Retitle/blender, about 400 MB, downloaded once from
download.blender.org. Runs without a window (blender -b --factory-startup -P script). Renders are cached by
their input, so a design round that changes only colours of the face does not run Blender again.
Off with the setting "blender" (sets RT_NO_BLENDER)."""
import os, sys, json, glob, hashlib, shutil, subprocess, threading, zipfile, tempfile
import numpy as np
import cv2
from . import vio, propaint

VERSION = "4.2.23"
ZIP = f"https://download.blender.org/release/Blender4.2/blender-{VERSION}-windows-x64.zip"
STATE = {"state": "idle", "progress": None, "what": "", "error": ""}
_T = [None]

SCRIPT = r'''
import bpy, bmesh, json, sys, math
from mathutils import Vector
job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
W, H = job["w"], job["h"]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
d = float(job["depth"])                                # z length of the side (its look comes from the 2D offsets)
bm = bmesh.new()
tlayer = bm.verts.layers.float.new("t")
back_edges = []
steps = max(1, int(job["steps"]))
for loop in job["loops"]:                              # every contour of the letters: a wall from the face back,
    n = len(loop)                                      # in rings placed by the same 2D model as the design engine
    if n < 3:
        continue
    rings = []
    for k in range(steps + 1):
        t = k / steps
        s = 1 - (1 - job["ds"]) * t                    # perspective: the far end shrinks towards the vanishing point
        ring = []
        for x, y in loop:
            bx = s * x + (1 - s) * job["vx"] + job["dx"] * t
            by = s * y + (1 - s) * job["vy"] + job["dy"] * t
            v = bm.verts.new((bx, H - by, -d * t)); v[tlayer] = t
            ring.append(v)
        rings.append(ring)
    last = rings[-1]
    back_edges += [bm.edges.new((last[i], last[(i + 1) % n])) for i in range(n)]
    for k in range(steps):
        A, B = rings[k], rings[k + 1]
        for i in range(n):
            j = (i + 1) % n
            try:
                bm.faces.new((A[i], A[j], B[j], B[i]))
            except ValueError:
                pass
try:                                                   # the far face (shows where the side is deeper than a stroke)
    bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=back_edges)
except Exception:
    pass
bm.normal_update()
me = bpy.data.meshes.new("side")
bm.to_mesh(me); bm.free()
ob = bpy.data.objects.new("side", me)
sc.collection.objects.link(ob)
for p in me.polygons:
    p.use_smooth = False
# material: near -> far colour by t, darker to the far end (shade), lit by the original's light direction
mat = bpy.data.materials.new("side"); mat.use_nodes = True
nt = mat.node_tree; nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
em = nt.nodes.new("ShaderNodeEmission")
attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_name = "t"
mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
mix.inputs[6].default_value = job["near"] + [1.0]; mix.inputs[7].default_value = job["far"] + [1.0]
nt.links.new(attr.outputs["Fac"], mix.inputs[0])
geo = nt.nodes.new("ShaderNodeNewGeometry")
dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
dot.inputs[1].default_value = job["light"]
nt.links.new(geo.outputs["Normal"], dot.inputs[0])
lam = nt.nodes.new("ShaderNodeMath"); lam.operation = "ABSOLUTE"        # both wall sides face the light alike
nt.links.new(dot.outputs["Value"], lam.inputs[0])
lit = nt.nodes.new("ShaderNodeMapRange")
lit.inputs["To Min"].default_value = 1 - job["lit"]; lit.inputs["To Max"].default_value = 1.0
nt.links.new(lam.outputs[0], lit.inputs["Value"])
dark = nt.nodes.new("ShaderNodeMapRange")
dark.inputs["To Min"].default_value = 1.0; dark.inputs["To Max"].default_value = 1 - job["shade"]
nt.links.new(attr.outputs["Fac"], dark.inputs["Value"])
m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY"
nt.links.new(lit.outputs[0], m1.inputs[0]); nt.links.new(dark.outputs[0], m1.inputs[1])
mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
mul.inputs[0].default_value = 1.0
nt.links.new(mix.outputs[2], mul.inputs[6])
cmb = nt.nodes.new("ShaderNodeCombineColor")
for i in range(3):
    nt.links.new(m1.outputs[0], cmb.inputs[i])
nt.links.new(cmb.outputs[0], mul.inputs[7])
nt.links.new(mul.outputs[2], em.inputs["Color"])
nt.links.new(em.outputs[0], out.inputs["Surface"])
mat.blend_method = "BLEND" if job["opacity"] < 0.999 else "OPAQUE"
me.materials.append(mat)
# camera: orthographic, one Blender unit = one pixel, looking down -Z
cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = float(max(W, H))
co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co)
co.location = (W / 2.0, H / 2.0, 1000.0); co.rotation_euler = (0, 0, 0)
cam.clip_end = 5000.0 + d
sc.camera = co
sc.render.resolution_x = W; sc.render.resolution_y = H; sc.render.resolution_percentage = 100
sc.render.film_transparent = True
sc.render.filter_size = 1.0
sc.render.engine = "CYCLES"                     # emission only: a few samples are clean; works without a window
sc.cycles.samples = 16
sc.cycles.use_denoising = False
sc.cycles.pixel_filter_type = "BOX"
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
sc.render.filepath = job["out"]
bpy.ops.render.render(write_still=True)
'''


FACE_SCRIPT = r'''
import bpy, json, sys
job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
W, H = job["w"], job["h"]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
sc = bpy.context.scene
cu = bpy.data.curves.new("face", "CURVE"); cu.dimensions = "2D"; cu.fill_mode = "BOTH"
cu.bevel_depth = job["bevel"]; cu.bevel_resolution = 4
for loop in job["loops"]:
    sp = cu.splines.new("POLY"); sp.points.add(len(loop) - 1)
    for p, (x, y) in zip(sp.points, loop):
        p.co = (x, H - y, 0.0, 1.0)
    sp.use_cyclic_u = True
ob = bpy.data.objects.new("face", cu); sc.collection.objects.link(ob)
mat = bpy.data.materials.new("shade"); mat.use_nodes = True
nt = mat.node_tree; nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
geo = nt.nodes.new("ShaderNodeNewGeometry")
dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; dot.inputs[1].default_value = job["light"]
nt.links.new(geo.outputs["Normal"], dot.inputs[0])
m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY_ADD"
m.inputs[1].default_value = 0.5; m.inputs[2].default_value = 0.5 - 0.5 * job["light"][2]
nt.links.new(dot.outputs["Value"], m.inputs[0])
nt.links.new(m.outputs[0], em.inputs["Strength"]); em.inputs["Color"].default_value = (1, 1, 1, 1)
nt.links.new(em.outputs[0], out.inputs["Surface"])
cu.materials.append(mat)
cam = bpy.data.cameras.new("cam"); cam.type = "ORTHO"; cam.ortho_scale = float(max(W, H))
co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); co.location = (W / 2, H / 2, 1000); sc.camera = co
sc.render.resolution_x = W; sc.render.resolution_y = H; sc.render.film_transparent = True
sc.render.engine = "CYCLES"; sc.cycles.samples = 16; sc.cycles.use_denoising = False; sc.cycles.pixel_filter_type = "BOX"
sc.view_settings.view_transform = "Raw" if "Raw" in [i.identifier for i in sc.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
sc.render.filepath = job["out"]
bpy.ops.render.render(write_still=True)
'''


def home():
    return os.path.join(os.path.dirname(propaint.home()), "blender")


def exe():
    for p in glob.glob(os.path.join(home(), "blender-*", "blender.exe" if os.name == "nt" else "blender")):
        return p
    return shutil.which("blender") if os.environ.get("RT_SYSTEM_BLENDER") else None


def ready():
    if os.environ.get("RT_BPY_PYTHON"):               # tests: Blender as the bpy Python module
        return True
    p = exe()
    return bool(p) and os.path.exists(p)


def on():
    return ready() and not os.environ.get("RT_NO_BLENDER")


def install():
    h = home(); os.makedirs(h, exist_ok=True)
    STATE.update(state="installing", progress=0.0, error="", what="מוריד את Blender")
    try:
        z = os.path.join(h, "blender.zip")
        if not ready():
            try:
                _get(ZIP, z)
            except Exception:                      # the pinned build moved: take the newest 4.2 LTS for Windows
                import urllib.request, re
                base = "https://download.blender.org/release/Blender4.2/"
                html = urllib.request.urlopen(urllib.request.Request(base, headers={"User-Agent": "Retitle"}),
                                              timeout=60).read().decode("utf-8", "replace")
                names = sorted(set(re.findall(r"blender-4\.2\.(\d+)-windows-x64\.zip", html)), key=int)
                if not names:
                    raise
                _get(base + f"blender-4.2.{names[-1]}-windows-x64.zip", z)
            STATE["what"] = "פורס את Blender"
            with zipfile.ZipFile(z) as zf:
                zf.extractall(h)
            os.remove(z)
        STATE.update(state="ready", progress=1.0, what="")
    except Exception as e:
        STATE.update(state="error", error=str(e)[:300], what="")
        raise


def _get(url, dst):
    import urllib.request
    tmp = dst + ".part"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Retitle"}), timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0); done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); done += len(b)
            if total:
                STATE["progress"] = 0.95 * done / total
    os.replace(tmp, dst)


def install_async():
    if _T[0] and _T[0].is_alive():
        return
    _T[0] = threading.Thread(target=lambda: propaint._safe(install), daemon=True)
    _T[0].start()


def status():
    if ready() and STATE["state"] != "installing":
        STATE.update(state="ready")
    return dict(STATE, ready=ready(), gpu=propaint.gpu())


def run(script, args=None, timeout=600):
    """Run a Python script inside Blender without a window (for Claude's own Blender work in full mode)."""
    if not ready():
        raise RuntimeError("Blender עוד לא מותקן - מתקינים אותו בהעדפות")
    bpy_py = os.environ.get("RT_BPY_PYTHON")
    cmd = ([bpy_py, script] if bpy_py else [exe(), "-b", "--factory-startup", "-noaudio", "-P", script]) + ["--"] + list(args or [])
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if p.returncode != 0:
        raise RuntimeError("Blender נכשל: " + (p.stderr or p.stdout or "")[-400:])
    return p.stdout


def _lin(c):
    c = np.asarray(c, np.float64) / 255.0
    return [float(x) for x in np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)]


def _cache():
    d = os.path.join(home(), "cache"); os.makedirs(d, exist_ok=True)
    return d


def side(mask, dx, dy, steps, near, far, shade=0.3, depth_scale=1.0, vanish=None, light_angle=135.0, lit=0.45,
         opacity=1.0):
    """The 3D side of letters `mask` (float 0..1, the face incl. outlines), seen from the front: the back face
    sits dx, dy px away (perspective: scaled by depth_scale towards vanish [x, y] px). near/far: RGB 0..255.
    Returns (rgb float32 (h, w, 3) in 0..255 RGB, alpha float32 (h, w)) or None when Blender is not available."""
    if not on():
        return None
    h, w = mask.shape[:2]
    m8 = (mask > 0.5).astype(np.uint8)
    cs, _ = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    loops = []
    for c in cs:
        if cv2.contourArea(c) < 2:
            continue
        a = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2).astype(np.float64) + 0.5
        loops.append([[round(float(x), 2), round(float(y), 2)] for x, y in a])
    if not loops:
        return None
    a = np.radians(light_angle)                       # 135 = from the top left (image coordinates, y down)
    L = [float(np.cos(a)), float(np.sin(a)), 0.6]
    n = float(np.linalg.norm(L)); L = [x / n for x in L]
    ys, xs = np.nonzero(m8)
    vx = float(vanish[0]) if vanish else float(xs.mean()); vy = float(vanish[1]) if vanish else float(ys.mean())
    job = {"w": int(w), "h": int(h), "loops": loops, "dx": float(dx), "dy": float(dy), "steps": int(max(1, steps)),
           "depth": float(max(4.0, np.hypot(dx, dy))), "ds": float(depth_scale or 1.0), "vx": vx, "vy": vy,
           "near": _lin(near), "far": _lin(far), "shade": 1 - (1 - float(shade or 0)) ** 2.2,   # sRGB darkening -> linear
           "lit": float(lit), "light": L,
           "opacity": float(opacity)}
    key = hashlib.sha1((json.dumps(job, sort_keys=True) + VERSION + SCRIPT).encode()).hexdigest()[:20]
    out = os.path.join(_cache(), key + ".png")
    if not os.path.exists(out):
        fd, jp = tempfile.mkstemp(suffix=".json"); os.close(fd)
        sp = os.path.join(_cache(), "side.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(SCRIPT)
        job["out"] = out
        vio.save_json(jp, job)
        try:
            run(sp, [jp], timeout=300)
        finally:
            os.remove(jp)
        if not os.path.exists(out):
            return None
    im = cv2.imread(out, cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[:2] != (h, w) or im.shape[2] < 4:
        return None
    rgb = im[..., 2::-1].astype(np.float32)
    al = im[..., 3].astype(np.float32) / 255.0 * float(opacity)
    return rgb, al


def is_3d(t):
    """A title whose original has a real 3D side (as read from the original by the look check or the
    design): a side deeper than 5% of the letter height. Such titles get Blender's side."""
    st = t.get("style") or {}
    ex = st.get("extrude") or {}
    lh = float(st.get("letter_h") or ((t.get("ref_box") or [0, 0, 0, 60])[3] - (t.get("ref_box") or [0, 0, 0, 60])[1]) * 0.75)
    if ex and lh > 0 and max(abs(ex.get("dx", 0)), abs(ex.get("dy", 0))) * ex.get("steps", 0) >= 0.05 * lh:
        return True
    de = (t.get("design") or {}).get("extrude") or {}
    return bool(de) and np.hypot(float(de.get("dx", 0) or 0), float(de.get("dy", 0.06) or 0)) >= 0.05


def face_shade(mask, bevel_px, light_angle=135.0):
    """Light on bevelled letter faces built in Blender: the face (the letters shrunk by the bevel) with a
    rounded edge bevel_px wide, lit from light_angle (135 = top left), seen from the front. Returns a float
    map (h, w): 0 on the flat face, + where the rounded edge turns to the light, - where it turns away;
    or None when Blender is not available."""
    if not on() or bevel_px < 1:
        return None
    h, w = mask.shape[:2]
    m8 = (mask > 0.5).astype(np.uint8)
    b = int(round(bevel_px))
    er = cv2.erode(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1, 2 * b + 1)))
    cs, _ = cv2.findContours(er, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    loops = []
    for c in cs:
        if cv2.contourArea(c) < 2:
            continue
        a = cv2.approxPolyDP(c, 0.6, True).reshape(-1, 2).astype(np.float64) + 0.5
        loops.append([[round(float(x), 2), round(float(y), 2)] for x, y in a])
    if not loops:
        return None
    an = np.radians(light_angle)
    L = np.array([np.cos(an), np.sin(an), 0.7]); L = (L / np.linalg.norm(L)).tolist()
    job = {"w": int(w), "h": int(h), "loops": loops, "bevel": float(b), "light": L}
    key = hashlib.sha1((json.dumps(job, sort_keys=True) + VERSION + FACE_SCRIPT).encode()).hexdigest()[:20]
    out = os.path.join(_cache(), "f" + key + ".png")
    if not os.path.exists(out):
        fd, jp = tempfile.mkstemp(suffix=".json"); os.close(fd)
        sp = os.path.join(_cache(), "face.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(FACE_SCRIPT)
        job["out"] = out
        vio.save_json(jp, job)
        try:
            run(sp, [jp], timeout=300)
        finally:
            os.remove(jp)
    im = cv2.imread(out, cv2.IMREAD_UNCHANGED)
    if im is None or im.shape[:2] != (h, w) or im.ndim < 3 or im.shape[2] < 4:
        return None
    v = im[..., 0].astype(np.float32) / 255.0
    al = im[..., 3].astype(np.float32) / 255.0
    core = cv2.erode(er, np.ones((5, 5), np.uint8)) > 0
    flat = float(np.median(v[core & (al > 0.99)])) if (core & (al > 0.99)).any() else 0.5   # the flat face
    d = np.where(al > 0.5, (v - flat) / np.maximum(al, 0.5), 0.0)   # the anti-aliased rim stays out
    d *= cv2.erode((al > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8))       # and its last pixel
    return d.astype(np.float32)
