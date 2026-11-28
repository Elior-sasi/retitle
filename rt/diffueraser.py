"""DiffuEraser (github.com/lixiaowen-xw/DiffuEraser, Apache 2.0) as the strongest erase for hard cards: a
diffusion model (Stable Diffusion 1.5 + BrushNet + a motion module) that takes ProPainter's result as its
starting point and paints the parts ProPainter could only smear - big holes over textured, moving backgrounds.

Heavy: its own Python (PyTorch 2.3.1, diffusers 0.29.2 - the versions it was written for) in
%LOCALAPPDATA%/Retitle/diffueraser, about 7 GB with the models. Installed only from the preferences.
On a small graphics card (6 GB) the model parts wait in RAM and come to the card one at a time, and the card is
erased at a smaller size; when it still does not fit, the card falls back to ProPainter by itself.
Like ProPainter, only the masked pixels are taken from the result."""
import os, sys, json, glob, shutil, subprocess, threading, zipfile
import numpy as np
import cv2
from . import vio, propaint

COMMIT = "8e6f279ac7531e27ad1849c6f8dab5372a8597e7"
CODE_ZIP = f"https://github.com/lixiaowen-xw/DiffuEraser/archive/{COMMIT}.zip"
HF = "https://huggingface.co/{}/resolve/main/{}"
FILES = [   # (repo, file in the repo, where under weights/)
    ("lixiaowen/diffuEraser", "brushnet/config.json", "diffuEraser/brushnet/config.json"),
    ("lixiaowen/diffuEraser", "brushnet/diffusion_pytorch_model.safetensors", "diffuEraser/brushnet/diffusion_pytorch_model.safetensors"),
    ("lixiaowen/diffuEraser", "unet_main/config.json", "diffuEraser/unet_main/config.json"),
    ("lixiaowen/diffuEraser", "unet_main/diffusion_pytorch_model.safetensors", "diffuEraser/unet_main/diffusion_pytorch_model.safetensors"),
    ("stabilityai/sd-vae-ft-mse", "config.json", "sd-vae-ft-mse/config.json"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.safetensors", "sd-vae-ft-mse/diffusion_pytorch_model.safetensors"),
    ("wangfuyun/PCM_Weights", "sd15/pcm_sd15_smallcfg_2step_converted.safetensors", "PCM_Weights/sd15/pcm_sd15_smallcfg_2step_converted.safetensors"),
] + [("stable-diffusion-v1-5/stable-diffusion-v1-5", f, "stable-diffusion-v1-5/" + f) for f in (
    "model_index.json", "scheduler/scheduler_config.json", "tokenizer/merges.txt", "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json", "tokenizer/vocab.json", "text_encoder/config.json", "text_encoder/model.safetensors",
    "feature_extractor/preprocessor_config.json")]
PKGS = ["diffusers==0.29.2", "accelerate==0.25.0", "transformers==4.41.1", "huggingface_hub==0.23.4", "peft==0.13.2",
        "einops==0.8.0", "imageio==2.34.1", "imageio-ffmpeg", "numpy==1.26.4", "Pillow==10.4.0", "scipy==1.13.1",
        "opencv-python-headless==4.9.0.80", "av==14.0.1", "matplotlib", "tqdm", "safetensors", "requests"]
STATE = {"state": "idle", "progress": None, "what": "", "error": ""}
_T = [None]

RUNNER = r'''
import sys, os, json, gc
job = json.load(open(sys.argv[1], encoding="utf-8"))
os.chdir(job["code"]); sys.path.insert(0, job["code"])
import torch
import diffueraser.pipeline_diffueraser as P
_fp = P.StableDiffusionDiffuEraserPipeline.from_pretrained.__func__
def _nosafety(cls, *a, **k):                       # the safety checker is not downloaded (1.2 GB, not needed)
    k.setdefault("safety_checker", None); k.setdefault("feature_extractor", None)
    k.setdefault("requires_safety_checker", False)
    return _fp(cls, *a, **k)
P.StableDiffusionDiffuEraserPipeline.from_pretrained = classmethod(_nosafety)
from diffueraser.diffueraser import DiffuEraser
from propainter.inference import Propainter, get_device
dev = get_device()
print("PROG 0.05", flush=True)
de = DiffuEraser(dev, "weights/stable-diffusion-v1-5", "weights/sd-vae-ft-mse", "weights/diffuEraser", ckpt="2-Step")
if job.get("offload") and torch.cuda.is_available():
    de.pipeline.enable_model_cpu_offload()         # small card: the parts come to the card one at a time
    torch.cuda.empty_cache()
pp = Propainter(job["pp_weights"], device=dev)
print("PROG 0.15", flush=True)
pri = os.path.join(job["out"], "priori.mp4")
pp.forward(job["video"], job["mask"], pri, resize_ratio=job["ratio"], video_length=job["seconds"],
           ref_stride=10, neighbor_length=10, subvideo_length=job["sub"], mask_dilation=job["dilate"])
gc.collect(); torch.cuda.empty_cache()
print("PROG 0.45", flush=True)
res = os.path.join(job["out"], "result.mp4")
de.forward(job["video"], job["mask"], pri, res, max_img_size=job["max_side"], video_length=job["seconds"],
           mask_dilation_iter=job["dilate"], guidance_scale=None)
print("PROG 1.0", flush=True)
print("RESULT " + json.dumps({"out": res, "device": str(dev)}), flush=True)
'''


def home():
    return os.path.join(os.path.dirname(propaint.home()), "diffueraser")


def _py():
    h = home()
    return os.path.join(h, "venv", "Scripts", "python.exe") if os.name == "nt" else os.path.join(h, "venv", "bin", "python")


def code_dir():
    return os.path.join(home(), "DiffuEraser-" + COMMIT)


def ready():
    return propaint.ready() and os.path.exists(_py()) and os.path.exists(os.path.join(code_dir(), "run_diffueraser.py")) and \
        all(os.path.exists(os.path.join(code_dir(), "weights", d)) for _, _, d in FILES) and \
        os.path.exists(os.path.join(home(), "ok"))


def _uv():
    h = propaint.home()
    return shutil.which("uv") or os.path.join(h, "uv.exe" if os.name == "nt" else "uv")


def install():
    """Blocking, safe to run again (finished parts are kept). ProPainter's engine must be set up first
    (its uv and its ProPainter weights are reused)."""
    if not propaint.ready():
        raise RuntimeError("קודם מתקינים את ProPainter")
    h = home(); os.makedirs(h, exist_ok=True)
    STATE.update(state="installing", progress=0.0, error="")
    S = propaint.STATE
    saved = dict(S)

    def run(cmd, part, what):                     # propaint's helpers report into its STATE; mirror them here
        STATE["what"] = what
        propaint._run(cmd, None, what)
        STATE["progress"] = part[1]
    try:
        uv = _uv()
        if not os.path.exists(_py()):
            run([uv, "venv", "--python", "3.11", os.path.join(h, "venv")], (0, 0.03), "מתקין Python ל-DiffuEraser")
        idx = "https://download.pytorch.org/whl/cu121" if propaint.gpu() else "https://download.pytorch.org/whl/cpu"
        run([uv, "pip", "install", "--python", _py(), "torch==2.3.1", "torchvision==0.18.1", "--index-url", idx],
            (0.03, 0.35), "מוריד את PyTorch ל-DiffuEraser")
        run([uv, "pip", "install", "--python", _py()] + PKGS, (0.35, 0.42), "מתקין ספריות ל-DiffuEraser")
        if not os.path.exists(os.path.join(code_dir(), "run_diffueraser.py")):
            STATE["what"] = "מוריד את DiffuEraser"
            z = os.path.join(h, "code.zip"); propaint._get(CODE_ZIP, z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(h)
            os.remove(z)
        w = os.path.join(code_dir(), "weights")
        for i, (repo, f, d) in enumerate(FILES):
            dst = os.path.join(w, d)
            if os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            STATE["what"] = f"מוריד את המודלים של DiffuEraser ({i + 1}/{len(FILES)})"
            propaint._get(HF.format(repo, f), dst)
            STATE["progress"] = 0.42 + 0.58 * (i + 1) / len(FILES)
        with open(os.path.join(code_dir(), "rt_run.py"), "w", encoding="utf-8") as fh:
            fh.write(RUNNER)
        open(os.path.join(h, "ok"), "w").close()
        STATE.update(state="ready", progress=1.0, what="")
    except Exception as e:
        STATE.update(state="error", error=str(e)[:300], what="")
        raise
    finally:
        S.update({k: saved[k] for k in ("state", "progress", "what") if k in saved})


def install_async():
    if _T[0] and _T[0].is_alive():
        return
    _T[0] = threading.Thread(target=lambda: propaint._safe(install), daemon=True)
    _T[0].start()


def status():
    if ready() and STATE["state"] != "installing":
        STATE.update(state="ready")
    return dict(STATE, ready=ready(), base=propaint.ready(), gpu=propaint.gpu(),
                vram=round(propaint.vram_gb(), 1) if propaint.gpu() else 0)


def _budget(vram):
    """Pixels per frame the card can take (the README: 12 GB at 640x360, 20 GB at 960x540 on a big card)."""
    if vram >= 20:
        return 0.5e6
    if vram >= 12:
        return 0.23e6
    if vram >= 8:
        return 0.15e6
    return 0.09e6                                  # 6 GB with the parts offloaded to RAM


def card(proj, gid, log=print, progress=None):
    """Refill card gid's hole with DiffuEraser over the cleaned frames (masks clean/<gid>/m<frame>.png)."""
    if not ready():
        raise RuntimeError("DiffuEraser עוד לא מותקן - מתקינים אותו בהעדפות")
    if not propaint.gpu():
        raise RuntimeError("DiffuEraser צריך כרטיס מסך של NVIDIA")
    d = os.path.join(proj, "clean", gid)
    fs = sorted(int(os.path.basename(p)[1:7]) for p in glob.glob(os.path.join(d, "m*.png")))
    if not fs:
        raise RuntimeError("קודם צריך לבנות את הכרטיס")
    work = os.path.join(proj, "diffueraser", gid)
    shutil.rmtree(work, ignore_errors=True); os.makedirs(work)
    first = cv2.imread(os.path.join(proj, "cache", gid, f"{fs[0]:06d}.png"))
    h, w = first.shape[:2]
    up = max(1.0, 256.0 / max(w, h))               # DiffuEraser takes nothing under 256 px
    W, H = int(w * up) // 2 * 2, int(h * up) // 2 * 2
    fps = 24.0
    seq = list(fs)
    while len(seq) < 24:                            # and no fewer than 22 frames: go back and forth
        seq += seq[::-1][1:] or seq
    seq = seq[:max(24, len(fs))]
    vid, msk = os.path.join(work, "video.mp4"), os.path.join(work, "mask.mp4")
    # nearly lossless inputs: what ProPainter / DiffuEraser read is what they fill from
    ff = vio.FFMPEG
    enc = lambda out, gray: subprocess.Popen(
        [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray" if gray else "bgr24", "-s", f"{W}x{H}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "0" if gray else "4", "-pix_fmt", "yuv420p", out],
        stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    pv, pm = enc(vid, False), enc(msk, True)
    for f in seq:
        im = cv2.imread(os.path.join(proj, "cache", gid, f"{f:06d}.png"))
        m = cv2.imread(os.path.join(d, f"m{f:06d}.png"), 0)
        if im is None:
            im = np.zeros((h, w, 3), np.uint8)
        if m is None:
            m = np.zeros((h, w), np.uint8)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
        m = cv2.resize(((m > 0) * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        pv.stdin.write(im.tobytes()); pm.stdin.write(m.tobytes())
    for p in (pv, pm):
        p.stdin.close(); p.wait()
    vram = propaint.vram_gb()
    r = min(1.0, (_budget(vram) / float(W * H)) ** 0.5)
    max_side = int(np.clip(max(W, H) * r, 256, 1920))
    log(f"DiffuEraser על {len(fs)} פריימים (כרטיס מסך {vram:.0f}GB, עד {max_side} פיקסלים)")
    with open(os.path.join(code_dir(), "rt_run.py"), "w", encoding="utf-8") as fh:
        fh.write(RUNNER)
    for attempt in range(2):
        job = {"code": code_dir(), "pp_weights": os.path.join(propaint.code_dir(), "weights"),
               "video": vid, "mask": msk, "out": work, "seconds": (len(seq) + 0.5) / fps, "ratio": round(r, 3),
               "sub": 50 if vram >= 12 else 24, "dilate": 4, "max_side": max_side, "offload": vram < 12}
        jp = os.path.join(work, "job.json"); vio.save_json(jp, job)
        pr = subprocess.Popen([_py(), os.path.join(code_dir(), "rt_run.py"), jp], cwd=code_dir(), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        tail, res = [], None
        for line in pr.stdout:
            if line.startswith("PROG ") and progress:
                try:
                    progress(min(0.95, float(line[5:])))
                except ValueError:
                    pass
            elif line.startswith("RESULT "):
                res = json.loads(line[7:])
            else:
                tail = (tail + [line])[-20:]
        pr.wait()
        if res:
            break
        msg = "".join(tail)
        if "out of memory" in msg.lower() and attempt == 0 and max_side > 256:
            max_side = max(256, int(max_side * 0.7)); r *= 0.7
            log("DiffuEraser: חסר זיכרון בכרטיס המסך - מנסה שוב בגודל קטן יותר")
            continue
        raise RuntimeError("DiffuEraser נכשל: " + msg[-300:])
    cap = cv2.VideoCapture(res["out"])
    outs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        outs.append(fr)
    cap.release()
    if len(outs) < len(fs) * 0.9:
        raise RuntimeError("DiffuEraser לא החזיר את כל הפריימים")
    for i, f in enumerate(fs):
        o = cv2.resize(outs[min(i, len(outs) - 1)], (w, h), interpolation=cv2.INTER_AREA if outs[0].shape[1] > w else cv2.INTER_CUBIC)
        cur = cv2.imread(os.path.join(d, f"{f:06d}.png"))
        m = cv2.imread(os.path.join(d, f"m{f:06d}.png"), 0)
        if cur is None or m is None:
            continue
        a = cv2.GaussianBlur((cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0).astype(np.float32), (0, 0), 1.5)[..., None]
        cv2.imwrite(os.path.join(d, f"{f:06d}.png"), (cur.astype(np.float32) * (1 - a) + o.astype(np.float32) * a).astype(np.uint8))
    shutil.rmtree(work, ignore_errors=True)
    st = vio.load_json(os.path.join(proj, "clean_stats.json"), {})
    st.setdefault(gid, {})["engine"] = "diffueraser"
    vio.save_json(os.path.join(proj, "clean_stats.json"), st)
    return len(fs)


def strong(proj, gid, log=print, progress=None, use=True):
    """The strong erase of a hard card: DiffuEraser when it is installed (and allowed), else - or when it
    fails - ProPainter."""
    if use and ready() and propaint.gpu() and not os.environ.get("RT_NO_DIFFUERASER"):
        try:
            return card(proj, gid, log=log, progress=progress)
        except Exception as e:
            log(f"DiffuEraser על {gid} לא הצליח ({str(e)[:160]}) - עובר ל-ProPainter")
    return propaint.card(proj, gid, log=log, progress=progress)
