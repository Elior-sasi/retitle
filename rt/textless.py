"""A textless version of the video (the same film without the titles - "textless elements" at the end of a
master, or a clean export): the real background behind every title, so nothing has to be guessed.

prepare(proj): finds, for each frame that has a title, the matching frame of the textless file (any order,
any resolution: small grey thumbnails compared, neighbours kept in step), lines it up with the original
(ECC affine on everything around the title, colours matched per channel) and writes the clean plates to
textless/<gid>/<frame>.png. A card whose textless frames do not match well is left to the normal erase.
plate(proj, gid, f) -> the plate (region crop, BGR) or None. clean.clean_frame takes it when it is there;
design.crops uses it as the real background (exact letters = original minus plate)."""
import os, json
import numpy as np
import cv2
from . import vio

TW, TH = 96, 54                # thumbnail size for matching
MATCH_MAX = 9.0                # mean grey difference (of 255) above which a frame has no textless twin
ALIGN_MAX = 7.0                # what is left around the title after lining up, above which the card is skipped


def _d(proj, *a):
    return os.path.join(proj, "textless", *a)


def path_of(proj):
    p = vio.load_json(os.path.join(proj, "project.json"), {}).get("textless")
    return p if p and os.path.exists(p) else None


def set_path(proj, path):
    """Attach (or with None remove) a textless file; the cards are erased again at the next build."""
    pj = vio.load_json(os.path.join(proj, "project.json"), {})
    if path:
        pj["textless"] = path
    else:
        pj.pop("textless", None)
    vio.save_json(os.path.join(proj, "project.json"), pj)
    import shutil
    shutil.rmtree(_d(proj), ignore_errors=True)
    T = vio.load_json(os.path.join(proj, "titles.json"), {"titles": []})
    for t in T.get("titles", []):
        t.pop("built", None)
    vio.save_json(os.path.join(proj, "titles.json"), T)


def status(proj):
    p = path_of(proj)
    cards = vio.load_json(_d(proj, "cards.json"), {})
    return {"path": p, "name": os.path.basename(p) if p else None,
            "cards": {g: bool(c.get("ok")) for g, c in cards.items()}}


def _thumbs(path, info):
    g = []
    for fr in vio.frames(path, info["width"], info["height"], scale=(TW, TH)):
        g.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    return np.stack(g) if g else np.zeros((0, TH, TW), np.uint8)


def _cached_thumbs(proj, key, path):
    st = os.stat(path)
    tag = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"
    meta = vio.load_json(_d(proj, f"{key}.json"), {})
    npy = _d(proj, f"{key}.npy")
    if meta.get("tag") == tag and os.path.exists(npy):
        return np.load(npy)
    info = vio.probe(path)
    t = _thumbs(path, info)
    os.makedirs(_d(proj), exist_ok=True)
    np.save(npy, t)
    vio.save_json(_d(proj, f"{key}.json"), {"tag": tag})
    return t


def _norm(a):
    a = a.astype(np.float32)
    return a - a.reshape(len(a), -1).mean(1)[:, None, None]


def match(S, T, frames):
    """{f: (g, distance)} - the textless frame g that shows what source frame f shows."""
    if not len(T) or not frames:
        return {}
    Sn, Tn = _norm(S), _norm(T)
    sc = np.stack([cv2.resize(x, (24, 14), interpolation=cv2.INTER_AREA) for x in Sn]).reshape(len(Sn), -1)
    tc = np.stack([cv2.resize(x, (24, 14), interpolation=cv2.INTER_AREA) for x in Tn]).reshape(len(Tn), -1)
    out = {}
    prev = None
    for f in sorted(frames):
        if f >= len(Sn):
            continue
        d = np.abs(tc - sc[f][None]).mean(1)
        cand = list(np.argsort(d)[:6])
        if prev is not None and prev[0] == f - 1 and prev[1] + 1 < len(Tn):
            cand.append(prev[1] + 1)

        def fine(g):
            x = np.abs(Tn[g] - Sn[f]).ravel()
            x.sort()
            return float(x[:int(len(x) * 0.7)].mean())    # the title covers part of the frame: its 30% is left out
        fs = {int(g): fine(int(g)) for g in set(cand)}
        g = min(fs, key=fs.get)
        if prev is not None and prev[0] == f - 1 and (prev[1] + 1) in fs and fs[prev[1] + 1] <= fs[g] * 1.15 + 0.5:
            g = prev[1] + 1                                   # stay in step with the neighbours
        out[f] = (g, fs[g])
        prev = (f, g)
    return out


def _title_zone(lines, reg, shape, proj, gid, f):
    """Where the title can be in the region crop: the boxes, grown, plus SAM 2's letters."""
    Z = np.zeros(shape[:2], np.uint8)
    for t in lines:
        b = t.get("text_box", t["box"]); hh = b[3] - b[1]; m = int(0.8 * hh)
        Z[max(0, b[1] - reg[1] - m):max(0, b[3] - reg[1] + m), max(0, b[0] - reg[0] - m):max(0, b[2] - reg[0] + m)] = 255
    sp = os.path.join(proj, "sam", gid, f"{f:06d}.png")
    if os.path.exists(sp):
        sm = cv2.imread(sp, 0)
        if sm is not None and sm.shape == Z.shape:
            Z |= cv2.dilate(sm, np.ones((31, 31), np.uint8))
    return Z


def _align(src, tl, valid):
    """Affine warp + per-channel gain/offset that bring the textless crop onto the original outside the title."""
    a = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(tl, cv2.COLOR_BGR2GRAY).astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        sc = 0.5
        a2 = cv2.resize(a, None, fx=sc, fy=sc); b2 = cv2.resize(b, None, fx=sc, fy=sc)
        v2 = cv2.resize(valid, (a2.shape[1], a2.shape[0]), interpolation=cv2.INTER_NEAREST)
        _, W2 = cv2.findTransformECC(a2, b2, W.copy(), cv2.MOTION_AFFINE,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), v2, 5)
        W = W2.copy(); W[:, 2] /= sc
        _, W = cv2.findTransformECC(a, b, W, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-6), valid, 5)
    except cv2.error:
        pass
    gains = []
    warped = cv2.warpAffine(tl, W, (src.shape[1], src.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
    v = valid > 0
    for c in range(3):
        x = warped[..., c][v].astype(np.float32); y = src[..., c][v].astype(np.float32)
        if len(x) > 500:
            k, o = np.polyfit(x[::7], y[::7], 1)
            gains.append((float(np.clip(k, 0.7, 1.4)), float(np.clip(o, -40, 40))))
        else:
            gains.append((1.0, 0.0))
    return W, gains


def _apply(tl, W, gains, shape):
    w = cv2.warpAffine(tl, W, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    for c, (k, o) in enumerate(gains):
        w[..., c] = w[..., c] * k + o
    return np.clip(w, 0, 255).astype(np.uint8)


def prepare(proj, only=None, progress=None, log=print):
    """Match, extract and line up the textless plates of every translated card (cards done before are kept)."""
    path = path_of(proj)
    if not path:
        return False
    from .extract import groups
    pj = vio.load_json(os.path.join(proj, "project.json"))
    W0, H0 = pj["info"]["width"], pj["info"]["height"]
    T = vio.load_json(os.path.join(proj, "titles.json"))
    cards = vio.load_json(_d(proj, "cards.json"), {})
    todo = {}
    for gid, lines in groups(T).items():
        act = [t for t in lines if t.get("translate", True) and t.get("cache") and t.get("region")]
        if not act or (only and gid not in only) or gid in cards:
            continue
        todo[gid] = (lines, act)
    if not todo:
        return True
    log("קובץ נקי: מחפש את הפריימים התואמים")
    S = _cached_thumbs(proj, "src_thumbs", pj["video"])
    TT = _cached_thumbs(proj, "tl_thumbs", path)
    frames = set()
    for gid, (lines, act) in todo.items():
        lo, hi = act[0]["cache"]
        frames.update(range(lo, hi + 1))
    mp = match(S, TT, frames)
    old = vio.load_json(_d(proj, "map.json"), {})
    old.update({str(f): [int(g), round(d, 2)] for f, (g, d) in mp.items()})
    vio.save_json(_d(proj, "map.json"), old)
    info_t = vio.probe(path)
    for n_, (gid, (lines, act)) in enumerate(sorted(todo.items())):
        lo, hi = act[0]["cache"]; reg = act[0]["region"]
        fr = [f for f in range(lo, hi + 1) if f in mp and mp[f][1] < MATCH_MAX]
        if len(fr) < 0.8 * (hi - lo + 1):
            cards[gid] = {"ok": False, "why": "no match", "matched": len(fr)}
            vio.save_json(_d(proj, "cards.json"), cards)
            log(f"קובץ נקי: לכרטיס {gid} אין פריימים תואמים - המחיקה הרגילה")
            continue
        want = {}
        for f in fr:
            want.setdefault(mp[f][0], []).append(f)
        gs = sorted(want)
        ranges, a = [], gs[0]
        for i in range(1, len(gs) + 1):
            if i == len(gs) or gs[i] != gs[i - 1] + 1:
                ranges.append((a, gs[i - 1])); a = gs[i] if i < len(gs) else a
        plates = {}
        for g, img in vio.frames_at(path, info_t["width"], info_t["height"], ranges):
            if (img.shape[1], img.shape[0]) != (W0, H0):
                img = cv2.resize(img, (W0, H0), interpolation=cv2.INTER_CUBIC if img.shape[1] < W0 else cv2.INTER_AREA)
            crop = img[reg[1]:reg[3], reg[0]:reg[2]]
            for f in want.get(g, []):
                plates[f] = crop
        ref = act[0].get("ref", fr[len(fr) // 2])
        ref = ref if ref in plates else fr[len(fr) // 2]
        src = cv2.imread(os.path.join(proj, "cache", gid, f"{ref:06d}.png"))
        if src is None or ref not in plates or plates[ref].shape != src.shape:
            cards[gid] = {"ok": False, "why": "no source"}
            vio.save_json(_d(proj, "cards.json"), cards)
            continue
        Z = _title_zone(lines, reg, src.shape, proj, gid, ref)
        valid = (255 - Z).astype(np.uint8)
        Wm, gains = _align(src, plates[ref], valid)
        test = _apply(plates[ref], Wm, gains, src.shape)
        err = float(np.median(np.abs(test.astype(np.int16) - src.astype(np.int16)).max(2)[valid > 0])) if (valid > 0).any() else 99
        if err > ALIGN_MAX:
            cards[gid] = {"ok": False, "why": "align", "err": round(err, 2)}
            vio.save_json(_d(proj, "cards.json"), cards)
            log(f"קובץ נקי: הכרטיס {gid} לא מתיישר עם המקור (הפרש {err:.1f}) - המחיקה הרגילה")
            continue
        d = _d(proj, gid); os.makedirs(d, exist_ok=True)
        for f, pl in plates.items():
            cv2.imwrite(os.path.join(d, f"{f:06d}.png"), _apply(pl, Wm, gains, src.shape), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cards[gid] = {"ok": True, "err": round(err, 2), "frames": len(plates)}
        vio.save_json(_d(proj, "cards.json"), cards)
        log(f"קובץ נקי: כרטיס {gid} - {len(plates)} פריימים, הפרש {err:.1f}")
        if progress:
            progress((n_ + 1) / len(todo))
    return True


def plate(proj, gid, f, shape=None):
    p = _d(proj, gid, f"{f:06d}.png")
    if not os.path.exists(p):
        return None
    im = cv2.imread(p)
    if im is None or (shape is not None and im.shape[:2] != tuple(shape[:2])):
        return None
    return im


def erase(img, tl, M0, zone):
    """The original with its title replaced by the textless plate: where they differ inside the title zone
    (letters, side, glow, shadow), feathered. Returns (out, mask 0/255)."""
    d = np.abs(img.astype(np.int16) - tl.astype(np.int16)).max(2).astype(np.uint8)
    d = cv2.GaussianBlur(d, (3, 3), 0)
    M = ((d > 14) & (zone > 0)).astype(np.uint8)
    M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    M = cv2.morphologyEx(M, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    M = cv2.dilate(M | ((M0 > 0) & (zone > 0)).astype(np.uint8), np.ones((5, 5), np.uint8))
    a = cv2.GaussianBlur(M.astype(np.float32), (0, 0), 1.5)[..., None]
    a = np.maximum(a, M[..., None].astype(np.float32))
    out = (img.astype(np.float32) * (1 - a) + tl.astype(np.float32) * a).astype(np.uint8)
    return out, M * 255
