"""What the original letters look like, measured on the source crop, so the Hebrew can copy it with no
spec from anyone: corner roundness, outline roughness (carved / chunky letters), each letter's tilt, size
and baseline wobble, a light of another colour on the faces' bottom edge (sunset from below), the 3D side's
depth and surface, a glow around the letters, and each line's height.

All sizes are fractions of the original's letter height, so the Hebrew gets them at its own size.
measure(source, fill_colours, band) -> dict (cached on the source dict). band = (y0, y1) limits it to one
line of the original (per-line designs). Every value is None when the original does not show it clearly:
a plain font measures as plain, and nothing is added."""
import numpy as np
import cv2


def _lab(bgr):
    return cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2LAB).astype(np.float32)


def letter_height(mask):
    """Median height of the letters (components of a fair size) in pixels."""
    m = (mask > 0).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return 0.0
    a = st[1:, 4]
    big = st[1:][a >= 0.15 * a.max()]
    return float(np.median(big[:, 3])) if len(big) else 0.0


# ------------------------------------------------------------------ contour shape
def _contours(mask, smooth=1.2):
    m = (mask > 0).astype(np.float32)
    if smooth > 0:
        m = cv2.GaussianBlur(m, (0, 0), smooth)
    cs, _ = cv2.findContours((m > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return [c[:, 0, :].astype(np.float32) for c in cs if len(c) >= 40]


def _resample(c, step=1.0):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T))]
    L = d[-1]
    if L < 20:
        return None
    s = np.arange(0, L, step)
    x = np.interp(s, d, np.r_[c[:, 0], c[0, 0]]); y = np.interp(s, d, np.r_[c[:, 1], c[0, 1]])
    return np.stack([x, y], 1)


def _gsmooth(v, sig):
    """Gaussian along a closed contour (wraps around)."""
    if sig <= 0:
        return v
    r = int(3 * sig) + 1
    if 2 * r + 1 > len(v):
        r = max(1, (len(v) - 1) // 2); sig = min(sig, r / 3.0)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sig) ** 2); k /= k.sum()
    pad = np.concatenate([v[-r:], v, v[:r]])
    if v.ndim == 1:
        return np.convolve(pad, k, "valid")
    return np.stack([np.convolve(pad[:, i], k, "valid") for i in range(v.shape[1])], 1)


def corner_radius(mask, h):
    """Median radius of the letters' corners in px (0 = sharp). A corner = a turn of 50+ degrees within
    0.25 h; its radius = the turn's arc length / the turn."""
    rs = []
    for c in _contours(mask):
        p = _resample(c)
        if p is None or len(p) < 30:
            continue
        p = _gsmooth(p, 1.0)
        d = np.roll(p, -2, 0) - np.roll(p, 2, 0)
        th = np.arctan2(d[:, 1], d[:, 0])
        k = np.angle(np.exp(1j * (np.roll(th, -1) - th)))                          # turn per px (closed contour)
        w = max(3, int(0.09 * h))                      # one corner, not both ends of a thin stroke
        tot = np.array([np.take(k, np.arange(j - w, j + w + 1), mode="wrap").sum() for j in range(len(k))]) \
            if len(k) < 3 * w else np.convolve(np.r_[k[-w:], k, k[:w]], np.ones(2 * w + 1), "valid")      # turn within +-w
        ak = np.abs(_gsmooth(k, 0.8))
        i = 0
        n = len(k)
        used = np.zeros(n, bool)
        for j in np.argsort(-ak):
            if used[j] or ak[j] < 0.02:
                continue
            T = abs(tot[j])
            if T < np.radians(50):
                continue
            # arc length that holds the middle 80% of this corner's turn
            seg = np.take(k, np.arange(j - w, j + w + 1), mode="wrap")
            sg = np.sign(tot[j]); seg = np.clip(seg * sg, 0, None)
            cs_ = np.cumsum(seg); tt = cs_[-1]
            if tt <= 0:
                continue
            a = np.searchsorted(cs_, 0.1 * tt); b = np.searchsorted(cs_, 0.9 * tt)
            rr = max(0.5, (b - a)) / (0.8 * tt)
            if rr < 0.22 * h:                          # a corner, not the bowl of an O, S or G
                rs.append(rr)
            used[max(0, j - w):j + w + 1] = True
            i += 1
            if i > 60:
                break
    return float(np.median(rs)) if len(rs) >= 4 else None


def roughness(mask, h):
    """How far the outline wanders from a smooth version of itself (chunky, carved, hand-cut letters), in px:
    median distance to the outline smoothed over 0.12 h, corners left out."""
    ds = []
    for c in _contours(mask, smooth=1.5):
        p = _resample(c)
        if p is None or len(p) < 60:
            continue
        sm = _gsmooth(p, max(3.0, 0.12 * h))
        dv = np.hypot(*(p - sm).T)
        d = np.roll(p, -3, 0) - np.roll(p, 3, 0)
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        turn = np.abs(np.r_[th[6:], th[:6] + (th[-1] - th[0])] - th) if len(th) > 12 else np.zeros(len(th))
        keep = turn < np.radians(35)                                  # not at the corners
        ds.extend(dv[keep].tolist())
    return float(np.median(ds)) if len(ds) > 100 else None


def letter_wobble(mask, h):
    """Each letter's tilt, size and baseline against its neighbours in its own line: {"rot" deg, "scale",
    "dy" (of h)} as spreads (std), or None for a set font. Tilt only from letters with a flat top and
    bottom (I, N, E, H...), where it can be read."""
    m = (mask > 0).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 4:
        return None
    a = st[1:, 4]
    ids = [i + 1 for i in np.nonzero(a >= 0.2 * np.median(a[a >= 0.2 * a.max()]))[0]]
    if len(ids) < 3:
        return None
    # letters into lines by their middles
    ids.sort(key=lambda i: cen[i][1])
    groups_, cur = [], [ids[0]]
    for i in ids[1:]:
        if abs(cen[i][1] - np.mean([cen[j][1] for j in cur])) < 0.5 * h:
            cur.append(i)
        else:
            groups_.append(cur); cur = [i]
    groups_.append(cur)
    rots, sc, dys = [], [], []
    for g in groups_:
        if len(g) < 3:
            continue
        hs = np.array([st[i, 3] for i in g], np.float32)
        xs = np.array([st[i, 0] + st[i, 2] / 2 for i in g], np.float32)
        bots = np.array([st[i, 1] + st[i, 3] for i in g], np.float32)
        bots = bots - np.polyval(np.polyfit(xs, bots, 1), xs)           # a sloping line as a whole is fine
        sc.extend((hs / np.median(hs)).tolist()); dys.extend((bots / max(1.0, h)).tolist())
        for i in g:
            x, y, w, hh = st[i, :4]
            sub = (lab[y:y + hh, x:x + w] == i)
            cols = np.nonzero(sub.any(0))[0]
            if len(cols) < 6:
                continue
            cols = cols[int(len(cols) * 0.1):int(len(cols) * 0.9) + 1]
            top = np.array([np.argmax(sub[:, c]) for c in cols], np.float32)
            bot = np.array([hh - 1 - np.argmax(sub[::-1, c]) for c in cols], np.float32)
            fits = [np.polyfit(cols, v, 1) for v in (top, bot)]
            res = [float(np.std(v - np.polyval(f, cols))) for v, f in zip((top, bot), fits)]
            if max(res) < 0.04 * h:
                rots.append(np.degrees(np.arctan((fits[0][0] + fits[1][0]) / 2)))
    if len(sc) < 3:
        return None
    mad = lambda v: float(1.4826 * np.median(np.abs(np.array(v) - np.median(v))))   # a stray blob is not a wobble
    r = {"rot": mad(rots) if len(rots) >= 3 else 0.0, "scale": mad(sc), "dy": mad(dys)}
    return r if (r["rot"] > 1.5 or r["scale"] > 0.05 or r["dy"] > 0.025) else None


# ------------------------------------------------------------------ light and depth
def _run_below(F, K):
    """For each face pixel: how many face pixels follow it downwards (0 = on the bottom edge), up to K."""
    D = np.full(F.shape, K, np.int16)
    run = F.copy()
    for k in range(K):
        below = np.zeros_like(F); below[:-1] = run[1:]
        edge = F & ~below & (D == K)
        D[edge] = k
        run = run & below
        if not run.any():
            break
    D[~F] = -1
    return D


def bottom_rim(src, face, h):
    """A light of another colour along the faces' bottom edge (sunset from below, a hot rim):
    {"color": rgb, "width": px, "strength": 0..1} or None."""
    F = face > 0
    if F.sum() < 400 or h < 8:
        return None
    K = max(4, int(0.35 * h))
    D = _run_below(F, K)
    lab = _lab(src)
    core = lab[(D > 0.3 * h) & F]
    if len(core) < 50:
        core = lab[(D >= K - 1) & F]
    if len(core) < 50:
        return None
    c0 = np.median(core, 0)
    nb = max(4, int(0.2 * h))
    prof = []
    for k in range(nb):
        px = lab[D == k]
        prof.append(np.median(px, 0) if len(px) > 20 else None)
    if prof[0] is None or prof[1] is None:
        return None
    dist = [np.linalg.norm(p - c0) if p is not None else 0.0 for p in prof]
    d0 = max(dist[0], dist[1])
    if d0 < 14:
        return None
    w = next((k for k in range(1, nb) if dist[k] < 0.5 * d0), nb)
    rim = np.median(lab[(D >= 0) & (D < max(1, w))], 0)
    if np.linalg.norm(rim[1:] - c0[1:]) < 8:                 # only lighter/darker, same hue: the face's own shading
        return None
    rgb = cv2.cvtColor(np.uint8([[rim]]), cv2.COLOR_LAB2RGB)[0, 0]
    return {"color": [int(v) for v in rgb], "width": float(max(1, w)), "strength": float(np.clip(d0 / 45, 0.3, 1.0))}


def junction_light(src, face, side, h):
    """A light line where the face meets the side (the sunset catching the edge): the side's first pixels
    under a face differ in hue from the rest of the side. {"color", "width" px} or None."""
    if side is None or h < 8:
        return None
    F = face > 0; S = side > 0
    H, W = F.shape
    lab = _lab(src)
    top, deep, wid = [], [], []
    for x in range(0, W, 2):
        cf = F[:, x]; cs = S[:, x]
        for y in np.nonzero(cf[:-1] & ~cf[1:])[0]:
            g = 1
            while g <= 3 and y + g < H and not cs[y + g]:
                g += 1
            k = 0
            while y + g + k < H and cs[y + g + k]:
                k += 1
            if k < 6:
                continue
            col = lab[y + g:y + g + k, x]
            top.append(col[:max(2, k // 5)].mean(0)); deep.append(np.median(col[k // 3:], 0))
            # where along the run the colour comes back to the deep side's
            dd = np.linalg.norm(col - np.median(col[k // 3:], 0), axis=1)
            wid.append(next((i for i in range(1, k) if dd[i] < 0.5 * dd[0]), k // 3) if dd[0] > 10 else 0)
    if len(top) < 20:
        return None
    t = np.median(np.array(top), 0); d = np.median(np.array(deep), 0)
    if np.linalg.norm(t[1:] - d[1:]) < 12:
        return None
    rgb = cv2.cvtColor(np.uint8([[np.clip(t, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]
    return {"color": [int(v) for v in rgb], "width": float(max(1.0, np.median([w for w in wid if w > 0] or [2])))}


def side_colours(src, side):
    """The side's near and far colours (top and bottom thirds of its runs), RGB."""
    if side is None:
        return None
    ys, xs = np.nonzero(side)
    if len(ys) < 100:
        return None
    lab = _lab(src)
    y0, y1 = np.percentile(ys, 15), np.percentile(ys, 85)
    near = np.median(lab[side > 0][ys < y0 + (y1 - y0) / 3], 0) if (ys < y0 + (y1 - y0) / 3).sum() > 20 else None
    far = np.median(lab[side > 0][ys > y1 - (y1 - y0) / 3], 0) if (ys > y1 - (y1 - y0) / 3).sum() > 20 else None
    if near is None or far is None:
        return None
    f = lambda c: [int(v) for v in cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]]
    return f(near), f(far)


def side_mask(src, clean, letters, face, exclude=None, h=None):
    """The original's 3D side (or thick outline): letter pixels that are not face and touch it, within half a
    letter of the face, and not of the colours in `exclude` (another line's look: lava under snow)."""
    if face is None:
        return None
    L = letters > 0
    if h:
        r = int(0.5 * h) | 1
        L = L & (cv2.dilate(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0)
    if exclude:
        from . import texfill
        ex = texfill.source_face(src, letters, exclude)
        if ex is not None:
            he = letter_height(ex)                     # the other line's letters with their crust and side
            r = max(5, int(0.35 * he)) | 1
            L = L & ~(cv2.dilate(ex, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) > 0)
    F = cv2.dilate(face, np.ones((3, 3), np.uint8)) > 0
    S = (L & ~F).astype(np.uint8)
    if S.sum() < 200:
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(S)
    near = cv2.dilate(face, np.ones((7, 7), np.uint8)) > 0
    keep = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, 4] >= 30 and near[lab == i].any():
            keep[i] = True
    S = keep[lab]
    if h and S.sum() >= 200:
        # one material: the side's own colours (near the face), not a crust or a line of another look below it
        dist = cv2.distanceTransform((1 - (face > 0)).astype(np.uint8), cv2.DIST_L2, 5)
        near = S & (dist < 0.08 * h)
        if near.sum() > 50:
            lab_ = _lab(src)
            c0 = np.median(lab_[near], 0)
            dab = np.linalg.norm(lab_[..., 1:] - c0[1:], axis=-1)
            S = S & ((dab < 30) | near)
    return S.astype(np.uint8) if S.sum() >= 200 else None


def side_depth(face, side, h):
    """How deep the side goes below the faces, in px (median run of side pixels right under a face)."""
    if side is None:
        return None
    F = face > 0; S = side > 0
    H, W = F.shape
    runs = []
    for x in range(0, W, 2):
        col_f = F[:, x]; col_s = S[:, x]
        ys = np.nonzero(col_f[:-1] & ~col_f[1:])[0]                # face bottom edges in this column
        for y in ys:
            g = 1
            while g <= 3 and y + g < H and not col_s[y + g]:
                g += 1                                       # a pixel or two between face and side
            k = 0
            while y + g + k < H and col_s[y + g + k]:
                k += 1
            if k > 0:
                runs.append(k + g - 1)
    return float(np.median(runs)) if len(runs) > 20 else None


def glow(src, clean, letters, h):
    """Light spilling around the letters (lava, neon, a hot word): {"color", "size" px, "opacity"} or None.
    Needs a real clean background (clean pass or textless file)."""
    if clean is None or h < 8:
        return None
    L = (letters > 0).astype(np.uint8)
    if L.sum() < 200:
        return None
    s = src.astype(np.float32); c = clean.astype(np.float32)
    dlum = (s - c) @ np.array([0.114, 0.587, 0.299], np.float32)           # BGR
    dist = cv2.distanceTransform((1 - cv2.dilate(L, np.ones((5, 5), np.uint8))).astype(np.uint8), cv2.DIST_L2, 5)
    rings = []
    step = max(1.0, 0.04 * h)
    for i in range(8):
        sel = (dist > i * step) & (dist <= (i + 1) * step)
        if sel.sum() < 50:
            rings.append(0.0); continue
        rings.append(float(np.median(dlum[sel])))
    if rings[0] < 10 or rings[0] < 2.5 * max(1.0, abs(rings[-1])):
        return None
    size = next((i for i in range(1, 8) if rings[i] < rings[0] / np.e), 8) * step
    sel = (dist > 0) & (dist <= step)
    diff = (s - c)[sel]
    pos = diff[diff.sum(1) > 0]
    if len(pos) < 30:
        return None
    col = np.clip(c[sel][diff.sum(1) > 0].mean(0) + pos.mean(0) * 2.2, 0, 255)[::-1]      # RGB
    return {"color": [int(v) for v in col], "size": float(size), "opacity": float(np.clip(rings[0] / 60, 0.2, 0.9))}


def rows(mask, n):
    """The original's letter lines top to bottom as (y0, y1), when it splits into exactly n of them."""
    if n < 2:
        return None
    pr = (mask > 0).sum(1).astype(np.float32)
    if pr.max() <= 0:
        return None
    ps = cv2.GaussianBlur(pr[:, None], (1, 0), max(1.0, len(pr) * 0.01))[:, 0]
    on = ps > 0.08 * ps.max()
    ys = np.nonzero(on)[0]
    if len(ys) < 2 * n:
        return None
    y0, y1 = ys.min(), ys.max()
    # cut at the n-1 deepest valleys between the first and last letter row
    inner = ps[y0:y1 + 1]
    mins = [i for i in range(2, len(inner) - 2) if inner[i] <= inner[i - 1] and inner[i] <= inner[i + 1]]
    if len(mins) < n - 1:
        return None
    mins = sorted(sorted(mins, key=lambda i: inner[i])[:n - 1])
    if any(inner[i] > 0.6 * ps.max() for i in mins):
        return None
    cuts = [y0] + [y0 + i for i in mins] + [y1 + 1]
    out = [(cuts[i], cuts[i + 1]) for i in range(n)]
    return out if all(b - a > 6 for a, b in out) else None


# ------------------------------------------------------------------ all of it
def side_guide(face, side, depth_px):
    """0 where the side meets the face .. 1 at its far end (the source side's depth guide)."""
    d = cv2.distanceTransform((1 - (face > 0)).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(d / max(2.0, depth_px), 0, 1) * (side > 0)


def measure(source, fill_colours=None, band=None, exclude=None, h_hint=None):
    """Everything above for one source (crops() dict), optionally only rows band=(y0, y1)."""
    key = ("_look", tuple(tuple(c) for c in (fill_colours or [])), tuple(band) if band else None,
           tuple(tuple(c) for c in (exclude or [])), h_hint)
    cache = source.setdefault("_looks", {})
    if key in cache:
        return cache[key]
    out = {}
    try:
        src, L = source["src"], source.get("letters")
        if L is None:
            cache[key] = out
            return out
        L = L.copy()
        if band:
            keep = np.zeros(L.shape, bool); keep[max(0, band[0]):band[1]] = True
            L = (L.astype(bool) & keep).astype(np.uint8)
        from . import texfill
        face = texfill.source_face(src, L, fill_colours)
        if face is None:
            cache[key] = out
            return out
        h = letter_height(face)
        h_ok = True
        if h_hint and not (0.6 * h_hint <= h <= 1.25 * h_hint):
            h = float(h_hint)                          # letters run into each other: the title box knows better
        elif not h_hint:
            boxes_h = [sl["h"] for sl in source.get("src_lines") or [] if sl.get("h")]
            if boxes_h and not (0.5 * min(boxes_h) <= h <= 1.25 * max(boxes_h)):
                h_ok = False                           # letters merged with the picture: no size to measure by
        out["h"] = h if h_ok else None
        if not h_ok:
            side = side_mask(src, source.get("clean"), L, face, exclude=exclude, h=None)
            out["side"] = side
            out["face"] = face
        if h_ok and h >= 12:
            r = corner_radius(face, h)
            out["round"] = (r / h) if r is not None else None
            g = roughness(face, h)
            out["rough"] = (g / h) if g is not None else None
            out["wobble"] = letter_wobble(face, h)
            rim = bottom_rim(src, face, h)
            if rim:
                rim["width"] /= h
            out["rim"] = rim
            side = side_mask(src, source.get("clean"), L, face, exclude=exclude, h=h)
            out["side"] = side
            if side is not None:
                ab = _lab(src)[side > 0][:, 1:]
                out["side_mixed"] = bool(ab.std(0).max() > 20)
            dep = side_depth(face, side, h)
            out["depth"] = (dep / h) if dep else None
            out["side_guide"] = side_guide(face, side, dep) if (side is not None and dep) else None
            jl = junction_light(src, face, side, h)
            if jl:
                jl["width"] /= h
            out["junction"] = jl
            if source.get("real_clean"):
                rr = int(0.5 * h) | 1
                Lg = (L > 0) & (cv2.dilate(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rr, rr))) > 0)
                gl = glow(src, source.get("clean"), Lg.astype(np.uint8), h)
                if gl:
                    gl["size"] /= h
                out["glow"] = gl
            out["face"] = face
    except Exception as e:
        print("srclook:", str(e)[:200])
    cache[key] = out
    return out


# ------------------------------------------------------------------ applying to the Hebrew mask
def round_mask(M, radius):
    """Round the corners of a letter mask by about `radius` px, keeping strokes their width."""
    if radius < 0.8:
        return M
    s = radius * 0.75
    b = cv2.GaussianBlur(M.astype(np.float32), (0, 0), s)
    return np.clip((b - 0.5) * 2.5 + 0.5, 0, 1).astype(np.float32) * (b > 0.05)


def match_round(M, target, h):
    """Round M until its corners measure about `target` px (self-calibrated: a few tries)."""
    cur = corner_radius(M > 0.5, h)
    if cur is None or cur >= target * 0.85:
        return M
    best, bd = M, abs((cur or 0) - target)
    for f in (0.6, 0.9, 1.3, 1.8):
        R = round_mask(M, target * f)
        r = corner_radius(R > 0.5, h)
        if r is not None and abs(r - target) < bd:
            best, bd = R, abs(r - target)
    return best
