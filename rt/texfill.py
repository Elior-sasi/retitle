"""The original's own surface on the Hebrew letters ("texture by numbers"): small patches cut from the faces
of the original letters (snow, fire, metal, stone, wood) are laid over the Hebrew faces, each where its
place in the letter matches - edge patches on edges, middle patches in the middle - at the original's
grain size, overlapping and blended. No AI, no graphics card: numpy on the processor.

source_face(src_bgr, letters, fill_colours) -> the face pixels of the original letters (not the 3D side,
outline or shadow): the letter pixels closest to the face colours.
synth(src_bgr, face, M) -> RGB float image the size of M (the Hebrew letters), or None when the original
has too little clean surface to sample (thin or blurred letters) - then the design keeps its own fill."""
import numpy as np
import cv2


def _lab(rgb_or_bgr, bgr=True):
    im = rgb_or_bgr if bgr else rgb_or_bgr[..., ::-1]
    return cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2LAB).astype(np.float32)


def source_face(src, letters, fill_colours=None):
    """Face pixels of the original letters: the part of the letters nearest in colour to the face (the
    spec's fill colours, else the letters' most common bright colour)."""
    L = (letters > 0).astype(np.uint8)
    if L.sum() < 400:
        return None
    lab = _lab(src)
    pix = lab[L > 0]
    if fill_colours:
        ref = _lab(np.array([[c[::-1] for c in fill_colours]], np.uint8))[0]      # RGB -> BGR -> LAB
    else:
        bright = pix[pix[:, 0] >= np.percentile(pix[:, 0], 60)]
        ref = np.median(bright, 0)[None]
    # hue matters more than lightness: the face's own shading (darker rims, lit bumps) stays in,
    # a side, outline or shadow of another colour stays out
    dl = np.abs(lab[..., None, 0] - ref[None, None, :, 0])
    dab = np.linalg.norm(lab[..., None, 1:] - ref[None, None, :, 1:], axis=-1)
    d = np.min(dab + 0.35 * dl, axis=-1)
    thr = 30.0
    face = ((d < thr) & (L > 0)).astype(np.uint8)
    face = cv2.morphologyEx(face, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return face if face.sum() > 300 else None


def _half_stroke(m):
    dt = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
    v = dt[dt > 0]
    return float(np.percentile(v, 95)) if v.size else 0.0, dt


def synth(src, face, M, seed=1, max_cands=700, guide_s=None, guide_t=None):
    """Lay the original's surface over the Hebrew letters M (float 0..1). Returns RGB float32 or None.
    guide_s / guide_t (0..1, source and target size): the place to match instead of the distance from the
    edge - e.g. the depth into a 3D side (near the face .. far end), so its colours land by depth."""
    hs_s, _ = _half_stroke(face)
    hs_t, dt_t = _half_stroke(M > 0.5)
    if hs_s < 3 or hs_t < 2:
        return None
    k = hs_t / hs_s                                        # grain scaled with the letters
    if k <= 0 or k > 8:
        return None
    S = cv2.resize(src, (max(8, int(src.shape[1] * k)), max(8, int(src.shape[0] * k))),
                   interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    F = cv2.resize(face, (S.shape[1], S.shape[0]), interpolation=cv2.INTER_NEAREST)
    _, dt_s = _half_stroke(F)
    hs = max(2.0, hs_t)
    gs = np.clip(dt_s / hs, 0, 1.2).astype(np.float32)    # the place in the letter: 0 edge .. 1 middle
    gt = np.clip(dt_t / hs, 0, 1.2).astype(np.float32)
    if guide_s is not None and guide_t is not None:
        gs = np.clip(cv2.resize(guide_s.astype(np.float32), (S.shape[1], S.shape[0]), interpolation=cv2.INTER_LINEAR), 0, 1) * 1.2
        gt = np.clip(guide_t.astype(np.float32), 0, 1) * 1.2
    p = int(np.clip(round(hs * 0.9), 8, 28)); st = max(4, p // 2)
    # candidate patches: (nearly) all face, spread over the original's letters
    cov = cv2.boxFilter(F.astype(np.float32), -1, (p, p), normalize=True, anchor=(0, 0))
    ys, xs = np.nonzero(cov[: S.shape[0] - p, : S.shape[1] - p] > 0.45)     # edge patches too
    if len(ys) < 12:
        return None
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(ys), min(max_cands, len(ys)), replace=False)
    ys, xs = ys[sel], xs[sel]
    S_rgb = S[..., ::-1].astype(np.float32)
    # 1) the face's shading across the stroke (darker or lit rims, a brighter middle): mean colour by place
    nb = 24
    bi_s = np.clip((gs / 1.2 * nb).astype(int), 0, nb - 1)
    prof = np.zeros((nb, 3), np.float32); cnt = np.zeros(nb)
    fm = F > 0
    for b in range(nb):
        sel_b = fm & (bi_s == b)
        if sel_b.sum() >= 5:
            prof[b] = S_rgb[sel_b].mean(0); cnt[b] = sel_b.sum()
    have = np.nonzero(cnt)[0]
    if len(have) < 3:
        return None
    for c in range(3):
        prof[:, c] = np.interp(np.arange(nb), have, prof[have, c])
    # 2) what is left is the grain (lumps, cracks, sparks): copied patch by patch
    S_rgb = S_rgb - prof[bi_s]
    P = np.stack([S_rgb[y:y + p, x:x + p] for y, x in zip(ys, xs)])            # N p p 3
    G = np.stack([gs[y:y + p, x:x + p] for y, x in zip(ys, xs)])               # N p p
    Fp = np.stack([F[y:y + p, x:x + p] for y, x in zip(ys, xs)]).astype(np.float32)   # which pixels are face
    h, w = M.shape
    acc = np.zeros((h + p, w + p, 3), np.float32); wsum = np.zeros((h + p, w + p), np.float32)
    win = np.outer(np.hanning(p + 2)[1:-1], np.hanning(p + 2)[1:-1]).astype(np.float32) + 1e-3
    Mp = np.pad((M > 0.5).astype(np.float32), ((0, p), (0, p)))
    Gt = np.pad(gt, ((0, p), (0, p)))
    scale = float(np.mean(np.var(P.reshape(-1, 3), 0))) + 1.0
    used = np.zeros(len(P), np.float32)
    jit = max(1, st // 3)
    for y0_ in range(0, h, st):
        for x0_ in range(0, w, st):
            y = int(np.clip(y0_ + rng.integers(-jit, jit + 1), 0, h - 1))      # no grid in the grain
            x = int(np.clip(x0_ + rng.integers(-jit, jit + 1), 0, w - 1))
            m = Mp[y:y + p, x:x + p]
            if m.sum() < 1:
                continue
            cg = ((G - Gt[y:y + p, x:x + p]) ** 2 * m).sum((1, 2)) / m.sum()
            cg = cg + 2.0 * ((1 - Fp) * m).sum((1, 2)) / m.sum()     # background where the letter needs face
            wv = wsum[y:y + p, x:x + p]
            if (wv > 0.05).any():
                cur = acc[y:y + p, x:x + p] / np.maximum(wv, 1e-3)[..., None]
                o = (wv > 0.05).astype(np.float32)
                co = (((P - cur) ** 2).sum(-1) * o).sum((1, 2)) / (o.sum() * scale)
            else:
                co = 0.0
            cost = 1.5 * cg + co + 0.08 * used + rng.random(len(P)) * 0.02     # do not repeat one lump
            i = int(np.argmin(cost)); used[i] += 1
            wi = win * Fp[i]
            acc[y:y + p, x:x + p] += P[i] * wi[..., None]
            wsum[y:y + p, x:x + p] += wi
    ws = wsum[:h, :w]
    out = acc[:h, :w] / np.maximum(ws, 1e-3)[..., None]
    hole = (ws < 1e-2) & (M > 0.5)
    if hole.mean() > 0.05 * max(1e-6, (M > 0.5).mean()) * 1 and hole.sum() > 0.05 * (M > 0.5).sum():
        return None
    out[hole] = 0                                           # no grain where no patch reached
    # overlapping patches average each other out: bring the grain back to the original's strength
    sd_s = float(S_rgb[fm].std()) if fm.any() else 0.0
    inside = (M > 0.5) & ~hole
    sd_t = float(out[inside].std()) if inside.any() else 0.0
    if sd_s > 0 and sd_t > 0:
        out *= float(np.clip(sd_s / sd_t, 1.0, 2.5))
    bi_t = np.clip((gt / 1.2 * nb).astype(int), 0, nb - 1)
    return np.clip(prof[bi_t] + out, 0, 255).astype(np.float32)


def textured(src, face):
    """Is the original surface worth copying (snow, fire, stone...) rather than a flat colour?"""
    if face is None:
        return False
    g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    return float(np.std(hp[cv2.erode(face, np.ones((5, 5), np.uint8)) > 0])) > 4.0
