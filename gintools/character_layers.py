"""Modular Layered Character Parts (`gintools/character_layers.py`).

Respects the locked `3D_PLAN.md` modular architecture: every part (Base Body, Eyes,
Brows/Lashes, ScalpRoot, HairCards, GarmentTop) stays its OWN separate named mesh node
assembled cleanly into one glTF/GLB scene (never destructively merged!).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from gintools.clump_hair import COLOR_PALETTES, BodyColliders
from gintools.hair_card_atlas import (
    bake_hair_card_atlas,
    build_hair_cards,
    patch_glb_hair_alpha_mask,
)
from gintools.hair_cards import head_bbox

EYE_COLORS: dict[str, tuple[float, float, float]] = {
    "hazel": (0.34, 0.25, 0.13),
    "emerald": (0.14, 0.36, 0.22),
    "blue": (0.16, 0.32, 0.56),
    "amber": (0.48, 0.28, 0.10),
    "brown": (0.19, 0.11, 0.06),
}

GARMENT_COLORS: dict[str, tuple[int, int, int]] = {
    "forest": (42, 68, 54),
    "navy": (36, 48, 72),
    "crimson": (108, 34, 42),
    "charcoal": (48, 50, 56),
    "ivory": (214, 206, 192),
}


def bake_eye_texture(eye_color: str = "hazel", *, size: int = 512) -> Any:
    """Bake a crisp equirectangular eyeball texture (+Z pole = front iris/pupil/limbal ring)."""
    from PIL import Image

    iris_rgb = np.asarray(EYE_COLORS.get(eye_color.strip().lower(), EYE_COLORS["hazel"]), dtype=np.float64)
    # UV sphere texture: u = longitude [0..1], v = latitude [0 top pole .. 1 bottom pole]
    u = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]
    v = np.linspace(0.0, 1.0, size)[:, None]
    # Angle from front (+Z axis centered at u=0.5, v=0.5)
    lon = (u - 0.5) * 2.0 * np.pi
    lat = (v - 0.5) * np.pi
    dx = np.sin(lon) * np.cos(lat)
    dy = np.sin(lat)
    dz = np.cos(lon) * np.cos(lat)
    ang = np.arccos(np.clip(dz, -1.0, 1.0))  # 0 at pupil center, pi at back of eye
    theta = np.arctan2(dy, dx)

    # Sclera off-white with subtle edge shadow
    sclera = np.array([0.92, 0.89, 0.86], dtype=np.float64) * (0.76 + 0.24 * np.clip(dz, 0.0, 1.0))[..., None]
    img = np.broadcast_to(sclera, (size, size, 3)).copy()

    iris_r = 0.54
    pupil_r = 0.21
    # Radial stroma fibres inside the iris
    rng = np.random.default_rng(19)
    fibres = np.zeros_like(theta)
    for freq in (19.0, 37.0, 61.0):
        fibres += np.sin(freq * theta + float(rng.uniform(0.0, 2.0 * np.pi))) * (1.0 / 3.0)
    radial_t = np.clip((ang - pupil_r) / max(1e-6, iris_r - pupil_r), 0.0, 1.0)
    # Warm golden inner ring -> main iris color -> dark limbal ring at outer edge
    inner_gold = np.clip(iris_rgb * 1.45 + np.array([0.14, 0.09, 0.02]), 0.0, 1.0)
    iris_col = inner_gold * (1.0 - radial_t)[..., None] + iris_rgb * radial_t[..., None]
    iris_col = iris_col * (0.78 + 0.26 * fibres[..., None])
    # Dark limbal ring framing the iris
    limbal = np.exp(-((ang - iris_r) / 0.045) ** 2)
    iris_col *= (1.0 - 0.65 * limbal[..., None])

    in_iris = np.clip((iris_r + 0.02 - ang) / 0.035, 0.0, 1.0)[..., None]
    img = img * (1.0 - in_iris) + iris_col * in_iris

    in_pupil = np.clip((pupil_r + 0.015 - ang) / 0.025, 0.0, 1.0)[..., None]
    img = img * (1.0 - in_pupil) + np.array([0.015, 0.012, 0.015]) * in_pupil

    return Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def _uv_sphere_facing_plus_z(center: np.ndarray, radius: float, segs: int = 32, rings: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a UV sphere whose `(u=0.5, v=0.5)` faces cleanly toward `+Z` (front face)."""
    verts = []
    uvs = []
    for r in range(rings + 1):
        v = r / rings
        lat = (v - 0.5) * np.pi
        cy, sy = np.cos(lat), np.sin(lat)
        for s in range(segs + 1):
            u = s / segs
            lon = (u - 0.5) * 2.0 * np.pi
            x = np.sin(lon) * cy
            y = sy
            z = np.cos(lon) * cy
            verts.append(center + np.array([x, y, z]) * radius)
            uvs.append((u, v))
    faces = []
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            a = r * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(uvs, dtype=np.float64),
    )


def build_eyes_layer(V: np.ndarray, *, eye_color: str = "hazel") -> tuple[np.ndarray, np.ndarray, np.ndarray, Any, dict[str, Any]]:
    """Measure left/right recessed eye sockets automatically and fit glossy textured eyeballs."""
    V = np.asarray(V, dtype=np.float64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])
    y0 = float(head_lo[1]) + 0.42 * head_h
    y1 = float(head_lo[1]) + 0.54 * head_h

    centers = []
    for side in (-1.0, 1.0):
        cand = V[(V[:, 1] >= y0) & (V[:, 1] <= y1) & (V[:, 0] * side > 0.015) & (V[:, 0] * side < 0.048) & (V[:, 2] > head_lo[2] + 0.14)]
        if len(cand) >= 20:
            deep = cand[cand[:, 2] <= np.percentile(cand[:, 2], 18)]
            cx = float(np.median(deep[:, 0]))
            cy = float(np.median(deep[:, 1]))
            # Measure actual eyelid rim (+Z) and seat cornea tip cleanly ~2mm behind it!
            lid_z = float(np.percentile(cand[:, 2], 95))
            cz = lid_z - 0.0172
        else:
            cx, cy, cz = side * 0.0305, float(head_lo[1]) + 0.457 * head_h, float(head_hi[2]) - 0.043
        centers.append(np.array([cx, cy, cz], dtype=np.float64))

    radius = 0.0152
    v_l, f_l, uv_l = _uv_sphere_facing_plus_z(centers[0], radius)
    v_r, f_r, uv_r = _uv_sphere_facing_plus_z(centers[1], radius)
    verts = np.concatenate([v_l, v_r], axis=0)
    faces = np.concatenate([f_l, f_r + len(v_l)], axis=0)
    uvs = np.concatenate([uv_l, uv_r], axis=0)
    tex = bake_eye_texture(eye_color=eye_color, size=512)
    return verts, faces, uvs, tex, {"centers": [np.round(c, 4).tolist() for c in centers], "radius": radius}


def _snap_curve_to_front_face(V: np.ndarray, xs: np.ndarray, ys: np.ndarray, z_offset: float) -> np.ndarray:
    """Snap `(x, y)` facial curve points onto the front `+Z` face surface cleanly."""
    out = []
    for x, y in zip(xs, ys):
        band = V[(np.abs(V[:, 0] - x) < 0.0045) & (np.abs(V[:, 1] - y) < 0.0045)]
        z = float(band[:, 2].max()) + z_offset if len(band) else 0.132
        out.append([x, y, z])
    return np.asarray(out, dtype=np.float64)


def _curved_strip(curve: np.ndarray, half_h: np.ndarray, *, z_nudge: float = 0.0005) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts, uvs, faces = [], [], []
    n = len(curve)
    for i in range(n):
        t = i / max(1, n - 1)
        p = curve[i]
        hh = float(half_h[i])
        verts.append([p[0], p[1] - hh, p[2] + z_nudge])
        verts.append([p[0], p[1] + hh, p[2] + z_nudge])
        uvs.extend([(t, 0.0), (t, 1.0)])
    for i in range(n - 1):
        b = i * 2
        faces.append([b, b + 2, b + 3])
        faces.append([b, b + 3, b + 1])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), np.asarray(uvs, dtype=np.float64)


def build_brows_lashes_layer(V: np.ndarray, *, hair_color: str = "chestnut") -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Build subtle soft curved eyebrows and upper lash fringes snapped directly to the face."""
    from PIL import Image

    V = np.asarray(V, dtype=np.float64)
    head_lo, head_hi = head_bbox(V, frac=0.12)
    head_h = float(head_hi[1] - head_lo[1])

    all_v, all_f, all_uv = [], [], []
    off = 0
    for side in (-1.0, 1.0):
        # Soft arched eyebrow following the supraorbital ridge
        ts = np.linspace(0.0, 1.0, 14)
        bx = side * (0.015 + 0.036 * ts)
        by = (float(head_lo[1]) + 0.565 * head_h) + 0.0065 * np.sin(np.pi * np.clip(ts * 1.05, 0.0, 1.0)) - 0.002 * ts
        b_curve = _snap_curve_to_front_face(V, bx, by, z_offset=0.0014)
        b_hh = 0.0032 * (0.45 + 0.75 * np.sin(np.pi * ts)) * (1.0 - 0.32 * ts)
        bv, bf, buv = _curved_strip(b_curve, b_hh)
        all_v.append(bv); all_f.append(bf + off); all_uv.append(buv); off += len(bv)

        # Crisp fine upper eyelash line hugging the ACTUAL upper eyelid rim
        lx = side * (0.0185 + 0.0255 * ts)
        ly = (float(head_lo[1]) + 0.464 * head_h) + 0.0038 * np.sin(np.pi * ts)
        l_curve = _snap_curve_to_front_face(V, lx, ly, z_offset=0.0012)
        l_hh = 0.0016 * (0.5 + 0.8 * np.sin(np.pi * ts))
        lv, lf, luv = _curved_strip(l_curve, l_hh)
        all_v.append(lv); all_f.append(lf + off); all_uv.append(luv); off += len(lv)

    # Bake soft feathered RGBA brow/lash strip texture (darker than scalp hair for natural contrast)
    pal = COLOR_PALETTES.get(hair_color.strip().lower(), COLOR_PALETTES["chestnut"])
    col = np.clip(np.asarray(pal[0]) * 0.90 + np.asarray(pal[1]) * 0.25, 0.0, 1.0)
    h, w = 64, 256
    u = np.linspace(0.0, 1.0, w)[None, :]
    v = np.linspace(0.0, 1.0, h)[:, None]
    env_u = np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.55
    env_v = np.sin(np.pi * np.clip(v, 0.0, 1.0)) ** 0.85
    fib = 0.72 + 0.28 * np.sin(2.0 * np.pi * 42.0 * (u + 0.14 * v))
    a = np.clip(env_u * env_v * fib * 1.15, 0.0, 1.0)
    rgb = np.broadcast_to(col[None, None, :], (h, w, 3)).copy()
    tex = Image.fromarray((np.concatenate([rgb, a[..., None]], axis=-1) * 255.0).astype(np.uint8), mode="RGBA")
    return (
        np.concatenate(all_v, axis=0),
        np.concatenate(all_f, axis=0),
        np.concatenate(all_uv, axis=0),
        tex,
    )


def build_garment_top_layer(
    V: np.ndarray,
    F: np.ndarray,
    *,
    garment_color: str = "forest",
    offset: float = 0.0080,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Extract a clean, welded, Laplacian-smoothed sleeveless bodice/tunic from the torso."""
    import trimesh
    import trimesh.smoothing as tms

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    tris = V[F]
    cen = tris.mean(1)
    nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    nl = np.linalg.norm(nrm, axis=1)
    ok = nl > 1e-12

    h_tot = float(V[:, 1].max() - V[:, 1].min())
    y_bot = float(V[:, 1].min()) + 0.62 * h_tot
    y_top = float(V[:, 1].min()) + 0.805 * h_tot
    # Smooth curved scoop neckline around collarbone
    nx = np.abs(cen[:, 0]) / 0.095
    neck_scoop = np.where((cen[:, 2] > 0.03) & (nx < 1.0), 0.048 * (1.0 - nx * nx), 0.0)
    keep = ok & (cen[:, 1] >= y_bot) & (cen[:, 1] <= y_top - neck_scoop) & (np.abs(cen[:, 0]) <= 0.165)
    sel_f = F[keep]
    if len(sel_f) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), GARMENT_COLORS["forest"]

    # Keep shared vertex topology (NO triangle splitting!) so Laplacian smoothing erases jagged edges
    uniq, inv = np.unique(sel_f.ravel(), return_inverse=True)
    gm = trimesh.Trimesh(vertices=V[uniq].copy(), faces=inv.reshape(-1, 3), process=False)
    v_nrm = gm.vertex_normals
    gm.vertices = gm.vertices + v_nrm * offset
    try:
        tms.filter_laplacian(gm, lamb=0.45, iterations=5, volume_constraint=False)
    except Exception:
        pass
    rgb = GARMENT_COLORS.get(garment_color.strip().lower(), GARMENT_COLORS["forest"])
    return np.asarray(gm.vertices, dtype=np.float64), np.asarray(gm.faces, dtype=np.int64), rgb


def assemble_hero_glb(
    body_glb: str | Path,
    out_glb: str | Path,
    *,
    style: str = "parted",
    hair_color: str = "chestnut",
    eye_color: str = "hazel",
    garment_color: str = "forest",
    n_cards: int = 620,
    seed: int = 11,
) -> dict[str, Any]:
    """Assemble modular separate layers (`Body`, `Eyes`, `BrowsLashes`, `ScalpRoot`, `HairCards`, `GarmentTop`)."""
    import trimesh

    sc = trimesh.load(str(body_glb))
    if isinstance(sc, trimesh.Scene):
        gname = "base" if "base" in sc.geometry else next(iter(sc.geometry.keys()))
        body = sc.geometry[gname]
    else:
        body = sc

    V = np.asarray(body.vertices, dtype=np.float64)
    F = np.asarray(body.faces, dtype=np.int64)
    out = trimesh.Scene()

    # 1) Base body layer (warm matte skin)
    bg = body.copy()
    bg.visual = trimesh.visual.ColorVisuals(
        bg,
        vertex_colors=np.full((len(bg.vertices), 4), [204, 170, 148, 255], dtype=np.uint8),
    )
    out.add_geometry(bg, node_name="Body", geom_name="Body")

    # 2) Glossy anatomically fitted Eyes layer
    ev, ef, euv, etex, eye_stats = build_eyes_layer(V, eye_color=eye_color)
    emat = trimesh.visual.material.PBRMaterial(
        name=f"Eyes_{eye_color}",
        baseColorTexture=etex,
        metallicFactor=0.0,
        roughnessFactor=0.06,
    )
    em = trimesh.Trimesh(vertices=ev, faces=ef, process=False)
    em.visual = trimesh.visual.TextureVisuals(uv=euv, material=emat)
    out.add_geometry(em, node_name="Eyes", geom_name="Eyes")

    # 3) Soft feathered Brows & Upper Lashes layer
    bv, bf, buv, btex = build_brows_lashes_layer(V, hair_color=hair_color)
    bmat = trimesh.visual.material.PBRMaterial(
        name="BrowsLashes",
        baseColorTexture=btex,
        metallicFactor=0.0,
        roughnessFactor=0.58,
    )
    bm = trimesh.Trimesh(vertices=bv, faces=bf, process=False)
    bm.visual = trimesh.visual.TextureVisuals(uv=buv, material=bmat)
    out.add_geometry(bm, node_name="BrowsLashes", geom_name="BrowsLashes")

    # 4) AAA Baked Alpha Hair Cards + ScalpRoot underlay
    hv, hf, huv, hnrm, (cap_v, cap_f), hair_stats = build_hair_cards(
        V, F, style=style, color=hair_color, n_cards=n_cards, seed=seed
    )
    if len(cap_v) > 0:
        pal = COLOR_PALETTES.get(hair_color.strip().lower(), COLOR_PALETTES["chestnut"])
        root_rgb = [int(np.clip(c * 0.85, 0.0, 1.0) * 255) for c in pal[0]]
        cm = trimesh.Trimesh(vertices=cap_v, faces=cap_f, process=False)
        cm.visual = trimesh.visual.ColorVisuals(
            cm,
            vertex_colors=np.full((len(cap_v), 4), root_rgb + [255], dtype=np.uint8),
        )
        out.add_geometry(cm, node_name="ScalpRoot", geom_name="ScalpRoot")

    albedo_img, normal_img, mr_img = bake_hair_card_atlas(color=hair_color, size=1024)
    hmat = trimesh.visual.material.PBRMaterial(
        name=f"HairCards_{hair_color}",
        baseColorTexture=albedo_img,
        normalTexture=normal_img,
        metallicRoughnessTexture=mr_img,
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    hm = trimesh.Trimesh(vertices=hv, faces=hf, vertex_normals=hnrm, process=False)
    hm.visual = trimesh.visual.TextureVisuals(uv=huv, material=hmat)
    out.add_geometry(hm, node_name="HairCards", geom_name="HairCards")

    # 5) Modular Garment Top layer
    gv, gf, g_rgb = build_garment_top_layer(V, F, garment_color=garment_color)
    if len(gv) > 0:
        gm = trimesh.Trimesh(vertices=gv, faces=gf, process=False)
        gm.visual = trimesh.visual.ColorVisuals(
            gm,
            vertex_colors=np.full((len(gv), 4), list(g_rgb) + [255], dtype=np.uint8),
        )
        out.add_geometry(gm, node_name="GarmentTop", geom_name="GarmentTop")

    out_path = Path(out_glb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.export(str(out_path))
    patch_glb_hair_alpha_mask(out_path, cutoff=0.18)
    return {
        "out_glb": str(out_path),
        "layers": list(out.geometry.keys()),
        "total_verts": int(sum(len(g.vertices) for g in out.geometry.values())),
        "hair": hair_stats,
        "eyes": eye_stats,
        "garment_faces": int(len(gf)),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Assemble modular layered humanoid hero GLB (Body+Eyes+Brows+HairCards+Top).")
    p.add_argument("--body", default="/home/ginarks/projects/humanoid/3d/benchmark/HEROINE_BENCHMARK_v2_nuderef.glb")
    p.add_argument("--out", default="/tmp/hero_assembled.glb")
    p.add_argument("--style", choices=("parted", "bangs", "bob"), default="parted")
    p.add_argument("--hair-color", choices=tuple(COLOR_PALETTES.keys()), default="chestnut")
    p.add_argument("--eye-color", choices=tuple(EYE_COLORS.keys()), default="hazel")
    p.add_argument("--garment-color", choices=tuple(GARMENT_COLORS.keys()), default="forest")
    p.add_argument("--cards", type=int, default=620)
    args = p.parse_args(argv)
    stats = assemble_hero_glb(
        args.body,
        args.out,
        style=args.style,
        hair_color=args.hair_color,
        eye_color=args.eye_color,
        garment_color=args.garment_color,
        n_cards=args.cards,
    )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
