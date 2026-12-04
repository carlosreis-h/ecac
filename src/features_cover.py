"""Section 10.1 — engineered album-cover features.

Stateless: one image in, numbers out.

Groups covered (the brief asks for 3 of 4):
  colour       — HSV statistics and colourfulness
  texture      — grey-level co-occurrence and local binary patterns
  composition  — edge density, symmetry, distribution over the frame
  content      — fraction of skin-like pixels (a cheap person detector)

Covers arrive in different sizes (Section 4.5), so every descriptor here is a
proportion or a normalised histogram: none of them measures the number of
pixels (Lecture 8 slide 25).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TARGET_SIZE = 256  # covers are resized to 256x256 before the descriptors
GLCM_LEVELS = 32
LBP_POINTS = 8
LBP_RADIUS = 1

DOCUMENTATION = [
    ("colour", "hue_mean, hue_std", "circular mean and SD of hue (HSV), in [0, 1]", "valence"),
    ("colour", "sat_mean, sat_std", "saturation mean and SD", "arousal"),
    ("colour", "val_mean, val_std", "brightness (value) mean and SD", "arousal"),
    ("colour", "colourfulness", "Hasler-Süsstrunk colourfulness metric, normalised", "arousal"),
    ("colour", "hue_entropy", "entropy of the 16-bin hue histogram", "neither"),
    ("texture", "glcm_contrast", "GLCM contrast, averaged over four angles", "arousal"),
    ("texture", "glcm_homogeneity", "GLCM homogeneity, averaged over four angles", "neither"),
    ("texture", "glcm_asm", "GLCM angular second moment", "neither"),
    ("texture", "glcm_entropy", "GLCM entropy", "neither"),
    ("texture", "lbp_entropy", "entropy of the uniform-LBP histogram", "neither"),
    ("composition", "edge_density", "share of pixels on a Canny edge", "arousal"),
    ("composition", "centre_edge_ratio", "edge density of the central third over the whole", "neither"),
    ("composition", "horizontal_symmetry, vertical_symmetry", "1 - normalised difference to the mirrored image", "neither"),
    ("composition", "aspect_ratio", "width / height of the original file (a proportion, not a size)", "neither"),
    ("content", "skin_rate", "share of pixels in the skin-tone range (a person proxy)", "valence"),
    ("content", "bright_region_rate", "share of pixels above 0.85 brightness", "neither"),
    ("availability", "has_cover", "1 when a cover image exists for the song, 0 otherwise (109 songs have none)", "neither"),
]


def _empty() -> dict:
    # A list, not a set: the column order must be the same in every run and in the app.
    keys = [
        "hue_mean", "hue_std", "sat_mean", "sat_std", "val_mean", "val_std",
        "colourfulness", "hue_entropy",
        "glcm_contrast", "glcm_homogeneity", "glcm_asm", "glcm_entropy", "lbp_entropy",
        "edge_density", "centre_edge_ratio", "horizontal_symmetry", "vertical_symmetry",
        "aspect_ratio", "skin_rate", "bright_region_rate",
    ]
    out = {key: float("nan") for key in keys}
    out["has_cover"] = 0.0          # the absence is kept as a value (Lecture 3, rule 6)
    return out


def cover_features(path) -> dict:
    """Read one image and return the feature dictionary."""
    out = _empty()
    if path is None:
        return out
    path = Path(path)
    if not path.is_file():
        return out
    try:
        from PIL import Image
        import skimage.color as skcolor
        import skimage.feature as skfeature
        from scipy.stats import entropy as scipy_entropy

        with Image.open(path) as image:
            width, height = image.size
            rgb_image = image.convert("RGB").resize((TARGET_SIZE, TARGET_SIZE))
        rgb = np.asarray(rgb_image, dtype=np.float64) / 255.0
        out["aspect_ratio"] = float(width / height) if height else float("nan")

        hsv = skcolor.rgb2hsv(rgb)
        hue = hsv[..., 0].ravel()
        angles = hue * 2 * np.pi
        out["hue_mean"] = float(((np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) / (2 * np.pi)) % 1.0))
        resultant = np.hypot(np.sin(angles).mean(), np.cos(angles).mean())
        out["hue_std"] = float(np.sqrt(max(0.0, -2.0 * np.log(max(resultant, 1e-12)))) / (2 * np.pi))
        out["sat_mean"] = float(hsv[..., 1].mean())
        out["sat_std"] = float(hsv[..., 1].std())
        out["val_mean"] = float(hsv[..., 2].mean())
        out["val_std"] = float(hsv[..., 2].std())

        red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        rg = red - green
        yb = 0.5 * (red + green) - blue
        out["colourfulness"] = float(
            (np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 3.0
        )

        hue_hist, _ = np.histogram(hue, bins=16, range=(0.0, 1.0))
        hue_hist = hue_hist / max(hue_hist.sum(), 1)
        out["hue_entropy"] = float(scipy_entropy(hue_hist + 1e-12))

        grey = skcolor.rgb2gray(rgb)
        grey_uint8 = (grey * 255).astype(np.uint8)
        quantised = (grey * (GLCM_LEVELS - 1)).astype(np.uint8)
        glcm = skfeature.graycomatrix(
            quantised, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=GLCM_LEVELS, symmetric=True, normed=True,
        )
        out["glcm_contrast"] = float(skfeature.graycoprops(glcm, "contrast").mean())
        out["glcm_homogeneity"] = float(skfeature.graycoprops(glcm, "homogeneity").mean())
        out["glcm_asm"] = float(skfeature.graycoprops(glcm, "ASM").mean())
        # Entropy of the joint grey-level distribution, per angle, then averaged (not dissimilarity).
        probability = glcm / np.maximum(glcm.sum(axis=(0, 1), keepdims=True), 1e-12)
        out["glcm_entropy"] = float(-(probability * np.log2(np.maximum(probability, 1e-12))).sum(axis=(0, 1)).mean())

        lbp = skfeature.local_binary_pattern(grey_uint8, P=LBP_POINTS, R=LBP_RADIUS, method="uniform")
        lbp_hist, _ = np.histogram(lbp, bins=LBP_POINTS + 2, range=(0, LBP_POINTS + 2))
        lbp_hist = lbp_hist / max(lbp_hist.sum(), 1)
        out["lbp_entropy"] = float(scipy_entropy(lbp_hist + 1e-12))

        edges = skfeature.canny(grey, sigma=1.0)
        out["edge_density"] = float(edges.mean())
        third = TARGET_SIZE // 3
        centre = edges[third:2 * third, third:2 * third]
        out["centre_edge_ratio"] = float(centre.mean() / out["edge_density"]) if out["edge_density"] > 0 else float("nan")
        out["horizontal_symmetry"] = float(1.0 - np.abs(grey - grey[:, ::-1]).mean())
        out["vertical_symmetry"] = float(1.0 - np.abs(grey - grey[::-1, :]).mean())

        skin = (
            (red > 0.372) & (green > 0.156) & (blue > 0.078)
            & (red > green) & (red > blue)
            & (np.abs(red - green) > 0.06)
            & (red - green < 0.4)
        )
        out["skin_rate"] = float(skin.mean())
        out["bright_region_rate"] = float((grey > 0.85).mean())
        out["has_cover"] = 1.0

        return out
    except Exception:
        return _empty()


def feature_names() -> list[str]:
    return list(_empty().keys())
