"""
nd2_to_tif.py
=============

Convert Nikon .nd2 files into sequences of TIFF images, keeping the channel
LUTs (colours) that were selected in NIS-Elements during acquisition.

Each output TIFF is an ImageJ/Fiji hyperstack: the raw pixel values are kept
unchanged (16-bit stays 16-bit), and the LUT colour + display range of every
channel are stored in the file. Opening a TIFF in Fiji shows the same colours
as in NIS-Elements, and the display range is identical across all files of
the sequence, so brightness is comparable from frame to frame.

Optionally (``burn_rgb=True``) an extra 8-bit RGB copy is written with the
LUTs "burned in", useful for PowerPoint, figures or software that ignores
ImageJ metadata.

Requirements
------------
    pip install nd2 tifffile numpy

Quick use
---------
    from nd2_to_tif import convert_nd2_to_tif
    convert_nd2_to_tif("experiment.nd2", "output_folder")
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tifffile

try:
    import nd2
except ImportError as e:  # pragma: no cover
    raise ImportError("The 'nd2' package is required: pip install nd2") from e


# --------------------------------------------------------------------------
# Colour / LUT helpers
# --------------------------------------------------------------------------

NAMED_COLORS = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "cyan": (0, 255, 255),
    "magenta": (255, 0, 255),
    "yellow": (255, 255, 0),
    "gray": (255, 255, 255),
    "grey": (255, 255, 255),
    "white": (255, 255, 255),
}


def _to_rgb(color) -> tuple[int, int, int]:
    """Accept (r, g, b), '#rrggbb', a colour name or an nd2 Color object."""
    if hasattr(color, "r") and hasattr(color, "g") and hasattr(color, "b"):
        return int(color.r), int(color.g), int(color.b)
    if isinstance(color, str):
        c = color.strip().lower()
        if c in NAMED_COLORS:
            return NAMED_COLORS[c]
        if c.startswith("#") and len(c) == 7:
            return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)
        raise ValueError(f"Unknown colour: {color!r}")
    r, g, b = color[:3]
    return int(r), int(g), int(b)


def make_lut(color) -> np.ndarray:
    """Linear ImageJ LUT (shape (3, 256), uint8) from black to ``color``."""
    r, g, b = _to_rgb(color)
    ramp = np.linspace(0.0, 1.0, 256)
    return np.stack([ramp * r, ramp * g, ramp * b]).round().astype(np.uint8)


def get_channel_info(f: "nd2.ND2File") -> list[dict]:
    """Return name and LUT colour of every channel stored in the ND2 file."""
    info = []
    channels = (f.metadata.channels or []) if f.metadata else []
    for i, ch in enumerate(channels):
        meta = ch.channel
        try:
            rgb = _to_rgb(meta.color)
        except Exception:
            rgb = (255, 255, 255)
        # NIS sometimes stores black (0,0,0) for brightfield -> use gray
        if rgb == (0, 0, 0):
            rgb = (255, 255, 255)
        info.append({"index": i, "name": meta.name, "color": rgb})
    n_c = f.sizes.get("C", 1)
    while len(info) < n_c:  # files without channel metadata
        info.append({"index": len(info), "name": f"C{len(info)}", "color": (255, 255, 255)})
    return info


# --------------------------------------------------------------------------
# Display range helpers
# --------------------------------------------------------------------------

def _bit_depth(f: "nd2.ND2File") -> int | None:
    try:
        return int(f.attributes.bitsPerComponentSignificant)
    except Exception:
        return None


def _compute_ranges(f, data, axes, n_c, method, percentiles, sample_frames):
    """One (min, max) per channel, shared by every image of the sequence."""
    if method == "bitdepth":
        bits = _bit_depth(f) or np.iinfo(data.dtype).bits
        return [(0.0, float(2**bits - 1))] * n_c
    if method == "dtype":
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            return [(float(info.min), float(info.max))] * n_c
        method = "auto"
    if method != "auto":
        raise ValueError("ranges must be 'auto', 'bitdepth', 'dtype' or a list of (min, max)")

    # 'auto': percentiles computed on a few frames spread over the experiment
    idx = [slice(None)] * len(axes)
    for ax in ("T", "P"):
        if ax in axes:
            n = data.shape[axes.index(ax)]
            pick = np.unique(np.linspace(0, n - 1, min(sample_frames, n)).astype(int))
            idx[axes.index(ax)] = pick
    sub = _dask_take(data, idx)
    ranges = []
    for c in range(n_c):
        if "C" in axes:
            ch = np.take(sub, c, axis=axes.index("C"))
        else:
            ch = sub
        lo, hi = np.percentile(ch, percentiles)
        if hi <= lo:
            hi = lo + 1
        ranges.append((float(lo), float(hi)))
    return ranges


def _dask_take(data, idx):
    out = data
    for ax, sel in enumerate(idx):
        if not isinstance(sel, slice):
            out = out[(slice(None),) * ax + (sel,)]
    return np.asarray(out)


# --------------------------------------------------------------------------
# RGB rendering
# --------------------------------------------------------------------------

def render_rgb(stack_cyx: np.ndarray, colors, ranges) -> np.ndarray:
    """Additively blend channels (C, Y, X) into an 8-bit RGB image (Y, X, 3)."""
    out = np.zeros(stack_cyx.shape[1:] + (3,), dtype=np.float32)
    for img, col, (lo, hi) in zip(stack_cyx, colors, ranges):
        norm = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)
        out += norm[..., None] * (np.array(_to_rgb(col), dtype=np.float32) / 255.0)
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


# --------------------------------------------------------------------------
# Main function
# --------------------------------------------------------------------------

def convert_nd2_to_tif(
    nd2_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    split_channels: bool = False,
    split_z: bool = False,
    ranges: str | Sequence[tuple[float, float]] = "auto",
    percentiles: tuple[float, float] = (0.1, 99.9),
    sample_frames: int = 5,
    colors: dict | Sequence | None = None,
    burn_rgb: bool = False,
    positions: Iterable[int] | None = None,
    timepoints: Iterable[int] | None = None,
    prefix: str | None = None,
    compression: str | None = None,
    verbose: bool = True,
) -> list[Path]:
    """Convert one .nd2 file into a sequence of TIFF images with LUTs kept.

    One TIFF is written per time point (and per XY position). By default each
    TIFF contains all channels (and all Z slices) as a Fiji "composite"
    hyperstack with the NIS-Elements LUT colour of each channel.

    Parameters
    ----------
    nd2_path : path to the .nd2 file.
    output_dir : folder for the TIFFs. Default: a folder named after the file,
        next to it.
    split_channels : if True, write one TIFF per channel (each with its own LUT)
        instead of one multi-channel TIFF.
    split_z : if True, write one TIFF per Z slice.
    ranges : display range (contrast) stored with the LUTs, identical for all
        images of the sequence:
        - "auto"     : percentiles of the data, sampled across the experiment
        - "bitdepth" : 0 .. 2**camera_bits - 1 (e.g. 0-4095 for a 12-bit camera)
        - "dtype"    : full range of the data type (0-65535 for uint16)
        - list of (min, max), one per channel, e.g. [(100, 2000), (150, 900)]
    percentiles : (low, high) percentiles used by ranges="auto".
    sample_frames : how many time points / positions are sampled for "auto".
    colors : override the LUT colours. Either a list (one per channel) or a
        dict {channel name or index: colour}. A colour can be (r, g, b),
        '#rrggbb' or a name ('green', 'magenta', 'gray', ...).
    burn_rgb : also write an 8-bit RGB merge with the LUTs applied (subfolder
        'RGB'). Handy for figures / PowerPoint.
    positions, timepoints : only export these indices (0-based). Default: all.
    prefix : file name prefix. Default: the .nd2 file name.
    compression : e.g. "zlib" for lossless compression (None = uncompressed,
        the most compatible option).
    verbose : print progress.

    Returns
    -------
    List of the written file paths.
    """
    nd2_path = Path(nd2_path)
    output_dir = Path(output_dir) if output_dir else nd2_path.with_suffix("")
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or nd2_path.stem
    written: list[Path] = []

    with nd2.ND2File(nd2_path) as f:
        sizes = dict(f.sizes)
        axes = list(sizes)
        data = f.to_dask()

        # ---------------- RGB (colour camera) files: no LUT to keep ----------
        if f.is_rgb or "S" in axes:
            return _export_rgb_file(f, data, axes, output_dir, prefix,
                                    positions, timepoints, compression, verbose)

        n_c = sizes.get("C", 1)
        ch_info = get_channel_info(f)
        ch_names = [c["name"] for c in ch_info]
        ch_colors = [c["color"] for c in ch_info]

        # ---------------- optional colour overrides ----------------
        if colors is not None:
            if isinstance(colors, dict):
                for key, col in colors.items():
                    i = ch_names.index(key) if isinstance(key, str) else int(key)
                    ch_colors[i] = _to_rgb(col)
            else:
                ch_colors = [_to_rgb(c) for c in colors]

        luts = [make_lut(c) for c in ch_colors]

        # ---------------- display ranges ----------------
        if isinstance(ranges, str):
            disp = _compute_ranges(f, data, axes, n_c, ranges, percentiles, sample_frames)
        else:
            disp = [tuple(map(float, r)) for r in ranges]
            if len(disp) != n_c:
                raise ValueError(f"'ranges' needs {n_c} (min, max) pairs, got {len(disp)}")

        # ---------------- calibration ----------------
        try:
            vx = f.voxel_size()
            px_x, px_y, px_z = vx.x, vx.y, vx.z
        except Exception:
            px_x = px_y = px_z = None

        if verbose:
            print(f"{nd2_path.name}: sizes {sizes}")
            for n, c, r in zip(ch_names, ch_colors, disp):
                print(f"  channel {n!r:20s} LUT rgb{c}  range {r[0]:.0f}-{r[1]:.0f}")

        # ---------------- iterate over P and T ----------------
        p_list = list(positions) if positions is not None else list(range(sizes.get("P", 1)))
        t_list = list(timepoints) if timepoints is not None else list(range(sizes.get("T", 1)))
        n_p, n_t = sizes.get("P", 1), sizes.get("T", 1)
        p_w, t_w = max(3, len(str(n_p))), max(4, len(str(n_t)))

        rgb_dir = output_dir / "RGB"
        if burn_rgb:
            rgb_dir.mkdir(exist_ok=True)

        total = len(p_list) * len(t_list)
        done = 0
        for p in p_list:
            for t in t_list:
                zcyx = _get_zcyx(data, axes, p, t)  # (Z, C, Y, X) numpy
                zcyx = _imagej_dtype(zcyx)
                base = prefix
                if "P" in axes:
                    base += f"_P{p + 1:0{p_w}d}"
                base += f"_T{t + 1:0{t_w}d}"

                z_groups = [(f"_Z{z + 1:03d}", zcyx[z:z + 1]) for z in range(zcyx.shape[0])] \
                    if split_z and zcyx.shape[0] > 1 else [("", zcyx)]

                for z_tag, block in z_groups:
                    if split_channels and n_c > 1:
                        for c in range(n_c):
                            name = f"{base}{z_tag}_C{c + 1}-{_safe(ch_names[c])}.tif"
                            path = output_dir / name
                            _write_imagej(path, block[:, c:c + 1], [luts[c]], [disp[c]],
                                          [ch_names[c]], px_x, px_y, px_z, compression)
                            written.append(path)
                    else:
                        path = output_dir / f"{base}{z_tag}.tif"
                        _write_imagej(path, block, luts, disp, ch_names,
                                      px_x, px_y, px_z, compression)
                        written.append(path)

                    if burn_rgb:
                        # max projection over Z for the RGB preview
                        cyx = block.max(axis=0)
                        rgb = render_rgb(cyx, ch_colors, disp)
                        rpath = rgb_dir / f"{base}{z_tag}_RGB.tif"
                        tifffile.imwrite(rpath, rgb, photometric="rgb",
                                         compression=compression)
                        written.append(rpath)

                done += 1
                if verbose and (done == total or done % max(1, total // 20) == 0):
                    print(f"  {done}/{total} frames written")

    if verbose:
        print(f"Done: {len(written)} files in {output_dir}")
    return written


def convert_folder(input_dir: str | Path, output_dir: str | Path | None = None,
                   recursive: bool = False, **kwargs) -> dict[Path, list[Path]]:
    """Convert every .nd2 file of a folder. Extra keyword arguments are passed
    to :func:`convert_nd2_to_tif`. Each file gets its own sub-folder."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir else input_dir / "tif_export"
    pattern = "**/*.nd2" if recursive else "*.nd2"
    results = {}
    for p in sorted(input_dir.glob(pattern)):
        results[p] = convert_nd2_to_tif(p, output_dir / p.stem, **kwargs)
    return results


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------

def _get_zcyx(data, axes, p, t) -> np.ndarray:
    """Extract one (Z, C, Y, X) numpy block for position p and time t."""
    idx = []
    keep = []
    for ax in axes:
        if ax == "P":
            idx.append(p)
        elif ax == "T":
            idx.append(t)
        elif ax in ("Z", "C", "Y", "X"):
            idx.append(slice(None))
            keep.append(ax)
        else:  # any other loop (unlikely) -> first index
            idx.append(0)
    block = data[tuple(idx)]
    block = np.asarray(block.compute() if hasattr(block, "compute") else block)
    for ax in ("Z", "C"):
        if ax not in keep:
            block = block[np.newaxis]
            keep.insert(0, ax)
    order = [keep.index(a) for a in ("Z", "C", "Y", "X")]
    return np.transpose(block, order)


def _imagej_dtype(arr: np.ndarray) -> np.ndarray:
    """ImageJ only supports uint8, uint16 and float32."""
    if arr.dtype in (np.uint8, np.uint16, np.float32):
        return arr
    if np.issubdtype(arr.dtype, np.integer) and arr.min() >= 0 and arr.max() <= 65535:
        return arr.astype(np.uint16)
    return arr.astype(np.float32)


def _write_imagej(path, zcyx, luts, ranges, labels, px_x, px_y, px_z, compression):
    n_z, n_c = zcyx.shape[:2]
    if n_c == 1:
        mode = "color"   # single channel, coloured LUT
    else:
        mode = "composite"
    meta = {
        "axes": "ZCYX",
        "mode": mode,
        "LUTs": luts,
        "Ranges": tuple(v for r in ranges for v in r),
        "Labels": [l for _ in range(n_z) for l in labels],
        "unit": "um",
        # first channel range also as global min/max (used by some readers)
        "min": ranges[0][0],
        "max": ranges[0][1],
    }
    if px_z and n_z > 1:
        meta["spacing"] = px_z
    kwargs = {}
    if px_x and px_y:
        kwargs["resolution"] = (1.0 / px_x, 1.0 / px_y)
    tifffile.imwrite(path, zcyx, imagej=True, metadata=meta,
                     compression=compression, **kwargs)


def _export_rgb_file(f, data, axes, output_dir, prefix, positions, timepoints,
                     compression, verbose):
    """Colour-camera ND2 (RGB samples): save each frame as an RGB TIFF."""
    sizes = dict(f.sizes)
    p_list = list(positions) if positions is not None else list(range(sizes.get("P", 1)))
    t_list = list(timepoints) if timepoints is not None else list(range(sizes.get("T", 1)))
    written = []
    for p in p_list:
        for t in t_list:
            idx = tuple(p if a == "P" else t if a == "T" else 0 if a in ("Z", "C")
                        else slice(None) for a in axes)
            img = np.asarray(data[idx])
            name = prefix + (f"_P{p + 1:03d}" if "P" in axes else "") + f"_T{t + 1:04d}.tif"
            path = output_dir / name
            tifffile.imwrite(path, img, photometric="rgb", compression=compression)
            written.append(path)
    if verbose:
        print(f"RGB file: {len(written)} files in {output_dir}")
    return written


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))


# --------------------------------------------------------------------------
# Command line:  python nd2_to_tif.py file.nd2 [output_dir] [--split-channels] [--rgb]
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Convert .nd2 to TIFF sequences keeping LUTs")
    ap.add_argument("input", help=".nd2 file or folder containing .nd2 files")
    ap.add_argument("output", nargs="?", default=None)
    ap.add_argument("--split-channels", action="store_true")
    ap.add_argument("--split-z", action="store_true")
    ap.add_argument("--ranges", default="auto", choices=["auto", "bitdepth", "dtype"])
    ap.add_argument("--rgb", action="store_true", help="also write RGB merges")
    ap.add_argument("--zlib", action="store_true", help="lossless compression")
    a = ap.parse_args()

    kw = dict(split_channels=a.split_channels, split_z=a.split_z, ranges=a.ranges,
              burn_rgb=a.rgb, compression="zlib" if a.zlib else None)
    src = Path(a.input)
    if src.is_dir():
        convert_folder(src, a.output, **kw)
    else:
        convert_nd2_to_tif(src, a.output, **kw)
