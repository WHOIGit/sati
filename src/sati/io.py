"""Image read/decode, COCO/YOLO ingestion adapters, split handling (v1 §4, §4.6).

COCO and YOLO exist **only** here (and in the exporters); everything downstream
speaks manifests and half-open ``xyxy``. Ingestion is pure metadata — no pixel
decode (only header-only image size / color-mode reads).

Split semantics (§4.6): an optional TOML file with ``training = [...]``,
``validation = [...]``, ``holdout = [...]`` lists of frame identifiers
overrides source splits. Entries may be fullframe ids, image filenames, or
image filename stems. A TOML entry missing from the source is an **error**; a
source frame absent from the TOML is dropped with a **warning**.
"""

from __future__ import annotations

import json
import struct
import tomllib
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np

from sati.errors import SatiError

Box = tuple[float, float, float, float]

SPLITS = ("training", "validation", "holdout")

# YOLO data.yaml keys → SATI split names
_YOLO_SPLIT_KEYS = {"train": "training", "val": "validation", "test": "holdout"}

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class IngestError(SatiError):
    """Raised for malformed or inconsistent source datasets."""


@dataclass(frozen=True)
class IngestedFrame:
    fullframe_id: str  # canonicalized to string at ingest
    source_uri: str  # absolute path of the source image
    width: int
    height: int
    color_mode: str  # "RGB" | "grayscale"
    dataset_split: str


@dataclass(frozen=True)
class IngestedAnnotation:
    fullframe_id: str
    ann_id: int
    class_id: int  # contiguous 0-based SATI index (remapped at ingest)
    class_name: str
    bbox_xyxy: Box  # half-open, full-res pixels


@dataclass(frozen=True)
class IngestedDataset:
    frames: tuple[IngestedFrame, ...]
    annotations: tuple[IngestedAnnotation, ...]
    class_map: dict[int, str]  # ordered contiguous index → name


# --- splits (§4.6) ----------------------------------------------------------


def load_split_toml(path: Path | str) -> dict[str, str]:
    """Parse split TOML into ``entry → split``; duplicate entries are errors.

    Entries are resolved to fullframe ids by :func:`apply_split_override`, which
    has access to source image filenames.
    """
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    unknown = set(data) - set(SPLITS)
    if unknown:
        raise IngestError(f"split file {path}: unknown split keys {sorted(unknown)}")
    split_map: dict[str, str] = {}
    for split in SPLITS:
        for frame_id in data.get(split, []):
            frame_id = str(frame_id)
            if frame_id in split_map:
                raise IngestError(
                    f"split file {path}: '{frame_id}' appears in both "
                    f"'{split_map[frame_id]}' and '{split}'"
                )
            split_map[frame_id] = split
    return split_map


def _split_aliases(frame: IngestedFrame) -> tuple[str, ...]:
    source_name = Path(frame.source_uri).name
    source_stem = Path(frame.source_uri).stem
    return tuple(dict.fromkeys((frame.fullframe_id, source_name, source_stem)))


def apply_split_override(
    frames: tuple[IngestedFrame, ...], split_map: dict[str, str]
) -> tuple[IngestedFrame, ...]:
    """§4.6 semantics: TOML entry missing from source = error; source frame
    absent from the TOML = dropped with a warning."""
    aliases: dict[str, set[str]] = {}
    for frame in frames:
        for alias in _split_aliases(frame):
            aliases.setdefault(alias, set()).add(frame.fullframe_id)

    missing = sorted(key for key in split_map if key not in aliases)
    if missing:
        raise IngestError(f"split file entries absent from the source: {missing}")

    ambiguous = sorted(key for key in split_map if len(aliases[key]) > 1)
    if ambiguous:
        raise IngestError(f"split file entries are ambiguous: {ambiguous}")

    resolved: dict[str, str] = {}
    for key, split in split_map.items():
        fullframe_id = next(iter(aliases[key]))
        previous = resolved.get(fullframe_id)
        if previous is not None:
            raise IngestError(
                f"split file assigns frame '{fullframe_id}' more than once "
                f"('{previous}' and '{split}')"
            )
        resolved[fullframe_id] = split

    kept: list[IngestedFrame] = []
    for frame in frames:
        split = resolved.get(frame.fullframe_id)
        if split is None:
            warnings.warn(
                f"frame '{frame.fullframe_id}' absent from split file; dropped",
                stacklevel=2,
            )
            continue
        kept.append(replace(frame, dataset_split=split))
    return tuple(kept)


# --- header-only image inspection (no PIL dependency) -----------------------

_JPEG_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def _parse_jpeg_header(fh: BinaryIO) -> tuple[int, int, str] | None:
    fh.seek(2)
    while True:
        byte = fh.read(1)
        if not byte:
            return None
        while byte != b"\xff":
            byte = fh.read(1)
            if not byte:
                return None
        while byte == b"\xff":
            byte = fh.read(1)
            if not byte:
                return None
        marker = byte[0]
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:
            continue
        if marker in (0xD9, 0xDA):
            return None
        length_bytes = fh.read(2)
        if len(length_bytes) < 2:
            return None
        seg_len = struct.unpack(">H", length_bytes)[0]
        if seg_len < 2:
            return None
        if marker in _JPEG_SOF_MARKERS:
            payload = fh.read(min(seg_len - 2, 6))
            if len(payload) < 6:
                return None
            height, width, num_components = struct.unpack(">HHB", payload[1:6])
            if width <= 0 or height <= 0:
                return None
            color_mode = "grayscale" if num_components == 1 else "RGB"
            return width, height, color_mode
        fh.seek(seg_len - 2, 1)


def _parse_tiff_header(fh: BinaryIO, header: bytes) -> tuple[int, int, str] | None:
    if len(header) < 8:
        return None
    endian = "<" if header[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", header[2:4])[0]
    width: int | None = None
    height: int | None = None
    photometric: int | None = None
    samples_per_pixel: int | None = None

    if magic == 42:
        ifd_offset = struct.unpack(endian + "I", header[4:8])[0]
        fh.seek(ifd_offset)
        count_bytes = fh.read(2)
        if len(count_bytes) < 2:
            return None
        num_entries = struct.unpack(endian + "H", count_bytes)[0]
        for _ in range(num_entries):
            entry = fh.read(12)
            if len(entry) < 12:
                return None
            tag, field_type, count = struct.unpack(endian + "HHI", entry[:8])
            if count != 1 or tag not in (256, 257, 262, 277):
                continue
            raw_val = entry[8:12]
            if field_type == 1:
                val = raw_val[0]
            elif field_type == 3:
                val = struct.unpack(endian + "H", raw_val[:2])[0]
            elif field_type == 4:
                val = struct.unpack(endian + "I", raw_val)[0]
            else:
                continue
            if tag == 256:
                width = val
            elif tag == 257:
                height = val
            elif tag == 262:
                photometric = val
            elif tag == 277:
                samples_per_pixel = val
    elif magic == 43:
        if len(header) < 16:
            return None
        offset_size, zero = struct.unpack(endian + "HH", header[4:8])
        if offset_size != 8 or zero != 0:
            return None
        ifd_offset = struct.unpack(endian + "Q", header[8:16])[0]
        fh.seek(ifd_offset)
        count_bytes = fh.read(8)
        if len(count_bytes) < 8:
            return None
        num_entries = struct.unpack(endian + "Q", count_bytes)[0]
        for _ in range(num_entries):
            entry = fh.read(20)
            if len(entry) < 20:
                return None
            tag, field_type, count = struct.unpack(endian + "HHQ", entry[:12])
            if count != 1 or tag not in (256, 257, 262, 277):
                continue
            raw_val = entry[12:20]
            if field_type == 1:
                val = raw_val[0]
            elif field_type == 3:
                val = struct.unpack(endian + "H", raw_val[:2])[0]
            elif field_type == 4:
                val = struct.unpack(endian + "I", raw_val[:4])[0]
            elif field_type == 16:
                val = struct.unpack(endian + "Q", raw_val)[0]
            else:
                continue
            if tag == 256:
                width = val
            elif tag == 257:
                height = val
            elif tag == 262:
                photometric = val
            elif tag == 277:
                samples_per_pixel = val
    else:
        return None

    if not width or not height:
        return None
    color_mode = (
        "grayscale"
        if (photometric in (0, 1) or samples_per_pixel == 1)
        else "RGB"
    )
    return width, height, color_mode


def _parse_image_header(path: Path) -> tuple[int, int, str] | None:
    """Pure-stdlib header-only parser for PNG, JPEG, BMP, WebP, and TIFF.

    Returns ``(width, height, color_mode)`` or ``None`` if unrecognized.
    """
    try:
        with open(path, "rb") as fh:
            header = fh.read(32)
            if len(header) < 2:
                return None
            # PNG
            if len(header) >= 26 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[12:16] == b"IHDR":
                width, height = struct.unpack(">II", header[16:24])
                if width <= 0 or height <= 0:
                    return None
                color_mode = "grayscale" if header[25] in (0, 4) else "RGB"
                return width, height, color_mode
            # JPEG
            if header[:2] == b"\xff\xd8":
                return _parse_jpeg_header(fh)
            # BMP
            if len(header) >= 22 and header[:2] == b"BM":
                dib_size = struct.unpack("<I", header[14:18])[0]
                if dib_size == 12:
                    width, height = struct.unpack("<HH", header[18:22])
                elif dib_size >= 40 and len(header) >= 26:
                    width, raw_h = struct.unpack("<ii", header[18:26])
                    height = abs(raw_h)
                else:
                    return None
                if width <= 0 or height <= 0:
                    return None
                return width, height, "RGB"
            # WebP
            if len(header) >= 30 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
                chunk = header[12:16]
                if chunk == b"VP8 " and header[23:26] == b"\x9d\x01\x2a":
                    raw_w, raw_h = struct.unpack("<HH", header[26:30])
                    width, height = raw_w & 0x3FFF, raw_h & 0x3FFF
                elif chunk == b"VP8L" and header[20] == 0x2F:
                    bits = struct.unpack("<I", header[21:25])[0]
                    width = (bits & 0x3FFF) + 1
                    height = ((bits >> 14) & 0x3FFF) + 1
                elif chunk == b"VP8X":
                    width = int.from_bytes(header[24:27], "little") + 1
                    height = int.from_bytes(header[27:30], "little") + 1
                else:
                    return None
                if width <= 0 or height <= 0:
                    return None
                return width, height, "RGB"
            # TIFF (classic LE/BE and BigTIFF LE/BE)
            if header[:2] in (b"II", b"MM"):
                return _parse_tiff_header(fh, header)
    except OSError:
        return None
    return None


def _image_header_info(path: Path) -> tuple[int, int, str]:
    """Read ``(width, height, color_mode)`` header-only, falling back to OpenCV."""
    parsed = _parse_image_header(path)
    if parsed is not None:
        return parsed
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IngestError(f"failed to read image dimensions: {path}")
    h, w = img.shape[:2]
    return int(w), int(h), detect_color_mode(img)


def _image_size(path: Path) -> tuple[int, int]:
    """Header-only image size read (pure stdlib with OpenCV fallback; never PIL)."""
    width, height, _ = _image_header_info(path)
    return width, height


def _header_color_mode(path: Path) -> str:
    """Best-effort header-only color mode without decoding pixels or requiring the file."""
    if not path.is_file():
        return "RGB"
    parsed = _parse_image_header(path)
    return parsed[2] if parsed is not None else "RGB"


# --- COCO adapter -----------------------------------------------------------


def _coco_class_map(categories: list[dict]) -> tuple[dict[int, str], dict[int, int]]:
    """COCO category ids (possibly sparse) → contiguous 0-based SATI indices,
    ordered by ascending COCO id."""
    ordered = sorted(categories, key=lambda c: c["id"])
    class_map = {index: cat["name"] for index, cat in enumerate(ordered)}
    remap = {cat["id"]: index for index, cat in enumerate(ordered)}
    return class_map, remap


def _ingest_coco_data(
    data: dict,
    path: Path,
    split: str,
    image_root: Path | None,
    remap: dict[int, int],
    class_map: dict[int, str],
) -> tuple[list[IngestedFrame], list[IngestedAnnotation]]:
    if image_root is None:
        image_root = path.parent
    frames = []
    for img in data.get("images", []):
        source_path = (image_root / img["file_name"]).resolve()
        frames.append(
            IngestedFrame(
                fullframe_id=str(img["id"]),
                source_uri=str(source_path),
                width=int(img["width"]),
                height=int(img["height"]),
                # Header-only color_mode keeps pre-resolve dataset_hash consistent
                # without pixel decoding; materialize_frame verifies pixels on read.
                color_mode=_header_color_mode(source_path),
                dataset_split=split,
            )
        )
    annotations = []
    for ann in data.get("annotations", []):
        cat_id = ann["category_id"]
        if cat_id not in remap:
            raise IngestError(
                f"{path}: annotation {ann['id']} references unknown category_id {cat_id}"
            )
        class_id = remap[cat_id]
        x, y, w, h = ann["bbox"]
        annotations.append(
            IngestedAnnotation(
                fullframe_id=str(ann["image_id"]),
                ann_id=int(ann["id"]),
                class_id=class_id,
                class_name=class_map[class_id],
                bbox_xyxy=(float(x), float(y), float(x + w), float(y + h)),
            )
        )
    return frames, annotations


def ingest_coco(
    source_path: Path | str,
    *,
    default_split: str = "training",
    image_root: Path | str | None = None,
) -> IngestedDataset:
    """Ingest COCO: a single annotation JSON, or a directory holding per-split
    files named ``training.json`` / ``validation.json`` / ``holdout.json``.

    COCO ``xywh`` becomes half-open ``xyxy`` here and never appears again.
    ``file_name`` entries resolve against ``image_root`` (``data.image_root``)
    when given, else each annotation file's own directory.
    """
    source_path = Path(source_path)
    if image_root is not None:
        image_root = Path(image_root)
        if not image_root.is_dir():
            raise IngestError(f"data.image_root is not a directory: {image_root}")
    per_split_files: list[tuple[Path, str]]
    if source_path.is_dir():
        per_split_files = [
            (source_path / f"{split}.json", split)
            for split in SPLITS
            if (source_path / f"{split}.json").is_file()
        ]
        if not per_split_files:
            raise IngestError(
                f"no {'{training,validation,holdout}'}.json found in {source_path}"
            )
    elif source_path.is_file():
        per_split_files = [(source_path, default_split)]
    else:
        raise IngestError(f"COCO source not found: {source_path}")

    parsed_splits: list[tuple[Path, str, dict]] = []
    all_categories: dict[int, str] = {}
    for path, split in per_split_files:
        data = json.loads(path.read_text())
        for cat in data.get("categories", []):
            existing = all_categories.get(cat["id"])
            if existing is not None and existing != cat["name"]:
                raise IngestError(
                    f"category id {cat['id']} means '{existing}' and '{cat['name']}' "
                    "in different split files"
                )
            all_categories[cat["id"]] = cat["name"]
        parsed_splits.append((path, split, data))

    class_map, remap = _coco_class_map(
        [{"id": cat_id, "name": name} for cat_id, name in all_categories.items()]
    )

    frames: list[IngestedFrame] = []
    annotations: list[IngestedAnnotation] = []
    for path, split, data in parsed_splits:
        f, a = _ingest_coco_data(data, path, split, image_root, remap, class_map)
        frames.extend(f)
        annotations.extend(a)

    seen: dict[str, str] = {}
    for frame in frames:
        if frame.fullframe_id in seen:
            raise IngestError(f"duplicate fullframe_id '{frame.fullframe_id}' across inputs")
        seen[frame.fullframe_id] = frame.dataset_split

    return IngestedDataset(
        frames=tuple(frames), annotations=tuple(annotations), class_map=class_map
    )


# --- YOLO adapter -----------------------------------------------------------


def _yolo_label_path(image_path: Path) -> Path:
    """Map an image path to its companion YOLO label ``.txt`` path.

    Replaces the rightmost path component equal to ``"images"`` with
    ``"labels"``, avoiding substring corruption when ancestor directories
    contain ``"images"``. Falls back to a sibling ``labels/`` directory.
    """
    parts = list(image_path.parent.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            return Path(*parts) / f"{image_path.stem}.txt"
    return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def ingest_yolo(source_path: Path | str) -> IngestedDataset:
    """Ingest a YOLO tree via its ``data.yaml`` (path to the file or its dir).

    ``train``/``val``/``test`` keys map to training/validation/holdout.
    Normalized ``cxcywh`` label rows become absolute half-open ``xyxy``.
    Frames are identified by image filename stem (must be dataset-unique).
    """
    import yaml

    source_path = Path(source_path)
    yaml_path = source_path / "data.yaml" if source_path.is_dir() else source_path
    if not yaml_path.is_file():
        raise IngestError(f"data.yaml not found at {yaml_path}")
    spec = yaml.safe_load(yaml_path.read_text())

    names = spec.get("names")
    if isinstance(names, dict):
        class_map = {int(k): str(v) for k, v in sorted(names.items(), key=lambda kv: int(kv[0]))}
    elif isinstance(names, list):
        class_map = dict(enumerate(str(n) for n in names))
    else:
        raise IngestError(f"{yaml_path}: 'names' must be a list or index→name mapping")

    root = Path(spec.get("path", yaml_path.parent))
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()

    frames: list[IngestedFrame] = []
    annotations: list[IngestedAnnotation] = []
    ann_id = 0
    for key, split in _YOLO_SPLIT_KEYS.items():
        images_entry = spec.get(key)
        if images_entry is None:
            continue
        images_dir = Path(images_entry)
        if not images_dir.is_absolute():
            images_dir = (root / images_dir).resolve()
        if not images_dir.is_dir():
            raise IngestError(f"{yaml_path}: '{key}' directory not found: {images_dir}")
        for image_path in sorted(images_dir.iterdir()):
            if image_path.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            frame_id = image_path.stem
            if any(f.fullframe_id == frame_id for f in frames):
                raise IngestError(f"duplicate fullframe_id '{frame_id}' across YOLO splits")
            width, height, color_mode = _image_header_info(image_path)
            frames.append(
                IngestedFrame(
                    fullframe_id=frame_id,
                    source_uri=str(image_path.resolve()),
                    width=width,
                    height=height,
                    color_mode=color_mode,
                    dataset_split=split,
                )
            )
            label_path = _yolo_label_path(image_path)
            if not label_path.is_file():
                continue  # negative frame: no annotations
            for line in label_path.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                class_id = int(parts[0])
                if class_id not in class_map:
                    raise IngestError(f"{label_path}: class id {class_id} not in names")
                cx, cy, w, h = (float(v) for v in parts[1:5])
                annotations.append(
                    IngestedAnnotation(
                        fullframe_id=frame_id,
                        ann_id=ann_id,
                        class_id=class_id,
                        class_name=class_map[class_id],
                        bbox_xyxy=(
                            (cx - w / 2) * width,
                            (cy - h / 2) * height,
                            (cx + w / 2) * width,
                            (cy + h / 2) * height,
                        ),
                    )
                )
                ann_id += 1
    return IngestedDataset(
        frames=tuple(frames), annotations=tuple(annotations), class_map=class_map
    )


# --- pixels -----------------------------------------------------------------


def read_image(path: Path | str) -> np.ndarray:
    """Decode stored pixels to RGB uint8 HWC, ignoring EXIF orientation.

    Annotations and header dimensions refer to the stored pixel orientation.
    Grayscale sources come back 3-channel.
    """
    data = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if data is None:
        raise IngestError(f"failed to decode image: {path}")
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def detect_color_mode(image: np.ndarray) -> str:
    """"grayscale" iff single-channel or all RGB channels are identical."""
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] <= 2):
        return "grayscale"
    if (image[..., 0] == image[..., 1]).all() and (image[..., 1] == image[..., 2]).all():
        return "grayscale"
    return "RGB"
