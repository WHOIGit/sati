"""COCO/YOLO ingestion adapters and split semantics (DESIGN-DOC-v1 §4, §4.6)."""

import json
import struct
import sys

import cv2
import numpy as np
import pytest

from sati.io import (
    IngestError,
    _image_size,
    apply_split_override,
    detect_color_mode,
    ingest_coco,
    ingest_yolo,
    load_split_toml,
    read_image,
)


def _write_coco(path, image_ids, category_ids=(1, 3)):
    data = {
        "images": [
            {"id": i, "file_name": f"img{i}.png", "width": 640, "height": 480}
            for i in image_ids
        ],
        "annotations": [
            {
                "id": 100 + i,
                "image_id": i,
                "category_id": category_ids[0],
                "bbox": [10.0, 20.0, 30.0, 40.0],  # xywh
            }
            for i in image_ids
        ],
        "categories": [
            {"id": category_ids[0], "name": "ring"},
            {"id": category_ids[1], "name": "spiral"},
        ],
    }
    path.write_text(json.dumps(data))


def test_coco_single_file_xyxy_and_remap(tmp_path):
    _write_coco(tmp_path / "anns.json", [7, 9])
    ds = ingest_coco(tmp_path / "anns.json")
    assert [f.fullframe_id for f in ds.frames] == ["7", "9"]  # canonicalized to str
    assert all(f.dataset_split == "training" for f in ds.frames)
    # sparse COCO ids (1, 3) remap to contiguous 0-based, ordered by COCO id
    assert ds.class_map == {0: "ring", 1: "spiral"}
    ann = ds.annotations[0]
    assert ann.class_id == 0 and ann.class_name == "ring"
    assert ann.bbox_xyxy == (10.0, 20.0, 40.0, 60.0)  # xywh → xyxy
    assert ds.frames[0].source_uri.endswith("img7.png")


def test_coco_explicit_image_root(tmp_path):
    _write_coco(tmp_path / "anns.json", [1])
    images = tmp_path / "elsewhere"
    images.mkdir()
    ds = ingest_coco(tmp_path / "anns.json", image_root=images)
    assert ds.frames[0].source_uri == str((images / "img1.png").resolve())
    with pytest.raises(IngestError, match="image_root is not a directory"):
        ingest_coco(tmp_path / "anns.json", image_root=tmp_path / "nope")


def test_coco_per_split_directory(tmp_path):
    _write_coco(tmp_path / "training.json", [1])
    _write_coco(tmp_path / "validation.json", [2])
    ds = ingest_coco(tmp_path)
    splits = {f.fullframe_id: f.dataset_split for f in ds.frames}
    assert splits == {"1": "training", "2": "validation"}


def test_coco_duplicate_frame_across_splits_rejected(tmp_path):
    _write_coco(tmp_path / "training.json", [1])
    _write_coco(tmp_path / "validation.json", [1])
    with pytest.raises(IngestError, match="duplicate fullframe_id"):
        ingest_coco(tmp_path)


def test_coco_conflicting_category_names_rejected(tmp_path):
    _write_coco(tmp_path / "training.json", [1])
    data = json.loads((tmp_path / "training.json").read_text())
    data["categories"][0]["name"] = "not-ring"
    data["images"] = [{"id": 2, "file_name": "img2.png", "width": 10, "height": 10}]
    data["annotations"] = []
    (tmp_path / "validation.json").write_text(json.dumps(data))
    with pytest.raises(IngestError, match="category id 1"):
        ingest_coco(tmp_path)


def test_coco_multi_split_omitted_category_uses_global_remap(tmp_path):
    _write_coco(tmp_path / "training.json", [1], category_ids=(1, 3))
    val_data = {
        "images": [{"id": 2, "file_name": "img2.png", "width": 640, "height": 480}],
        "annotations": [
            {
                "id": 202,
                "image_id": 2,
                "category_id": 3,
                "bbox": [5.0, 6.0, 20.0, 30.0],
            }
        ],
        # validation split only declares the second category
        "categories": [{"id": 3, "name": "spiral"}],
    }
    (tmp_path / "validation.json").write_text(json.dumps(val_data))

    ds = ingest_coco(tmp_path)
    assert ds.class_map == {0: "ring", 1: "spiral"}
    for ann in ds.annotations:
        assert ds.class_map[ann.class_id] == ann.class_name
    val_ann = next(a for a in ds.annotations if a.fullframe_id == "2")
    assert val_ann.class_id == 1
    assert val_ann.class_name == "spiral"


def test_split_toml_and_override(tmp_path):
    _write_coco(tmp_path / "anns.json", [1, 2, 3])
    ds = ingest_coco(tmp_path / "anns.json")
    toml = tmp_path / "splits.toml"
    toml.write_text('training = ["1"]\nvalidation = ["2"]\n')
    split_map = load_split_toml(toml)
    with pytest.warns(UserWarning, match="'3' absent from split file"):
        frames = apply_split_override(ds.frames, split_map)
    assert {f.fullframe_id: f.dataset_split for f in frames} == {
        "1": "training",
        "2": "validation",
    }


def test_split_toml_accepts_image_filenames(tmp_path):
    _write_coco(tmp_path / "anns.json", [1, 2])
    ds = ingest_coco(tmp_path / "anns.json")
    toml = tmp_path / "splits.toml"
    toml.write_text('training = ["img1.png"]\nvalidation = ["img2.png"]\n')
    frames = apply_split_override(ds.frames, load_split_toml(toml))
    assert {f.fullframe_id: f.dataset_split for f in frames} == {
        "1": "training",
        "2": "validation",
    }


def test_split_toml_unknown_id_is_error(tmp_path):
    _write_coco(tmp_path / "anns.json", [1])
    ds = ingest_coco(tmp_path / "anns.json")
    toml = tmp_path / "splits.toml"
    toml.write_text('training = ["1", "999"]\n')
    with pytest.raises(IngestError, match="999"):
        apply_split_override(ds.frames, load_split_toml(toml))


def test_split_toml_duplicate_id_is_error(tmp_path):
    toml = tmp_path / "splits.toml"
    toml.write_text('training = ["1"]\nvalidation = ["1"]\n')
    with pytest.raises(IngestError, match="appears in both"):
        load_split_toml(toml)


def test_split_toml_unknown_key_is_error(tmp_path):
    toml = tmp_path / "splits.toml"
    toml.write_text('train = ["1"]\n')  # must be 'training'
    with pytest.raises(IngestError, match="unknown split keys"):
        load_split_toml(toml)


def _write_yolo_tree(root):
    for split, stem in (("train", "a"), ("val", "b")):
        img_dir = root / "images" / split
        lbl_dir = root / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        cv2.imwrite(str(img_dir / f"{stem}.png"), np.zeros((100, 200, 3), np.uint8))
        (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames:\n  0: ring\n  1: spiral\n"
    )


def test_yolo_ingest(tmp_path):
    _write_yolo_tree(tmp_path)
    ds = ingest_yolo(tmp_path / "data.yaml")
    assert ds.class_map == {0: "ring", 1: "spiral"}
    splits = {f.fullframe_id: f.dataset_split for f in ds.frames}
    assert splits == {"a": "training", "b": "validation"}
    frame_a = next(f for f in ds.frames if f.fullframe_id == "a")
    assert (frame_a.width, frame_a.height) == (200, 100)
    ann = next(a for a in ds.annotations if a.fullframe_id == "a")
    # cxcywh (0.5, 0.5, 0.2, 0.4) on 200×100 → xyxy (80, 30, 120, 70)
    assert ann.bbox_xyxy == pytest.approx((80.0, 30.0, 120.0, 70.0))
    assert ann.class_name == "ring"


def test_yolo_negative_frame(tmp_path):
    _write_yolo_tree(tmp_path)
    img_dir = tmp_path / "images" / "train"
    cv2.imwrite(str(img_dir / "neg.png"), np.zeros((50, 50, 3), np.uint8))
    ds = ingest_yolo(tmp_path)  # directory form
    assert "neg" in {f.fullframe_id for f in ds.frames}
    assert not [a for a in ds.annotations if a.fullframe_id == "neg"]


def test_yolo_ancestor_directory_with_images_substring(tmp_path):
    project_root = tmp_path / "my_images_project"
    _write_yolo_tree(project_root)
    ds = ingest_yolo(project_root / "data.yaml")
    assert len(ds.frames) == 2
    assert len(ds.annotations) == 2
    assert {a.fullframe_id for a in ds.annotations} == {"a", "b"}


def test_yolo_ingest_without_pil_across_formats(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    # Distinct non-square dims across PNG, JPEG, TIFF, BMP, WebP
    samples = [
        ("p_rgb", ".png", np.full((100, 160, 3), (10, 20, 30), np.uint8), "RGB"),
        ("p_gray", ".png", np.full((90, 140), 77, np.uint8), "grayscale"),
        ("j_rgb", ".jpg", np.full((80, 120, 3), (10, 40, 90), np.uint8), "RGB"),
        ("j_gray", ".jpeg", np.full((70, 110), 55, np.uint8), "grayscale"),
        ("t_rgb", ".tif", np.full((60, 130, 3), (15, 25, 35), np.uint8), "RGB"),
        ("t_gray", ".tiff", np.full((50, 150), 99, np.uint8), "grayscale"),
        ("b_rgb", ".bmp", np.full((44, 88, 3), (12, 34, 56), np.uint8), "RGB"),
        ("w_rgb", ".webp", np.full((66, 96, 3), (11, 22, 33), np.uint8), "RGB"),
    ]
    for stem, ext, arr, _mode in samples:
        assert cv2.imwrite(str(img_dir / f"{stem}{ext}"), arr)
        (lbl_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n")

    (tmp_path / "data.yaml").write_text(
        "path: .\ntrain: images/train\nnames:\n  0: ring\n"
    )
    ds = ingest_yolo(tmp_path)
    frames_by_id = {f.fullframe_id: f for f in ds.frames}
    for stem, _ext, arr, expected_mode in samples:
        frame = frames_by_id[stem]
        assert (frame.width, frame.height) == (arr.shape[1], arr.shape[0])
        assert frame.color_mode == expected_mode

    # Also verify big-endian TIFF header parsing directly (MM + SHORT/LONG tags 256/257)
    be_tiff = tmp_path / "big_endian.tif"
    # Header: MM, magic=42, IFD offset=8; IFD: 2 entries (256=321 SHORT, 257=123 LONG)
    payload = (
        b"MM"
        + struct.pack(">HI", 42, 8)
        + struct.pack(">H", 2)
        + struct.pack(">HHIHH", 256, 3, 1, 321, 0)
        + struct.pack(">HHII", 257, 4, 1, 123)
        + struct.pack(">I", 0)
    )
    be_tiff.write_bytes(payload)
    assert _image_size(be_tiff) == (321, 123)


@pytest.mark.parametrize("orientation", range(2, 9))
def test_read_image_ignores_exif_orientation(tmp_path, orientation):
    # Insert a minimal EXIF APP1 segment without adding a Pillow dependency.
    bgr = np.zeros((24, 48, 3), np.uint8)
    bgr[:12, :24] = (20, 80, 220)
    bgr[12:, 24:] = (180, 40, 10)
    original = tmp_path / "original.jpg"
    assert cv2.imwrite(str(original), bgr)
    jpeg = original.read_bytes()
    tiff = (
        b"II"
        + struct.pack("<HIH", 42, 8, 1)
        + struct.pack("<HHIHH", 274, 3, 1, orientation, 0)
        + struct.pack("<I", 0)
    )
    exif = b"Exif\x00\x00" + tiff
    tagged = tmp_path / "tagged.jpg"
    tagged.write_bytes(jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:])

    decoded = read_image(tagged)
    assert _image_size(tagged) == (48, 24)
    assert decoded.shape == (24, 48, 3)
    np.testing.assert_array_equal(decoded, read_image(original))


def test_read_image_and_color_mode(tmp_path):
    bgr = np.zeros((10, 10, 3), np.uint8)
    bgr[..., 0] = 255  # blue in BGR
    cv2.imwrite(str(tmp_path / "img.png"), bgr)
    rgb = read_image(tmp_path / "img.png")
    assert rgb[0, 0].tolist() == [0, 0, 255]  # blue lands in the R-last slot
    assert detect_color_mode(rgb) == "RGB"
    assert detect_color_mode(np.full((5, 5, 3), 7, np.uint8)) == "grayscale"
    with pytest.raises(IngestError):
        read_image(tmp_path / "missing.png")
