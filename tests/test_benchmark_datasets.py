"""Public-dataset loader: label mapping and conversion, tested without downloading anything."""

import io
import json

import pytest

from benchmark.datasets import convert_cord, cord_label, dataset_path, parse_amount
from benchmark.run import main


def test_parse_amount():
    assert parse_amount("60,000") == 60000.0
    assert parse_amount("1.346.000") == 1346000.0
    assert parse_amount("Rp 12.500") == 12500.0
    assert parse_amount("10.5") == 10.5
    assert parse_amount("") is None and parse_amount(None) is None


def test_cord_label_maps_total_tax_and_items():
    gt = {"gt_parse": {"menu": [{"nm": "Tea", "price": "10,000"}, {"nm": "Cake", "price": "25,000"}],
                       "sub_total": {"subtotal_price": "35,000", "tax_price": "3,500"},
                       "total": {"total_price": "38,500"}}}
    assert cord_label(gt) == ({"total_amount": 38500.0, "vat_amount": 3500.0}, 2)


def test_cord_label_single_item_dict_and_missing_tax():
    gt = {"gt_parse": {"menu": {"nm": "Rice", "price": "9,000"}, "total": {"total_price": "9,000"}}}
    assert cord_label(gt) == ({"total_amount": 9000.0}, 1)  # unannotated VAT is not scored


def _png() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (40, 60), "white").save(buf, "PNG")
    return buf.getvalue()


def test_convert_cord_writes_pdfs_and_labels(tmp_path):
    rows = [{"image": {"bytes": _png()}, "ground_truth": json.dumps(gt)} for gt in (
        {"gt_parse": {"menu": [{"nm": "Tea"}], "total": {"total_price": "5,000"}}},
        {"gt_parse": {"menu": [{"nm": "No total"}]}},  # skipped: nothing to score
        {"gt_parse": {"menu": [{"nm": "Cake"}], "total": {"total_price": "7,000"}}},
    )]
    assert convert_cord(rows, tmp_path / "cord", limit=None) == 2
    labels = json.loads((tmp_path / "cord" / "labels.json").read_text())
    assert [entry["file"] for entry in labels] == ["cord_0001.pdf", "cord_0002.pdf"]
    assert labels[1]["truth"] == {"total_amount": 7000.0} and labels[0]["verified"] is True
    assert (tmp_path / "cord" / "cord_0001.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "cord" / "LICENSE.txt").exists()


def test_unprepared_dataset_explains_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="benchmark.datasets cord"):
        dataset_path("cord", root=tmp_path)


def test_dataset_and_corpus_are_exclusive():
    with pytest.raises(SystemExit):
        main(["--dataset", "cord", "--corpus", "x"])
