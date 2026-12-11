"""Check evaluator counting and OCR normalization."""

from scripts.evaluate import Label, Score, edit_distance, match


def test_match_counts_each_prediction_once() -> None:
    labels = [
        Label((10, 10, 60, 30), "AB-123", "white", "front", "X"),
        Label((70, 30, 120, 50), "", "black", "front", "X"),
    ]
    predictions = [
        {"bbox": [10, 10, 60, 30], "text": "ab123"},
        {"bbox": [11, 10, 61, 30], "text": "AB123"},
        {"bbox": [70, 30, 120, 50], "text": "A"},
    ]
    links = match(labels, predictions)
    assert links == {0: 0, 1: 2}
    score = Score(fp=1)
    for index, label in enumerate(labels):
        score.record_label(label, predictions[links[index]])
    summary = score.summary()
    assert summary["precision"] == 2 / 3
    assert summary["ocr_exact_match"] == 1
    assert summary["matched_readable"] == 1
    assert edit_distance("AB123", "AB2") == 2
