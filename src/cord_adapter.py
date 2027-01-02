import json

def cord_to_words(ground_truth, width, height):
    """Turn one CORD ground_truth string into (words, boxes, tags) in reading order."""
    rows = {}  # row_id -> words printed on that visual row (CORD lists words by field, not top to bottom)
    for line in json.loads(ground_truth)["valid_line"]:
        for w in line["words"]:
            q = w["quad"]  # four corners in pixels
            xs = [q[f"x{i}"] for i in range(1, 5)]
            ys = [q[f"y{i}"] for i in range(1, 5)]
            # Tag only the amount, not the printed key such as "TOTAL"
            is_total = line["category"] == "total.total_price" and not w["is_key"]
            rows.setdefault(w["row_id"], []).append(
                (w["text"], min(xs), min(ys), max(xs), max(ys), is_total))

    # Pixel -> 0-1000, the same scale as SROIE, clamped
    scale = lambda v, size: max(0, min(1000, int(1000 * v / size)))

    words, boxes, tags = [], [], []
    prev_total = False
    # Rows top to bottom (by average top edge), then words left to right
    for row in sorted(rows.values(), key=lambda r: sum(i[2] for i in r) / len(r)):
        for text, x0, y0, x1, y1, is_total in sorted(row, key=lambda i: i[1]):
            words.append(text)
            boxes.append([scale(x0, width), scale(y0, height), scale(x1, width), scale(y1, height)])
            tags.append(("I-TOTAL" if prev_total else "B-TOTAL") if is_total else "O")
            prev_total = is_total
    return words, boxes, tags