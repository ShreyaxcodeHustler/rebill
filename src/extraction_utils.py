def chunk_ranges(n_words, size):
    """Split n_words word positions into consecutive (start, end) ranges, end exclusive."""
    if size<=0:
        raise ValueError("size must be greater than 0")
    ranges=[]
    for start in range(0,n_words, size):
        end=min(start+size,n_words)
        ranges.append((start, end))
    return ranges

def normalize_boxes(boxes):
    """Clamp every coordinate of every [x0, y0, x1, y1] box to the range 0-1000."""
    normalized_boxes = []
    for box in boxes:
        normalized_box =[min(max(v, 0), 1000) for v in box]
        normalized_boxes.append(normalized_box)
    return normalized_boxes