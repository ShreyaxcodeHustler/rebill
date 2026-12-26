from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from labels import to_bio, LABEL2ID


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

def per_field_report(y_true, y_pred):
    """Strict entity-level precision/recall/F1 per field, plus micro-averaged 'overall'."""
    raw=classification_report(y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True)
    result={}
    for key, m in raw.items():
        if key in ("macro avg", "weighted avg"):
            continue
        name="overall" if key=="micro avg" else key 
        result[name]={
             "precision": float(m["precision"]),
            "recall": float(m["recall"]),
            "f1": float(m["f1-score"]),
            "support": int(m["support"]),
        }
    return result
def align_labels(word_ids, word_labels):
    """One label per sub-token: the word's label on its first sub-token, -100 elsewhere."""
    out=[]
    prev=None
    for w in word_ids:
        if w is None:
            out.append(-100)
        elif w!=prev:
            out.append(word_labels[w])
        else:
            out.append(-100)
        prev=w
    return out
def make_chunks(words, bboxes, tag_ids, tag_names, size=150):
    """Split one receipt into chunks of <= size words, with clamped boxes and label ids."""
    chunks=[]
    for (s,e) in chunk_ranges(len(words),size):
        bio = to_bio(tag_names, tag_ids[s:e])   # per chunk, so a split span restarts with B-
        chunks.append({
            "words": words[s:e],
            "boxes": normalize_boxes(bboxes[s:e]),
            "labels": [LABEL2ID[b] for b in bio],
        })
    return chunks

def decode_predictions(pred_ids, label_ids, id2label):
    """Drop positions whose label is -100; map ids to label strings, one list per chunk."""
    if len(pred_ids) != len(label_ids):
        raise ValueError("pred_ids and label_ids must have the same number of chunks")
    y_true, y_pred = [], []
    for p_row, l_row in zip(pred_ids, label_ids):
        if len(p_row) != len(l_row):
            raise ValueError("a prediction row and its label row differ in length")
        y_true.append([id2label[l] for p, l in zip(p_row, l_row) if l != -100])
        y_pred.append([id2label[p] for p, l in zip(p_row, l_row) if l != -100])
    return y_true, y_pred