from paddleocr import PaddleOCR
from rapidfuzz import fuzz, process

paddle_reader = PaddleOCR(use_textline_orientation=True, lang="en")
FUZZY_THRESHOLD = 60  # tune this (0–100), higher = stricter match
COVERAGE_THRESHOLD = 0.4


def run_paddle_ocr(img):
    """
    Run PaddleOCR and return plain text lines like EasyOCR's detail=0
    """
    result = paddle_reader.ocr(img, cls=True)
    texts = []
    if not result or not result[0]:
        return texts
    for line in result[0]:
        texts.append(line[1][0])  # line[1][0] = recognized text
    return texts


def ocr_filter(ocr_texts):
    """
    Filter OCR texts to remove very short or irrelevant entries.
    """
    filtered_texts = []
    for text in ocr_texts:
        text = text.lower().strip()
        if len(text) >= 2:
            filtered_texts.append(text)
    return filtered_texts


def fuzzy_match(
    ocr_texts: list[str],
    keywords: list[str],
    fuzzy_th=FUZZY_THRESHOLD,
    cov_th=COVERAGE_THRESHOLD,
):
    """
    Return True if enough keywords from B match OCR texts A.
    """
    matched = 0
    for kw in keywords:
        max_score = process.extractOne(kw, ocr_texts, scorer=fuzz.partial_ratio)
        if max_score and max_score[1] >= fuzzy_th:
            matched += 1
            # print(f"    Directly matched '{kw}' with '{max_score[0]}' (score: {max_score[1]})")
            continue

    coverage = matched / len(keywords) if keywords else 0
    return coverage, coverage >= cov_th
