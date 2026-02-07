from functools import lru_cache
from typing import cast
import easyocr
import numpy as np

from magic_parser.clean_str import clean


@lru_cache
def get_ai_reader():
    return easyocr.Reader(["fr", "en"])


class OCR:
    """
    Callable OCR processor with confidence filtering and text cleaning.

    Parameters
    ----------
    threshold : float, optional
        Minimum confidence score required for a detected text to be included
        in the output. Defaults to 0.1.

    Notes
    -----
    - Detected numeric-only tokens are discarded.
    - Text lines are sorted by horizontal position before processing.
    - Output tokens are cleaned
    """
    def __init__(self, threshold: float = 0.1) -> None:
        self._ai_reader: easyocr.Reader = get_ai_reader()
        self.threshold = threshold

    def __call__(self, image: np.ndarray):
        """
        Extract and clean text from an image.

        Parameters
        ----------
        image : np.ndarray
            Input image array (e.g., OpenCV image).

        Returns
        -------
        str
            A space-separated string of cleaned text tokens with confidence
            above the threshold. Returns an empty string if no valid text is found.
        """
        texts: list[tuple[np.ndarray, str, float]] = cast(
            list[tuple[np.ndarray, str, float]], self._ai_reader.readtext(image)
        )
        texts = sorted(texts, key=lambda x: np.mean(x[0], axis=1)[0])
        texts = [i for i in texts if not i[1].isnumeric()]
        if not texts:
            return ""
        confident_text = " ".join(
            [text for _, text, score in texts if score > self.threshold]
        )
        cleaned = cast(list[str], [clean(i) for i in confident_text.strip().split(" ")])
        return " ".join(cleaned)
