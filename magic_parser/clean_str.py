import re
import unicodedata

import pandas as pd

from typing import cast
import pandas as pd

from functools import lru_cache
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import string


def render_letter(letter):
    """
    Render a single character into a grayscale image.

    Parameters
    ----------
    letter : str
        A single character to render.

    Returns
    -------
    np.ndarray
        A 64x64 grayscale image containing the rendered character.
    """
    img = np.zeros((64, 64), np.uint8)
    font = cv2.FONT_ITALIC
    cv2.putText(img, letter, (5, 50), font, 1.8, 255, 2, cv2.LINE_AA)
    return img


@lru_cache
def get_letter_confusion_infos(letters: str = string.ascii_lowercase):
    """
    Compute visual similarity scores between letters.

    Letters are rendered using OpenCV and compared using SSIM to estimate
    how visually similar two characters are. This is useful for OCR
    post-processing and typo correction.

    Parameters
    ----------
    letters : str, optional
        Set of characters to compare. Defaults to lowercase ASCII letters.

    Returns
    -------
    dict[str, float]
        A dictionary mapping character pairs (e.g., "ab") to similarity scores
        in the range [0, 1], where higher values indicate greater visual similarity.

    Notes
    -----
    Additional mappings are added for accented characters (é, è, à, ô, î)
    by reusing similarity scores from their closest ASCII counterparts.
    """
    out: dict[str, float] = {}
    for a in letters:
        ia = render_letter(a)
        for b in letters:
            ib = render_letter(b)
            score = float(cast(float, ssim(ia, ib)))
            out[a + b] = score
            out[b + a] = score
    for loolike, b in zip("eeaol", "éèàôi"):
        for a in letters:
            if a != loolike:
                s = out[loolike + a]
            else:
                s = 0.9999
            out[a + b] = s
            out[b + a] = s
    return out


def clean(x: str, return_na_uncessful=False):
    """
    Normalize and clean a text string.

    The function:
    - Converts text to lowercase
    - Removes accents and diacritics
    - Removes non-alphabetic characters
    - Collapses extra whitespace

    Parameters
    ----------
    x : str
        Input string to clean.
    return_na_uncessful : bool, optional
        If True, returns pandas.NA when input is empty or NaN.
        Otherwise returns an empty string. Defaults to False.

    Returns
    -------
    str or pandas.NA
        Cleaned text string or NA depending on `return_na_uncessful`.
    """
    if not x or pd.isna(x):
        return "" if not return_na_uncessful else pd.NA
    x = x.lower()
    # Remove accents (é → e, ç → c, etc.)
    x = unicodedata.normalize("NFKD", x)
    x = x.encode("ascii", "ignore").decode("ascii")
    x = re.sub(r"[^a-z\s]", "", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x
