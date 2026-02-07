from logging import getLogger
from pathlib import Path
from typing import cast
import cv2 as cv
import pandas as pd
import numpy as np
from tqdm import tqdm
from magic_parser.detector import MagicCardDetector
from magic_parser.getter import MagicDictionary
from magic_parser.ocr import OCR
from magic_parser.visu import add_rectangles, plot_image


class Parser:
    def __init__(self) -> None:
        self.ocr = OCR(0.05)
        self.detector = MagicCardDetector()
        self.client = MagicDictionary()

    def __call__(self, img_path: str | Path, rotate: int | None = None):
        img = self.load_image(img_path, rotate)

        # detection
        getLogger().debug("Contour detection of cards")
        cropped = self.detector.get_image_heads(img)
        getLogger().debug(f"nb candidates = len({cropped})")

        # ocr-isation
        text = [self.ocr(crop) for crop in tqdm(cropped, desc="OCR of cropped images")]

        # confrontation with existing cards and magic api
        return self.client.get_from_api(text)

    @staticmethod
    def load_image(img_path: str | Path, rotate: int | None = None) -> np.ndarray:
        img: np.ndarray = cast(np.ndarray, cv.imread(img_path))
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        if rotate is not None:
            img = cv.rotate(img, rotate)
        return img

    def get_plotly_fig(
        self,
        img_path: str | Path,
        rotate: int | None = None,
        plot_uncessful: bool = True,
        max_w: int = 1000,
    ):
        img = self.load_image(img_path, rotate)
        # detection
        getLogger().debug("Contour detection of cards")
        cropped = self.detector.get_image_heads(img)
        rectangles = self.detector.detect(img)
        getLogger().debug(f"nb candidates = len({cropped})")

        # ocr-isation
        text = [self.ocr(crop) for crop in tqdm(cropped, desc="OCR of cropped images")]
        # confrontation with existing cards and magic api
        df_names = self.client.find_name_id(text)

        names = df_names["name"]
        ids = df_names["mid"]

        failure = [i for i, el in enumerate(names) if not el or pd.isna(el)]
        success = [i for i in range(len(names)) if not i in failure]

        w, h = img.shape[:2]
        ratio = max(w, h) / max_w

        fig = plot_image(img, ratio)

        rect = [rectangles[i] for i in success]
        text = [
            f"{names[i]} (magic card id = {int(ids[i]) if (ids[i] and not pd.isna(ids[i])) else 'N/A'})"
            for i in success
        ]
        add_rectangles(rect, fig, texts=text, plot_text_in_fig=False)
        if plot_uncessful:
            rect = [rectangles[i] for i in failure]
            text = [
                f"{names[i]} ({int(ids[i]) if (ids[i] and not pd.isna(ids[i])) else 'N/A'})"
                for i in failure
            ]
            add_rectangles(rect, fig, color="red", texts=text, plot_text_in_fig=False)
        return fig
