## Magic Parser

A Python toolkit to detect Magic cards from images, extract card names using OCR, and resolve them via the Magic API.

Heavily inspired from  [tmikonen repo](https://github.com/tmikonen/magic_card_detector)

The project combines:

* Computer vision (OpenCV, Shapely)
* OCR (EasyOCR)
* Fuzzy string matching (BK-tree + Levenshtein)
* MTG API integration

---

## Features

* Detect card-like rectangles in images
* Crop and rectify detected cards
* Extract card names from card headers using OCR
* Clean and normalize noisy OCR output
* Fuzzy-match card names using a custom Magic dictionary
* Fetch full card metadata from the Magic API
* Visualization utilities for debugging and demos

---

## Installation

```bash
git clone <repo-url>
uv sync
```

---

## Quick Start

```python
from magic_parser import Parser

parser = Parser()

file = "images/Ile.png"

# Detect cards, OCR names, and fetch metadata from Magic API
cards = parser(file)
```

`cards` will contain resolved card objects with metadata (name, id, etc.).

---

## Jupyter Notebook Demo

A ready-to-use notebook is provided to help you explore the pipeline step-by-step.

Open it with:

```bash
jupyter notebook
```

The notebook demonstrates:

* Image loading
* Card detection visualization
* OCR extraction
* Fuzzy matching
* API fetching

---

## Visualizing Detected Cards

You can visualize detected card regions using the built-in Plotly helpers.

```python
from magic_parser.visualization import plot_image

fig = plot_image(img, rectangles=rectangles, texts=card_names)
fig.show()
```

This overlays detected card polygons and parsed names on the image.
![alt text](asset/example.png)
---

## Parser Pipeline Overview

1. **Preprocessing**

   * Resize image
   * CLAHE contrast normalization
   * Gaussian blur

2. **Contour Detection**

   * Grayscale thresholding
   * Adaptive thresholding
   * RGB thresholding

3. **Geometric Filtering**

   * Convex hull computation
   * Minimum rotated rectangles
   * Aspect ratio & area filtering
   * Overlap suppression

4. **OCR Extraction**

   * Crop card headers
   * EasyOCR text extraction
   * Cleaning & normalization

5. **Fuzzy Matching**

   * BK-tree search
   * Weighted Levenshtein distance

6. **API Resolution**

   * Fetch card metadata from Magic API

---

## Example

```python
from magic_parser import Parser
import cv2

parser = Parser()
img_path = "images/Ile.png"

cards = parser(img_path)
for card in cards:
    print(card.name, card.id)
```


---

## Notes

* OCR accuracy depends heavily on image quality.
* Best results are obtained with clear, high-resolution with contrast card photos and cards head should point to top of picture should.

---

## License

MIT License

---