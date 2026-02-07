from copy import deepcopy
from itertools import product
from typing import Literal, cast

import numpy as np
from shapely import is_ccw
from shapely.geometry.polygon import Polygon
from shapely.affinity import scale

import cv2


def convex_hull_polygon(contour: np.ndarray):
    """
    Compute the convex hull of a contour and return it as a Shapely polygon.

    The contour is simplified using the Douglas–Peucker algorithm before
    polygon construction.

    Parameters
    ----------
    contour : np.ndarray
        OpenCV contour array of shape (N, 1, 2).

    Returns
    -------
    Polygon or None
        Convex hull polygon, or None if fewer than 3 points remain.
    """
    hull: np.ndarray = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    hull = cv2.approxPolyDP(hull, 0.01 * peri, True)
    if hull.shape[0] < 3:
        return
    return Polygon([[x, y] for (x, y) in zip(hull[:, 0, 0], hull[:, 0, 1])])


def get_rectangular_contours(
    contours: list[np.ndarray],
    threshold: float = 0.9,
    aspect_ratio_range: tuple[float, float] = (0.50, 0.85),
):
    """
    Filter contours that are approximately rectangular.

    Each contour is converted to a convex hull, then its minimum rotated
    rectangle is computed and evaluated based on:
    - Area overlap ratio between hull and rectangle
    - Aspect ratio constraints

    Parameters
    ----------
    contours : list[np.ndarray]
        List of OpenCV contours.
    threshold : float, optional
        Minimum ratio between convex hull area and rectangle area.
    aspect_ratio_range : tuple[float, float], optional
        Acceptable range for width/height ratio.

    Returns
    -------
    list[Polygon]
        List of rectangular polygons.
    """
    out: list[Polygon] = []
    for cnt in contours:
        phull = convex_hull_polygon(cnt)
        if phull is None:
            continue
        min_quad: Polygon = cast(Polygon, phull.minimum_rotated_rectangle)
        edge1, edge2 = get_w_h_rectangle(min_quad)
        w, h = min(edge1, edge2), max(edge1, edge2)
        if (
            phull.area / min_quad.area > threshold
            and w / h > aspect_ratio_range[0]
            and w / h < aspect_ratio_range[1]
        ):
            out.append(min_quad)
    return out


def remove_contained_rectangle(rectangles: list[Polygon], threshold=0.98):
    """
    Remove rectangles that are almost fully contained within another rectangle.

    For each intersecting pair, the smaller rectangle is removed if the
    intersection area exceeds a fraction of its area.

    Parameters
    ----------
    rectangles : list[Polygon]
        List of rectangular polygons.
    threshold : float, optional
        Fraction of overlap required to consider a rectangle contained.

    Returns
    -------
    list[Polygon]
        Filtered list of rectangles.
    """
    indexes = list(range(len(rectangles)))
    to_keep = set(indexes)
    for i1, i2 in product(indexes, indexes):
        if i1 == i2 or (not i2 in to_keep) or (not i1 in to_keep):
            continue
        poly1, poly2 = rectangles[i1], rectangles[i2]
        if not poly1.intersects(poly2):
            continue
        intersect_area = poly1.intersection(poly2).area
        if poly1.area > poly2.area:
            if intersect_area > threshold * poly2.area:
                to_keep.remove(i2)
        else:
            if intersect_area > threshold * poly1.area:
                to_keep.remove(i1)
    return [rectangles[i] for i in to_keep]


def get_w_h_rectangle(rectangle: Polygon):
    """
    Compute the width and height of a rectangular polygon.

    Parameters
    ----------
    rectangle : Polygon
        Shapely rectangle polygon.

    Returns
    -------
    tuple[float, float]
        Lengths of the first two edges (width and height, order not guaranteed).
    """
    edge_norms = np.linalg.norm(np.diff(rectangle.exterior.coords, axis=0), axis=1)
    return edge_norms[0], edge_norms[1]


def rescale_rectangles(
    rectangles: list[Polygon], img: np.ndarray, working_image: np.ndarray
):
    """
    Rescale rectangles from a working image resolution back to the original image.

    Parameters
    ----------
    rectangles : list[Polygon]
        Rectangles defined in the working image coordinate system.
    img : np.ndarray
        Original image.
    working_image : np.ndarray
        Resized or transformed working image.

    Returns
    -------
    list[Polygon]
        Rectangles rescaled to the original image coordinates and sorted.
    """
    h_orig, w_orig = img.shape[:2]
    h_res, w_res = working_image.shape[:2]

    sx = w_orig / w_res
    sy = h_orig / h_res
    out: list[Polygon] = []
    for r in rectangles:
        cnt = np.array(r.exterior.coords)[:-1, :]
        cnt[:, 0] *= sx
        cnt[:, 1] *= sy
        out.append(Polygon(cnt))
    return [sort_point_rectangle(i) for i in out]


def sort_point_rectangle(rectangle: Polygon):
    """
    Reorder rectangle vertices starting from the top-left corner.

    The function ensures counter-clockwise orientation and determines the
    top-left vertex based on geometric heuristics, accounting for rotated
    rectangles.

    Parameters
    ----------
    rectangle : Polygon
        Shapely rectangle polygon.

    Returns
    -------
    Polygon
        Polygon with vertices ordered as:
        top-left, top-right, bottom-right, bottom-left.
    """
    if not rectangle.exterior.is_ccw:
        rectangle = rectangle.reverse()
    coords = np.array(rectangle.exterior.coords[:-1])
    _dist = np.linalg.norm(coords, axis=1)

    # first guess true if rectangle not turned more than 45°
    top_left_idx = np.argmin(_dist)

    before_idx = (top_left_idx - 1) % 4
    after_idx = (top_left_idx + 1) % 4

    width = np.linalg.norm(coords[after_idx] - coords[top_left_idx])
    height = np.linalg.norm(coords[top_left_idx] - coords[before_idx])
    if width < height:
        # first guess was right
        pass
    # rectangle is turned more than 45°
    elif (
        coords[before_idx][0] <= coords[top_left_idx][0]
        and coords[after_idx][0] >= coords[top_left_idx][0]
    ):
        # turned more than 45° counter clockwise
        top_left_idx = (top_left_idx - 1) % 4
    else:
        # turned more than 45° clockwise
        top_left_idx = (top_left_idx + 1) % 4
    order = [(i + top_left_idx) % 4 for i in range(4)]
    return Polygon([coords[i] for i in order])


def expand_rectangle(polygon: Polygon, ratio: float) -> Polygon:
    """
    Expand a polygon uniformly around its centroid.

    Parameters
    ----------
    polygon : Polygon
        Input polygon to expand.
    ratio : float
        Expansion ratio (e.g., 0.05 for +5% size increase).

    Returns
    -------
    Polygon
        Scaled polygon expanded from its centroid.
    """
    # Convert percent to scale factor (1.05 for +5%)
    scale_factor = 1 + ratio

    # Scale the polygon from its centroid
    expanded = scale(polygon, xfact=scale_factor, yfact=scale_factor, origin="centroid")

    return expanded


def crop_warp_rectangle(original_img: np.ndarray, rectangle: Polygon):
    """
    Crop and rectify a rectangular region from an image.

    The rectangle is expanded slightly, perspective-transformed, and warped
    into an axis-aligned image patch.

    Parameters
    ----------
    original_img : np.ndarray
        Source image.
    rectangle : Polygon
        Rectangle polygon defining the region of interest.

    Returns
    -------
    np.ndarray
        Cropped and rectified image patch.
    """
    width, height = get_w_h_rectangle(rectangle)
    dst_pts = np.array(
        [
            [0, 0],
            [width, 0],
            [width, height],
            [0, height],
        ],
        dtype=np.float32,
    )

    increased_rect = np.array(expand_rectangle(rectangle, 0.05).exterior.coords).astype(
        np.float32
    )[:-1, :]
    M = cv2.getPerspectiveTransform(increased_rect, dst_pts)
    return cv2.warpPerspective(original_img, M, (int(width), int(height)))


def get_angle(rect: Polygon):
    """
    Compute the rotation angle of a rectangle.

    The angle is measured in degrees between the first edge and the horizontal
    axis.

    Parameters
    ----------
    rect : Polygon
        Rectangle polygon.

    Returns
    -------
    float
        Rotation angle in degrees.
    """
    P0P1 = np.array(rect.exterior.coords[1]) - np.array(rect.exterior.coords[0])
    return np.rad2deg(np.atan2(P0P1[1], P0P1[0]))


def filter_rectangles(
    rectangles: list[Polygon],
    image_area: float,
    thresholds: tuple[float, float],
    thres_angle: float,
):
    """
    Filter rectangles by area ratio and orientation.

    Parameters
    ----------
    rectangles : list[Polygon]
        List of detected rectangles.
    image_area : float
        Total image area used for normalization.
    thresholds : tuple[float, float]
        Minimum and maximum area ratio thresholds.
    thres_angle : float
        Maximum allowed absolute angle (degrees).

    Returns
    -------
    list[Polygon]
        Filtered rectangles satisfying size and angle constraints.
    """
    _rects = [
        rect
        for rect in rectangles
        if (rect.area / image_area) > thresholds[0]
        and (rect.area / image_area) < thresholds[1]
    ]
    return [rect for rect in _rects if abs(get_angle(rect)) < thres_angle]


CONTOURING_MODE = Literal["gray", "rgb", "adaptive", "all"]


class MagicCardDetector:
    """
    Heavily inspired from the Magic: The Gathering card detector.
    https://github.com/tmikonen/magic_card_detector

    This class detects rectangular card-like regions in an image using
    contour extraction.
    """

    def __init__(
        self,
        working_image_size: int = 1000,
        blursizes: list[int] = [9],
        contouring_modes: list[CONTOURING_MODE] = ["adaptive", "gray"],
        card_range_coeffiecient: tuple[float, float] = (0.01, 0.90),
        clahe_clipLimit: float = 2.0,
        clahe_tileGridSize: tuple[int, int] = (8, 8),
        binary_thresh: int = 70,
        C_adaptative_thresh: int = 10,
        thresh_rgb: int = 110,
        head_cropped_ratio: float = 0.25,
        thresh_rectangular_form: float = 0.9,
        threshold_overlap: float = 0.9,
        thres_angle: float = 60,
        aspect_ratio_range: tuple[float, float] = (0.5, 0.85),
    ):
        """
        Initialize the card detector.

        Parameters
        ----------
        working_image_size : int
            Maximum working resolution (smallest image dimension).
        blursizes : list[int]
            Gaussian blur kernel sizes used for multi-scale detection.
        contouring_modes : list[CONTOURING_MODE]
            Segmentation modes to apply.
        card_range_coeffiencient : tuple[float, float]
            Min and max allowed card area ratio relative to image area.
        clahe_clipLimit : float
            CLAHE contrast clip limit.
        clahe_tileGridSize : tuple[int, int]
            CLAHE tile grid size.
        binary_thresh : int
            Threshold for simple grayscale thresholding.
        C_adaptative_thresh : int
            Constant subtracted in adaptive thresholding.
        thresh_rgb : int
            Threshold for RGB channel segmentation.
        head_cropped_ratio : float
            Ratio of card height to crop for the card header.
        thresh_rectangular_form : float
            Convex hull to rectangle area ratio threshold.
        threshold_overlap : float
            Overlap threshold for removing contained rectangles.
        thres_angle : float
            Maximum allowed rectangle rotation angle in degrees.
        aspect_ratio_range : tuple[float, float]
            Acceptable width/height ratio range for detected cards.
        """
        self.maxsize = working_image_size
        self.blursizes = blursizes

        self.threshold_overlap = threshold_overlap
        self.contouring_modes: list[CONTOURING_MODE] = contouring_modes

        self.card_range_coefficient: tuple[float, float] = card_range_coeffiecient
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clipLimit, tileGridSize=clahe_tileGridSize
        )

        self.binary_thresh = binary_thresh
        self.C_adaptative_thresh = C_adaptative_thresh
        self.thresh_rgb = thresh_rgb
        self.head_cropped_ratio = head_cropped_ratio

        self.aspect_ratio_range = aspect_ratio_range
        self.thresh_rectangular_form = thresh_rectangular_form
        self.thres_angle = thres_angle

    def histogram_adjust(self, img: np.ndarray):
        """
        Apply CLAHE contrast enhancement in LAB color space.

        Parameters
        ----------
        img : np.ndarray
            Input BGR image.

        Returns
        -------
        np.ndarray
            Contrast-enhanced BGR image.
        """
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lightness, redness, yellowness = cv2.split(lab)
        corrected_lightness = self.clahe.apply(lightness)
        limg = cv2.merge((corrected_lightness, redness, yellowness))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def adjust_image(self, img: np.ndarray, blursize: int):
        """
        Resize, contrast-adjust, and blur an image.

        Parameters
        ----------
        img : np.ndarray
            Input image.
        blursize : int
            Gaussian blur kernel size.

        Returns
        -------
        np.ndarray
            Preprocessed working image.
        """
        if min(img.shape[0], img.shape[1]) > self.maxsize:
            scalef = self.maxsize / min(img.shape[0], img.shape[1])
            img_resised = cv2.resize(
                img,
                (int(img.shape[1] * scalef), int(img.shape[0] * scalef)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            img_resised = deepcopy(img)
        adjusted = self.histogram_adjust(img_resised)
        working_image = cv2.GaussianBlur(adjusted, (blursize, blursize), 0)

        return working_image

    def contour_image_gray(
        self, working_image: np.ndarray, thresholding="adaptive"
    ) -> list[np.ndarray]:
        """
        Extract contours from a grayscale image.

        Parameters
        ----------
        working_image : np.ndarray
            Input BGR image.
        thresholding : str
            Either "adaptive" or "simple" thresholding.

        Returns
        -------
        list[np.ndarray]
            List of detected contours.
        """
        gray = cv2.cvtColor(working_image, cv2.COLOR_BGR2GRAY)
        if thresholding == "adaptive":
            fltr_size = 1 + 2 * (
                min(working_image.shape[0], working_image.shape[1]) // 20
            )
            thresh = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                fltr_size,
                self.C_adaptative_thresh,
            )
        else:
            _, thresh = cv2.threshold(gray, self.binary_thresh, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            cast(np.ndarray,np.uint8(thresh)), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        return cast(list[np.ndarray],contours)

    def contour_image_rgb(self, working_image: np.ndarray) -> list[np.ndarray]:
        """
        Wrapper for contour extraction methods.

        Parameters
        ----------
        working_image : np.ndarray
            Input image.
        mode : CONTOURING_MODE
            Segmentation mode.

        Returns
        -------
        list[np.ndarray]
            Sorted contours by descending area.
        """
        blue, green, red = cv2.split(working_image)
        blue = self.clahe.apply(blue)
        green = self.clahe.apply(green)
        red = self.clahe.apply(red)
        _, thr_b = cv2.threshold(blue, self.thresh_rgb, 255, cv2.THRESH_BINARY)
        _, thr_g = cv2.threshold(green, self.thresh_rgb, 255, cv2.THRESH_BINARY)
        _, thr_r = cv2.threshold(red, self.thresh_rgb, 255, cv2.THRESH_BINARY)
        contours_b, _ = cv2.findContours(
            cast(np.ndarray,np.uint8(thr_b)), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        contours_g, _ = cv2.findContours(
            cast(np.ndarray,np.uint8(thr_g)), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        contours_r, _ = cv2.findContours(
            cast(np.ndarray,np.uint8(thr_r)), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )  
        contours = cast(list[np.ndarray],contours_b + contours_g + contours_r) # type: ignore
        return contours

    def contour_image(self, working_image: np.ndarray, mode: CONTOURING_MODE = "gray"):
        """
        Extract cropped card header regions from detected cards.

        Parameters
        ----------
        img : np.ndarray
            Input image.

        Returns
        -------
        list[np.ndarray]
            Cropped card header images.
        """
        if mode == "gray":
            contours = self.contour_image_gray(working_image, thresholding="simple")
        elif mode == "adaptive":
            contours = self.contour_image_gray(working_image, thresholding="adaptive")
        elif mode == "rgb":
            contours = self.contour_image_rgb(working_image)
        elif mode == "all":
            contours = self.contour_image_gray(working_image, thresholding="simple")
            contours += self.contour_image_gray(working_image, thresholding="adaptive")
            contours += self.contour_image_rgb(working_image)
        else:
            raise ValueError("Unknown segmentation mode.")
        contours_sorted = sorted(contours, key=cv2.contourArea, reverse=True)
        return contours_sorted

    def get_image_heads(self, img: np.ndarray):
        """
        Extract cropped card header regions from detected cards.

        Parameters
        ----------
        img : np.ndarray
            Input image.

        Returns
        -------
        list[np.ndarray]
            Cropped card header images.
        """
        rectangles = self.detect(img)
        images: list[np.ndarray] = []
        for r in rectangles:
            cropped = crop_warp_rectangle(img, r)
            h = cropped.shape[0]
            images.append(cropped[: int(self.head_cropped_ratio * h), :])
        return images

    def detect(self, img: np.ndarray):
        """
        Detect Magic card candidates in an image.

        The method applies multi-scale preprocessing, contour extraction,
        geometric filtering, and overlap removal to return candidate card
        polygons sorted by distance from the origin.

        Parameters
        ----------
        img : np.ndarray
            Input image.

        Returns
        -------
        list[Polygon]
            List of detected card polygons.
        Example
        -------
        >>> detector = MagicCardDetector()
        >>> rects = detector.detect(cv2.imread("cards.jpg"))
        >>> len(rects)
        3
        """
        rectangles = []
        image_area = img.shape[1] * img.shape[0]
        for blursize, contouring_mode in product(self.blursizes, self.contouring_modes):
            working_image = self.adjust_image(img, blursize)
            contours = self.contour_image(working_image, mode=contouring_mode)
            _rects = get_rectangular_contours(
                contours, self.thresh_rectangular_form, self.aspect_ratio_range
            )
            _rects = rescale_rectangles(_rects, img, working_image)
            _rects = [
                rect
                for rect in _rects
                if (rect.area / image_area) > self.card_range_coefficient[0]
                and (rect.area / image_area) < self.card_range_coefficient[1]
            ]
            _rects = filter_rectangles(
                _rects, image_area, self.card_range_coefficient, self.thres_angle
            )
            rectangles.extend(
                remove_contained_rectangle(_rects, self.threshold_overlap)
            )

        rectangles = remove_contained_rectangle(rectangles, self.threshold_overlap)
        return sorted(
            rectangles, key=lambda rect: np.linalg.norm(np.array(rect.centroid.coords))
        )
