import os
from pathlib import Path

import cv2
import numpy as np

from backend.filters import (
    convertRGBToGrayscale,
    gaussian,
    sobel,
    binaryThreshold,
    dilationBlack,
    erosionBlack,
    connectedComponents,
)

CHAR_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def euclideanDistance(vec1, vec2):
    return np.sqrt(np.sum((vec1 - vec2) ** 2))


def knnPredict(test_feature, train_features, train_labels, k=3):
    distances = []

    for i in range(len(train_features)):
        dist = euclideanDistance(test_feature, train_features[i])
        distances.append((dist, train_labels[i]))

    distances.sort(key=lambda x: x[0])
    nearest = distances[:k]

    votes = {}
    for _, label in nearest:
        votes[label] = votes.get(label, 0) + 1

    return max(votes, key=votes.get)


def normalizeCharacter(char_img, size=(40, 40)):
    target_h, target_w = size
    src_h, src_w = char_img.shape

    if src_h == 0 or src_w == 0:
        return np.zeros(size, dtype=np.uint8)

    resized = np.zeros(size, dtype=np.uint8)

    for i in range(target_h):
        for j in range(target_w):
            src_i = int(i * src_h / target_h)
            src_j = int(j * src_w / target_w)
            resized[i, j] = char_img[src_i, src_j]

    return resized


def cropPlate(image, plate_region):
    min_row, max_row, min_col, max_col = plate_region
    return image[min_row:max_row, min_col:max_col]


def thresholdPlate(plate_crop):
    gray = convertRGBToGrayscale(plate_crop) if len(plate_crop.shape) == 3 else plate_crop
    return binaryThreshold(gray, threshold_value=128), gray


def selectBestPlate(plate_regions):
    best_region = None
    best_score = -1

    for region in plate_regions:
        min_row, max_row, min_col, max_col = region
        h = max_row - min_row
        w = max_col - min_col

        if h <= 0:
            continue

        area = h * w
        aspect_ratio = w / h
        ratio_score = 1 / (1 + abs(aspect_ratio - 4.0))
        score = area * ratio_score

        if score > best_score:
            best_score = score
            best_region = region

    return best_region


def segmentCharacters(binary_plate):
    plate_h, plate_w = binary_plate.shape

    white_pixels = np.sum(binary_plate == 255)
    black_pixels = np.sum(binary_plate == 0)

    if black_pixels < white_pixels:
        components = connectedComponents(binary_plate)
    else:
        components = connectedComponentsBlack(binary_plate)

    char_regions = []

    for component in components:
        rows = [p[0] for p in component]
        cols = [p[1] for p in component]

        min_row, max_row = min(rows), max(rows)
        min_col, max_col = min(cols), max(cols)

        char_h = max_row - min_row
        char_w = max_col - min_col

        if char_h <= 0 or char_w <= 0:
            continue

        aspect_ratio = char_w / char_h

        passed = (
            plate_h * 0.2 < char_h < plate_h * 2
            and 2 < char_w < plate_w * 0.5
            and 0.1 < aspect_ratio < 2.0
        )

        if passed:
            char_regions.append((min_row, max_row, min_col, max_col))

    char_regions.sort(key=lambda r: r[2])
    return char_regions


def extractCharacters(rgb_image, plate_regions, char_size=(40, 40)):
    all_plates_chars = []
    best_region = selectBestPlate(plate_regions)

    if best_region is None:
        return all_plates_chars

    plate_crop = cropPlate(rgb_image, best_region)
    if plate_crop.size == 0:
        return all_plates_chars

    binary_plate, gray_plate = thresholdPlate(plate_crop)
    char_regions = segmentCharacters(binary_plate)

    normalized_chars = []
    for (r1, r2, c1, c2) in char_regions:
        char_img = binary_plate[r1:r2, c1:c2]
        normalized = normalizeCharacter(char_img, size=char_size)
        normalized_chars.append(
            {
                "image": normalized,
                "bbox": (r1, r2, c1, c2),
            }
        )

    all_plates_chars.append(
        {
            "plate_crop": plate_crop,
            "gray_plate": gray_plate,
            "binary_plate": binary_plate,
            "characters": normalized_chars,
        }
    )

    return all_plates_chars


def detectPlateRegions(original_image, connected_regions):
    image_copy = original_image.copy()
    possible_plates = []

    for region in connected_regions:
        rows = [pixel[0] for pixel in region]
        cols = [pixel[1] for pixel in region]

        min_row = min(rows)
        max_row = max(rows)
        min_col = min(cols)
        max_col = max(cols)

        width = max_col - min_col
        height = max_row - min_row

        if height == 0:
            continue

        aspect_ratio = width / height

        if width > 60 and height > 20 and 2 < aspect_ratio < 6:
            possible_plates.append((min_row, max_row, min_col, max_col))
            cv2.rectangle(image_copy, (min_col, min_row), (max_col, max_row), (0, 255, 0), 2)

    return image_copy, possible_plates


def recognizePlate(characters, train_features, train_labels):
    plate_text = ""

    for char_data in characters:
        char_img = char_data["image"]
        char_img = cv2.resize(char_img, (40, 40))
        feature_vector = char_img.flatten() / 255.0

        predicted_char = knnPredict(feature_vector, train_features, train_labels, k=3)
        plate_text += str(predicted_char)

    return plate_text


def detect_plate(image_path, X_train, y_train):
    img = cv2.imread(image_path)
    if img is None:
        return {"plate_number": "", "image": None, "plate_crop": None}

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = convertRGBToGrayscale(rgb)
    smooth = gaussian(gray)
    edges = sobel(smooth)
    binary = binaryThreshold(edges, 100)
    closed = erosionBlack(dilationBlack(binary))

    comps = connectedComponents(closed)
    vis = rgb.copy()

    best_plate_num = "Not Found"
    max_chars_count = 0
    final_plate_crop = None

    for c in comps:
        rows = [p[0] for p in c]
        cols = [p[1] for p in c]

        r1, r2 = min(rows), max(rows)
        c1, c2 = min(cols), max(cols)

        h = r2 - r1
        w = c2 - c1

        if h == 0:
            continue

        ar = w / h

        if 1.5 < ar < 8 and w > 50 and h > 15:
            cv2.rectangle(vis, (c1, r1), (c2, r2), (0, 255, 0), 2)

            crop = rgb[r1:r2, c1:c2]
            p_gray = convertRGBToGrayscale(crop)
            p_bin = binaryThreshold(p_gray, 120)

            char_comps = connectedComponents(p_bin)
            temp_results = []

            for cc in char_comps:
                cr = [p[0] for p in cc]
                cc_cols = [p[1] for p in cc]

                cr1, cr2 = min(cr), max(cr)
                cc1, cc2 = min(cc_cols), max(cc_cols)

                char_img = p_bin[cr1:cr2, cc1:cc2]

                if char_img.size > 40 and 0.2 < (char_img.shape[1] / char_img.shape[0]) < 1.2:
                    norm = normalizeCharacter(char_img).flatten() / 255.0
                    pred = knnPredict(norm, X_train, y_train)
                    if pred != "?":
                        temp_results.append((cc1, str(pred)))

            if len(temp_results) > max_chars_count:
                max_chars_count = len(temp_results)
                temp_results.sort()
                best_plate_num = "".join([r[1] for r in temp_results])
                final_plate_crop = crop

                cv2.putText(
                    vis,
                    "Target",
                    (c1, r1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 0),
                    2,
                )

    return {
        "plate_number": best_plate_num,
        "image": vis,
        "plate_crop": final_plate_crop if final_plate_crop is not None else np.zeros((10, 10, 3), dtype=np.uint8),
    }