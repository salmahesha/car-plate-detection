import numpy as np
import matplotlib.pyplot as plt
import os
def convertRGBToGrayscale(img):
    gray_img = np.zeros((img.shape[0], img.shape[1]))

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            R = img[i][j][0]
            G = img[i][j][1]
            B = img[i][j][2]

            gray = 0.299 * R + 0.587 * G + 0.114 * B
            gray_img[i][j] = gray

    return gray_img

def gaussian(img, kernel=3):
    kernel_matrix = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ]) / 16

    pad = kernel // 2
    padded_img = np.pad(img, pad, mode='constant')

    nonNoisyImg = np.zeros_like(img)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):

            region = padded_img[i:i+kernel, j:j+kernel]

            nonNoisyImg[i, j] = np.sum(region * kernel_matrix)

    return nonNoisyImg


# Median
def median(img, kernel=3):
    pad = kernel // 2
    padded_img = np.pad(img, pad, mode='constant')

    nonNoisyImg = np.zeros_like(img)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):

            region = padded_img[i:i+kernel, j:j+kernel]

            nonNoisyImg[i, j] = np.median(region)

    return nonNoisyImg
def sobel(img):

    if len(img.shape) == 3:
        img  = convertRGBToGrayscale(img)

    # Sobel kernels
    Gx_kernel = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    Gy_kernel = np.array([
        [ 1,  2,  1],
        [ 0,  0,  0],
        [-1, -2, -1]
    ])

    h, w = img.shape
    padded = np.pad(img, 1, mode='constant')

    result = np.zeros((h, w))

    for i in range(h):
        for j in range(w):

            region = padded[i:i+3, j:j+3]

            gx = np.sum(region * Gx_kernel)
            gy = np.sum(region * Gy_kernel)

            result[i, j] = np.sqrt(gx**2 + gy**2)

    return result


def histogram(img , filename):

    if len(img.shape) == 3:
        img = convertRGBToGrayscale(img)

    hist = np.zeros(256)

    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            pixel = int(img[i, j])
            hist[pixel] += 1

    plt.figure()
    plt.title("Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")

    plt.plot(hist)

    path = os.path.join("processed", f"histogram_{filename}.png")
    plt.savefig(path)
    plt.close()

    return path
def binaryThreshold(gray_image, threshold_value=120):

    binary_image = np.zeros_like(gray_image)

    for row in range(gray_image.shape[0]):
        for col in range(gray_image.shape[1]):

            pixel_value = gray_image[row, col]

            if pixel_value > threshold_value:
                binary_image[row, col] = 255
            else:
                binary_image[row, col] = 0

    return binary_image

def dilationBlack(binary_image):

    kernel = np.ones((3,3))

    padded_image = np.pad(binary_image, 1, constant_values=255)

    dilated_image = np.full_like(binary_image, 255)

    for row in range(binary_image.shape[0]):
        for col in range(binary_image.shape[1]):

            region = padded_image[row:row+3, col:col+3]

            if np.min(region) == 0:
                dilated_image[row, col] = 0

    return dilated_image

def erosionBlack(binary_image):

    kernel = np.ones((3,3))

    padded_image = np.pad(binary_image, 1, constant_values=255)

    eroded_image = np.full_like(binary_image, 255)

    for row in range(binary_image.shape[0]):
        for col in range(binary_image.shape[1]):

            region = padded_image[row:row+3, col:col+3]

            if np.max(region) == 0:
                eroded_image[row, col] = 0

    return eroded_image
def connectedComponents(binary_image):

    visited = np.zeros_like(binary_image)
    components = []

    rows, cols = binary_image.shape

    directions = [
        (-1,0), (1,0),
        (0,-1), (0,1)
    ]

    for row in range(rows):
        for col in range(cols):

            if binary_image[row, col] == 255 and visited[row, col] == 0:

                stack = [(row, col)]
                visited[row, col] = 1
                current_component = []

                while stack:

                    r, c = stack.pop()
                    current_component.append((r, c))

                    for dx, dy in directions:

                        nr, nc = r + dx, c + dy

                        if (
                            0 <= nr < rows and
                            0 <= nc < cols and
                            binary_image[nr, nc] == 255 and
                            visited[nr, nc] == 0
                        ):
                            visited[nr, nc] = 1
                            stack.append((nr, nc))

                components.append(current_component)

    return components