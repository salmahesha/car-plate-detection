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
def binaryThreshold(img, t=120):
    out = np.zeros_like(img)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            out[i, j] = 255 if img[i, j] > t else 0
    return out

def dilationBlack(img):
    h, w = img.shape
    padded = np.pad(img, 1, constant_values=255)
    out = np.full_like(img, 255)
    for i in range(h):
        for j in range(w):
            if np.min(padded[i:i+3, j:j+3]) == 0:
                out[i, j] = 0
    return out

def erosionBlack(img):
    h, w = img.shape
    padded = np.pad(img, 1, constant_values=255)
    out = np.full_like(img, 255)
    for i in range(h):
        for j in range(w):
            if np.max(padded[i:i+3, j:j+3]) == 0:
                out[i, j] = 0
    return out