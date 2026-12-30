# IMAGE THRESHOLDING AND SEGMENTATION
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures without pop-up windows
import matplotlib.pyplot as plt

images = {
    "sunflower": r"C:\Users\rhonn\OneDrive\Desktop\Image Thresholding Segmentation\sunflower.jpg",
    "lynx": r"C:\Users\rhonn\OneDrive\Desktop\Image Thresholding Segmentation\lynx.jpg",
}

results = r"C:\Users\rhonn\OneDrive\Desktop\Image Thresholding Segmentation\results"
os.makedirs(results, exist_ok=True)
cv2.setRNGSeed(0)   # makes K-means give the same result each run

for name, image_path in images.items():
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    resized = cv2.resize(image, (256, 256))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Thresholding
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    otsu_t, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive_mean = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
    adaptive_gauss = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

    # Clean the Otsu mask: opening removes specks, closing fills small holes
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    foreground = cv2.bitwise_and(rgb, rgb, mask=mask)

    # K-means color segmentation with 3 clusters
    pixels = resized.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(
        pixels, 3, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    kmeans = centers.astype(np.uint8)[labels.flatten()].reshape(resized.shape)
    kmeans = cv2.cvtColor(kmeans, cv2.COLOR_BGR2RGB)

    panels = [("Original", rgb), ("Grayscale", gray), ("Binary (127)", binary),
              (f"Otsu ({otsu_t:.0f})", otsu), ("Adaptive Mean", adaptive_mean),
              ("Adaptive Gaussian", adaptive_gauss), ("Cleaned Otsu Mask", mask),
              ("Segmented Region", foreground), ("K-means (k=3)", kmeans)]

    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for ax, (title, img) in zip(axes.flat, panels):
        if img.ndim == 3:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")

    fig.suptitle(f"{name.title()} - Thresholding and Segmentation")
    plt.tight_layout()
    path = os.path.join(results, f"{name}_thresholding.png")
    plt.savefig(path, dpi=150)
    plt.close()

    print(f"\n{name}: Otsu threshold = {otsu_t:.0f}")
    for title, img in [("Binary", binary), ("Otsu", otsu), ("Cleaned mask", mask)]:
        print(f"  {title}: {100 * np.count_nonzero(img) / img.size:.1f}% white pixels")
    print("SAVED:", path)

if hasattr(os, "startfile"):   # opens the folder on Windows
    os.startfile(results)