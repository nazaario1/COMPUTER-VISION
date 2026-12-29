# IMAGE HISTOGRAM ANALYSIS
# Keep this file in the same folder as sunflower.jpg and lynx.jpg.
import os
import cv2
import matplotlib
matplotlib.use("Agg")   # save graphs without pop-up windows
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.abspath(__file__))
results = os.path.join(base, "results")
os.makedirs(results, exist_ok=True)


def save(filename):
    path = os.path.join(results, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print("SAVED:", path)


for name in ["sunflower", "lynx"]:
    image = cv2.imread(os.path.join(base, name + ".jpg"))
    if image is None:
        raise FileNotFoundError(f"Could not read {name}.jpg in {base}")

    resized = cv2.resize(image, (256, 256))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hist_eq = cv2.equalizeHist(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    plt.figure(figsize=(10, 4))
    for channel, colour in enumerate(("blue", "green", "red")):
        hist = cv2.calcHist([resized], [channel], None, [256], [0, 256])
        plt.plot(hist, color=colour, label=colour.title())
    plt.title(f"{name.title()} - RGB Histogram")
    plt.xlabel("Pixel intensity")
    plt.ylabel("Number of pixels")
    plt.legend()
    save(f"{name}_rgb_histogram.png")

    versions = [("Grayscale", gray), ("Equalized", hist_eq), ("CLAHE", clahe)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for col, (title, img) in enumerate(versions):
        axes[0, col].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(f"{name.title()} - {title}")
        axes[0, col].axis("off")
        axes[1, col].hist(img.ravel(), bins=256, range=(0, 256), color="gray")
        axes[1, col].set_xlabel("Pixel intensity")
        axes[1, col].set_ylabel("Number of pixels")
        print(f"{name} {title}: mean={img.mean():.1f} std={img.std():.1f}")
    save(f"{name}_gray_histograms.png")

if hasattr(os, "startfile"):   # opens the folder on Windows
    os.startfile(results)
