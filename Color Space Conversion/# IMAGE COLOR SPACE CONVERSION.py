# IMAGE COLOR SPACE CONVERSION
import os
import cv2
import matplotlib
matplotlib.use("Agg")   # save figures without pop-up windows
import matplotlib.pyplot as plt

images = {
    "sunflower": r"C:\Users\rhonn\OneDrive\Desktop\IMAGE COLOR SPACE CONVERSION\sunflower.jpg",
    "lynx": r"C:\Users\rhonn\OneDrive\Desktop\IMAGE COLOR SPACE CONVERSION\lynx.jpg",
}

results = r"C:\Users\rhonn\OneDrive\Desktop\IMAGE COLOR SPACE CONVERSION\results"
os.makedirs(results, exist_ok=True)

for name, image_path in images.items():
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read {image_path}")

    resized = cv2.resize(image, (256, 256))   # OpenCV loads images as BGR
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)

    h, s, v = cv2.split(hsv)
    l, a, b = cv2.split(lab)

    # Each row shows one color space
    rows = [
        [("RGB", rgb), ("Grayscale", gray), None],
        [("HSV - Hue", h), ("HSV - Saturation", s), ("HSV - Value", v)],
        [("LAB - Lightness", l), ("LAB - A (green-red)", a), ("LAB - B (blue-yellow)", b)],
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for r, row in enumerate(rows):
        for c, item in enumerate(row):
            axes[r, c].axis("off")
            if item is None:
                continue
            title, img = item
            if img.ndim == 3:
                axes[r, c].imshow(img)
            else:
                top = 179 if title == "HSV - Hue" else 255   # OpenCV hue is 0-179
                axes[r, c].imshow(img, cmap="gray", vmin=0, vmax=top)
            axes[r, c].set_title(title)

    fig.suptitle(f"{name.title()} - Color Space Conversion")
    plt.tight_layout()
    path = os.path.join(results, f"{name}_color_spaces.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print("SAVED:", path)

if hasattr(os, "startfile"):   # opens the folder on Windows
    os.startfile(results)