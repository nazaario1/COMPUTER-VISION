# IMAGE SMOOTHING AND NOISE REDUCTION
import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")   # save figures without pop-up windows
import matplotlib.pyplot as plt

images = {
    "sunflower": r"C:\Users\rhonn\OneDrive\Desktop\Image Smoothing and Noise Reduction\sunflower.jpg",
    "lynx": r"C:\Users\rhonn\OneDrive\Desktop\Image Smoothing and Noise Reduction\lynx.jpg",
}

results = r"C:\Users\rhonn\OneDrive\Desktop\Image Smoothing and Noise Reduction\results"
os.makedirs(results, exist_ok=True)
rng = np.random.default_rng(42)   # same noise on every run

for name, image_path in images.items():
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read {image_path}")
    clean = cv2.resize(image, (256, 256))

    # Gaussian noise (standard deviation 25)
    gaussian_noise = np.clip(
        clean + rng.normal(0, 25, clean.shape), 0, 255).astype(np.uint8)

    # Salt-and-pepper noise (5% of pixels)
    salt_pepper = clean.copy()
    chance = rng.random(clean.shape[:2])
    salt_pepper[chance < 0.025] = 0
    salt_pepper[chance > 0.975] = 255

    for label, key, noisy in [("Gaussian Noise", "gaussian", gaussian_noise),
                              ("Salt and Pepper Noise", "saltpepper", salt_pepper)]:
        outputs = [
            ("Mean 5x5", cv2.blur(noisy, (5, 5))),
            ("Gaussian 5x5", cv2.GaussianBlur(noisy, (5, 5), 0)),
            ("Median 5x5", cv2.medianBlur(noisy, 5)),
            ("Bilateral", cv2.bilateralFilter(noisy, 9, 75, 75)),
        ]
        panels = [("Original", clean), (label, noisy)] + outputs

        fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
        for ax, (title, img) in zip(axes.flat, panels):
            if title != "Original":
                title = f"{title}\nPSNR = {cv2.PSNR(clean, img):.2f} dB"
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(title)
            ax.axis("off")

        fig.suptitle(f"{name.title()} - {label}")
        plt.tight_layout()
        path = os.path.join(results, f"{name}_{key}.png")
        plt.savefig(path, dpi=150)
        plt.close()

        print(f"\n{name} - {label}")
        for title, img in [("Noisy", noisy)] + outputs:
            print(f"  {title:14s} PSNR = {cv2.PSNR(clean, img):.2f} dB")
        print("SAVED:", path)

if hasattr(os, "startfile"):   # opens the folder on Windows
    os.startfile(results)