# visualize.py
import matplotlib.pyplot as plt
import numpy as np

def show_images(lr, sr, hr):
    lr = lr.permute(1,2,0).cpu().numpy()
    sr = sr.permute(1,2,0).detach().cpu().numpy()
    hr = hr.permute(1,2,0).cpu().numpy()

    fig, axs = plt.subplots(1,3, figsize=(15,5))
    for ax, img, title in zip(
        axs, [lr, sr, hr], ["Low-Res", "Super-Resolved", "High-Res (GT)"]
    ):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title)
        ax.axis("off")
    plt.show()
