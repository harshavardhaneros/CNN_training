import matplotlib.pyplot as plt
import numpy as np
import torchvision

from data_loader import trainloader
from data_loader import classes


def imshow(img):
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(
        np.transpose(
            npimg,
            (1, 2, 0),
        )
    )
    plt.show()


if __name__ == "__main__":
    images, labels = next(
        iter(trainloader)
    )

    grid = torchvision.utils.make_grid(
        images
    )

    imshow(grid)

    print(
        "Labels:",
        " ".join(
            classes[
                labels[j]
            ]
            for j in range(4)
        ),
    )
