# Code to not display backed running files
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2
(format(torch.__version__))

"""
    1. Reading Tensors directly from Images
"""


from keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()
print(x_train.shape)  # (60000, 28, 28)

# Display the first image
""" plt.imshow(x_train[0], cmap='gray')
    plt.title(f"Label: {y_train[0]}")
    plt.show()
    plt.imshow(x_train[1], cmap='gray')
    plt.title(f"Label: {y_train[1]}")
    plt.show()
    """


img1 = cv2.imread(r"C:\Users\shrey\Desktop\Pytorch\mnist_0.jpg")
img2 = cv2.imread(r"C:\Users\shrey\Desktop\Pytorch\mnist_1.jpg")

img1_gray = cv2.imread(r"C:\Users\shrey\Desktop\Pytorch\mnist_0.jpg", cv2.IMREAD_GRAYSCALE)
img2_gray = cv2.imread(r"C:\Users\shrey\Desktop\Pytorch\mnist_1.jpg", cv2.IMREAD_GRAYSCALE)

# Displaying the images

fig, axs = plt.subplots(1,2,figsize=(10,5))

axs[0].imshow(img1, cmap='gray', interpolation = 'none')
axs[0].set_title("Digit 5 Image")
axs[0].axis('off')

axs[1].imshow(img2, cmap='gray', interpolation = 'none')
axs[1].set_title("Digit 0 Image")
axs[1].axis('off')

plt.show()

#Numpy Array with three channels
print("Image array shape: ", img1.shape)
print(f"Min pixel value: {np.min(img1)} ; Max pixel value: {np.max(img1)}")


print("Gray Image array shape: ", img1_gray.shape)

# Converting images to PyTorch tensors and normalize it
img1_tensor = torch.tensor(img1, dtype=torch.float32) / 255.0
img2_tensor = torch.tensor(img2, dtype=torch.float32) / 255.0

print("Shape of Normalised Digit 5 Tensor: ", img1_tensor.shape)
print(f"Normalised Min pixel value: {torch.min(img1_tensor)} ; Normalised Max pixel value: {torch.max(img1_tensor)}")

plt.imshow(img1_tensor, cmap='gray')
plt.title("Normalised Digit 5 Image")
plt.axis('off')
plt.show()

# Creating Input Batch

batch_tensor = torch.stack([img1_tensor, img2_tensor])
# In Pytorch the forward pass of input images to the model is expected to have a batch_size > 1
print("batch tensor Shape: ", batch_tensor.shape)

"""Additionally in Pytorch, images tenosors typically follow the shape convention [N,C,H,W], unlike tensorflow which follows [N,H,W,C].

Therefore, we need to bring the color Channel to the second dimension. This can be achieved using either torch.view() or torch.permute(). 
"""

batch_input = batch_tensor.permute(0,3,1,2)
print("Batch Tensor shape:", batch_input.shape)


