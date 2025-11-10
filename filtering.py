import cv2
import numpy as np
from matplotlib import pyplot as plt

# Load the image
img = cv2.imread('image.jpg', cv2.IMREAD_GRAYSCALE)

# --- Low Pass Filter (Smoothing) ---
# Using a 5x5 averaging kernel
kernel_size = 5
low_pass = cv2.blur(img, (kernel_size, kernel_size))

# --- High Pass Filter (Edge Detection) ---
# Original - Low Pass = High Frequency details
high_pass = cv2.subtract(img, low_pass)

# --- Visualization ---
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.title('Original Image')
plt.imshow(img, cmap='gray')

plt.subplot(1, 3, 2)
plt.title('Low-Pass Filtered (Blurred)')
plt.imshow(low_pass, cmap='gray')

plt.subplot(1, 3, 3)
plt.title('High-Pass Filtered (Edges)')
plt.imshow(high_pass, cmap='gray')

plt.show()
