import cv2
import os
from img_enh.utils import *

img = cv2.imread(r"F:\RRU_life\birthday25\IMG-20251005-WA0052.jpg") # replace with your image
os.makedirs("outputs", exist_ok=True)

# Apply enhancements
bright = adjust_brightness_contrast(img)
gauss = gaussian_blur(img)
median = median_blur(img)
bilateral = bilateral_filter(img)
sharp = sharpen_image(img)
gamma = gamma_correction(img)

# Save outputs
cv2.imwrite("outputs/brightness_contrast.jpg", bright)
cv2.imwrite("outputs/gaussian.jpg", gauss)
cv2.imwrite("outputs/median.jpg", median)
cv2.imwrite("outputs/bilateral.jpg", bilateral)
cv2.imwrite("outputs/sharpen.jpg", sharp)
cv2.imwrite("outputs/gamma.jpg", gamma)

print("✅ Image enhancement completed. Check outputs/ folder")
