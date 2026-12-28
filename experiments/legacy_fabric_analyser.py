
import cv2
import os
import matplotlib.pyplot as plt

image_path = os.path.join(
    os.path.dirname(__file__),
    "../images/fabric.png"
)

image = cv2.imread(image_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

edges = cv2.Canny(gray, 100, 200)

contours, hierarchy = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

largest_contour = max(contours, key=cv2.contourArea)

area = cv2.contourArea(largest_contour)

x, y, w, h = cv2.boundingRect(largest_contour)

aspect_ratio = w / h

image_copy = image.copy()

cv2.rectangle(
    image_copy,
    (x, y),
    (x+w, y+h),
    (255, 0, 0),
    2
)

print("Largest contour area:", area)
print("Aspect ratio:", aspect_ratio)

plt.figure(figsize=(12, 5))

plt.subplot(1,3,1)
plt.imshow(h,cmap="gray")
plt.title("hue")

plt.subplot(1,3,2)
plt.imshow(s,cmap="gray")
plt.title("saturation")

plt.subplot(1,3,3)
plt.imshow(v,cmap="gray")
plt.title("value")

"""
plt.imshow(cv2.cvtColor(image_copy,cv2.COLOR_BGR2HSV))"""
plt.show()

"""plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(image_copy, cv2.COLOR_BGR2RGB))
plt.title("Detected Object")
"""
"""plt.show()
"""