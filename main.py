import cv2
import numpy as np

image = cv2.imread("image_for_detection.png")

# hog = cv2.HOGDescriptor()
# hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# (humans, _) = hog.detectMultiScale(image, winStride=(10,10), padding=(32,32), scale=1.1)

# print(f"N of humans detected: {len(humans)}")

# for (x, y, w, h) in humans:
#     pad_w, pad_h = int(0.15 * w), int(0.01 * h)
#     cv2.rectangle(image, (x + pad_w, y + pad_h), 
#                   (x + w - pad_w, y + h - pad_h), (0, 255, 0), 2)

# cv2.imshow("Image", image)
# cv2.watKey(0)
# cv2.destroyAllWindows()

gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

blurred = cv2.GaussianBlur(gray, (5, 5), 0)

edges = cv2.Canny(blurred, 50, 150)

kernel = np.ones((5,5), np.uint8)
edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(edges,
                               cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE
                               )

result = image.copy()

for contour in contours:
    if cv2.contourArea(contour) < 1000:
        continue

    x, y, w, h = cv2.boundingRect(contour)

    cv2.rectangle(
        result,
        (x, y),
        (x + w, y + h),
        (0, 0, 255),
        2
    )

cv2.imshow("Edges", edges)
cv2.imshow("Detected objects", result)

cv2.waitKey(0)
cv2.destroyAllWindows()