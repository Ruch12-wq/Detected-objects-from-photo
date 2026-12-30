from pathlib import Path

import cv2
import numpy as np

project_dir = Path(__file__).resolve().parent
model_dir = project_dir / "models"
image = cv2.imread(str(project_dir / "image_for_detection.png"))

if image is None:
    raise FileNotFoundError(
        f"Could not read input image: {project_dir / 'image_for_detection.png'}"
    )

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
#__________________________________________________

# gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

# blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# edges = cv2.Canny(blurred, 50, 150)

# kernel = np.ones((5,5), np.uint8)
# edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

# contours, _ = cv2.findContours(edges,
#                                cv2.RETR_EXTERNAL,
#                                cv2.CHAIN_APPROX_SIMPLE
#                                )

# result = image.copy()

# for contour in contours:
#     if cv2.contourArea(contour) < 1000:
#         continue

#     x, y, w, h = cv2.boundingRect(contour)

#     cv2.rectangle(
#         result,
#         (x, y),
#         (x + w, y + h),
#         (0, 0, 255),
#         2
#     )

# cv2.imshow("Edges", edges)
# cv2.imshow("Detected objects", result)

# cv2.waitKey(0)
# cv2.destroyAllWindows()

#__________________________________________________

if not hasattr(cv2.dnn, "readNetFromDarknet"):
    raise RuntimeError(
        f"This script loads Darknet .cfg/.weights files, but OpenCV {cv2.__version__} "
        "does not provide readNetFromDarknet. Install the project dependencies with "
        "`python -m pip install -r requirements.txt` to use OpenCV 4.x."
    )

config_path = model_dir / "yolov4-tiny.cfg"
weights_path = model_dir / "yolov4-tiny.weights"
classes_path = model_dir / "coco.names"
missing_files = [
    path for path in (config_path, weights_path, classes_path) if not path.is_file()
]
if missing_files:
    missing = ", ".join(str(path) for path in missing_files)
    raise FileNotFoundError(
        f"Required YOLO model files are missing: {missing}. "
        f"See {model_dir / 'README.md'} for setup instructions."
    )

net = cv2.dnn.readNetFromDarknet(str(config_path), str(weights_path))

with classes_path.open(encoding="utf-8") as file:
    classes = file.read().splitlines()

model = cv2.dnn_DetectionModel(net)

model.setInputParams(
    size=(410,410),
    scale=1/255,
    swapRB=True
)

class_ids, scores, boxes = model.detect(
    image,
    confThreshold=0.35,
    nmsThreshold=0.4
)

target_classes = {
    "person": (0, 255, 0),
    "car": (255, 0, 0),
    "aeroplane": (0, 165, 255)
}
display_names = {"aeroplane": "airplane"}

count = {
    display_names.get(name, name): 0 for name in target_classes
}

for class_id, score, box in zip(
    class_ids, scores, boxes
):
    name = classes[int(class_id)]

    if name not in target_classes:
        continue

    display_name = display_names.get(name, name)
    x, y, w, h, = box
    color = target_classes[name]

    count[display_name] += 1

    lable = f"{display_name}: {score:.1%}"

    cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

    cv2.putText(
        image,
        lable,
        (x, max(y-10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

    print(lable, box)

print("Obj count:", count)

cv2.imwrite(str(project_dir / "detected_obj.png"), image)
cv2.waitKey(0)
