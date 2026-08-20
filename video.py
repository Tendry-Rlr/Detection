import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
capture = cv2.VideoCapture(0)

while cv2.waitKey(1) != ord("x"):
    _, frame = capture.read()
    result = model(frame)

    cv2.imshow("Detection", result[0].plot())
    cv2.moveWindow("Detection", 1800, 200)

cv2.waitKey(50000)
cv2.release()
cv2.destroyAllWindows()
