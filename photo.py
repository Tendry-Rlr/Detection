import cv2
from ultralytics import YOLO

path = "images/"
photo = cv2.imread(path  + "embouteillage.jpeg")

model = YOLO("yolov8n.pt")
result = model(photo)

cv2.imshow("Dectection", result[0].plot())
cv2.moveWindow("Dectection", 1800, 200)

cv2.waitKey(5000)
cv2.destroyAllWindows()
