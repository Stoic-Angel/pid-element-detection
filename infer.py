from ultralytics import YOLO
model = YOLO("final/best (1).pt")
model.predict("./dataset/image_2/499.jpg", conf=0.25)