import cv2
import numpy as np

face_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_frontalface_default.xml")
eyes_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_eye.xml")

def detect(gray, img):
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = img[y:y + h, x:x + w]
        eyes = eyes_cascade.detectMultiScale(roi_gray, 1.1, 3)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)
    return img

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    canvas = detect(gray, img)
    cv2.imshow('Video', canvas)
    key = cv2.waitKey(1)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()