import cv2
import time

cap = cv2.VideoCapture("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/car-pede-detection.mp4")
car_classifier = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_car.xml")
body_classifier = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_fullbody.xml")

def detect(gray, img):
    car = car_classifier.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in car:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)

    body = body_classifier.detectMultiScale(gray, 1.2, 3)
    for (bx, by, bw, bh) in body:
        cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
    return img

while True:

    time.sleep(0.005)
    success, img = cap.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    canvas = detect(gray, img)
    cv2.imshow("Video", canvas)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()