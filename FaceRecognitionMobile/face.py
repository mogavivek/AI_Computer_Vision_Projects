import cv2
import numpy as np
import pickle

######################################
# First run faces-train and then after this file
######################################

face_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_frontalface_alt2.xml")
eye_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_eye.xml")
smile_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_frontalcatface.xml")


# Implementing recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainner.yml")

labels = {"person_name": 1}
with open("labels.pickle", 'rb') as f:
    og_labels =  pickle.load(f)
    labels = {v:k for k,v in og_labels.items()}

cap = cv2.VideoCapture(0)
#cap = cv2.VideoCapture("http://192.168.0.30:8080/video")
wCam, hCam = 640, 480
cap.set(3, wCam)
cap.set(4, hCam)

while True:
    success, img = cap.read()
    cv2.imshow("Image", img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.5, minNeighbors=5)
    for (x, y, w, h) in faces:
        #print(x, y, w, h)
        roi_gray = gray[y:y+h, x:x+h]       # Region of interest (roi) = gray[ycord_start, ycord_end]
        roi_color = img[y:y + h, x:x + h]

        # Recognizer    -   deep learned model predict keras tensorflow pytorch scikit learn
        id_, conf = recognizer.predict(roi_gray)
        if conf>=50:# and conf <= 85:
            print(id_)
            print(labels[id_])
            font = cv2.FONT_HERSHEY_PLAIN
            name = labels[id_]
            color = (255, 255, 255)
            stroke = 2
            cv2.putText(img, name, (x, y), font, 3, color, stroke, cv2.LINE_AA)
            eyes = eye_cascade.detectMultiScale(roi_gray)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

            smile = smile_cascade.detectMultiScale(roi_gray)
            for (sx, sy, sw, sh) in smile:
                cv2.rectangle(roi_color, (sx, sy), (sx+sw, sy+sh), (255, 0, 0), 2)

        # If you want to save the image
        img_item = "my_image.png"
        cv2.imwrite(img_item, roi_gray)

        # For rectangle
        color = (255, 0, 0)     # BGR 0-255
        stroke = 2
        end_cord_x = x + w
        end_cord_y = y + h
        cv2.rectangle(img, (x, y), (end_cord_x, end_cord_y), color, stroke)

    cv2.imshow("Image", img)
    key = cv2.waitKey(1)
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()