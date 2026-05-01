import cv2

face_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_frontalface_default.xml")
eyes_cascade = cv2.CascadeClassifier("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/haarcascades/haarcascade_eye.xml")

img = cv2.imread("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/FaceRecognitionMobile/Messi.jpg")
#imgs = cv2.resize(img, (840, 840))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(gray, 1.3, 5)

if faces is ():
    print("Face could not detect")

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x,y), (x+w, y+h), (255, 0, 255), 2)
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]
    eyes = eyes_cascade.detectMultiScale(roi_gray)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 255, 0), 2)
        cv2.imshow("img", img)
        cv2.waitKey(0)

cv2.destroyAllWindows()
