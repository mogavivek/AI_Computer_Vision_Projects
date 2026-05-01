import cv2
import time
import faceDetectionModule as fdm

#cap = cv2.VideoCapture(0)
cap = cv2.VideoCapture('C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/PoseEstimation/Confe.mp4')
pTime = 0
detector = fdm.FaceDetector()

while (cap.isOpened()):
    success, img = cap.read()
    img, bboxs = detector.FindFaces(img)


    if success == True:
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 2)
        cv2.imshow("Image", img)
        # Press Q on keyboard to  exit
        if cv2.waitKey(20) & 0xFF == ord('q'):
            break

        # Break the loop
    else:
        break