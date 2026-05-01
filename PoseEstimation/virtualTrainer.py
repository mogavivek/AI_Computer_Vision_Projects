import cv2
import time
import numpy as np
import PoseModule as pm

cap = cv2.VideoCapture("VirtualTrainer/curls.mp4")
detector = pm.poseDetactor()
count = 0
dir = 0
pTime = 0


while True:
    success, img = cap.read()
    img = cv2.resize(img, (1280, 720))
    #img = cv2.imread("C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/PoseEstimation/VirtualTrainer/test.jpg")
    img = detector.findPose(img, False)     # We are focusing on just three points hence I remove the other lines
    lmList = detector.findPosition(img, False)
    #print(lmList)
    if len(lmList) != 0:
        # Right Arm
        #detector.findAngle(img, 12, 14, 16)     # I used for the right hand
        # Left Arm
        angle = detector.findAngle(img, 11, 13, 15)
        per = np.interp(angle, (220, 305), (0, 100))        # We are puting the max and min value of angle
        bar = np.interp(angle, (220, 310), (650, 100))
        print(angle, per)

        # Check for the dumbbell curls (means it is counting how many time we pull up the dumbbell)
        # If he will not do perfectly means it will not reach to 100 then it will not add 0.5

        color = (255, 0, 255)
        if per == 100:
            color = (0, 255, 0)
            if dir == 0:
                count += 0.5
                dir = 1

        if per == 0:
            color = (0, 255, 0)
            if dir == 1:
                count += 0.5
                dir = 0

        print(count)

        # This is for our bar
        cv2.rectangle(img, (1100, 100), (1175, 650), (0, 255, 0), 3)
        cv2.rectangle(img, (1100, int(bar)), (1175, 650), color, cv2.FILLED)
        cv2.putText(img, f'{int(per)}%', (1100, 75), cv2.FONT_HERSHEY_PLAIN, 4, color, 4)

        # This is for curl(set) count
        cv2.rectangle(img, (0, 450), (250, 720), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, str(int(count)), (45, 670), cv2.FONT_HERSHEY_PLAIN, 15, (255, 0, 0), 25)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img, str(int(fps)), (100, 100), cv2.FONT_HERSHEY_PLAIN, 5, (255, 0, 0), 5)
    cv2.imshow("Image", img)
    cv2.waitKey(1)
