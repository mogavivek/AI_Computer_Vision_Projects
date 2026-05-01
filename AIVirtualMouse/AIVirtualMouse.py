import cv2
import numpy as np
import handtracking_module as htm
import time
import autopy

##############################
wCam, hCam = 640, 480
framrR =50 # Frame Reduction
smoothening = 7         # Means we sill choose the random value and trial and error
#############################


cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
pTime = 0

# The below value use to smoothen the mouse movement
plocX, plocY = 0, 0
clocX, clocY = 0, 0

detector = htm.handDetector(maxHands=1)
wSrn, hSrn = autopy.screen.size()
print(wSrn, hSrn)


while True:

    # 1. Find the hand landmarks
    success, img = cap.read()
    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)

    # 2. Get the tip of the index and middle finger
    if len(lmList) != 0:
        x1, y1 = lmList[8][1:]
        x2, y2 = lmList[12][1:]

        #print(x1, y1, x2, y2)

        # 3. Check which fingers are up
        fingers = detector.fingersUp()
        #print(fingers)
        cv2.rectangle(img, (framrR, framrR), (wCam - framrR, hCam - framrR), (255, 0, 255), 2)  # This is useful to reach perfectly hand and cursor everywhere
        # 4. Only index finger : Moving Mode
        if fingers[1] == 1 and fingers[2] == 0:

            # 5. Convert the Coordinates
            x3 = np.interp(x1, (framrR, wCam-framrR), (0, wSrn))
            y3 = np.interp(y1, (framrR, hCam-framrR), (0, hSrn))
            # 6. Smoothen values
            clocX = plocX + (x3 - plocX) / smoothening
            clocY = plocY + (y3 - plocY) / smoothening

            # 7. Move the mouse
            autopy.mouse.move(wSrn-x3, y3)      # Here, wSrn-x3 wrote because we have to move cursor accordingly
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            plocX, plocY = clocX, clocY

        # 8. Both Index and middle finger are up then it is in: clicking mode
        if fingers[1] == 1 and fingers[2] == 1:
            # 9. Find distance between fingers
            length, img, lineInfo = detector.findDistance(8, 12, img)
            print(length)

            # 10. Click mouse if distance is short
            if length < 30:
                cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)    # Here, lineInfo[4] = cx, lineInfo[5] = cy
                autopy.mouse.click()



    # 11. Frame rate
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img, str(int(fps)), (20, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
    # 12. Display
    cv2.imshow("Image", img)
    cv2.waitKey(1)


