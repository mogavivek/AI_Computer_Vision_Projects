import cv2
import numpy as np
import handtracking_module as htm


cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)
detector = htm.handDetector(detectionCon=0.8)
colorR = (255, 0, 255)

cx, cy, w, h = 100, 100, 200, 200

class DragRec():
    def __init__(self, posCenter, size=[200, 200]):
        self.posCenter = posCenter
        self.size = size

    def update(self, cursor):
        cx, cy = self.posCenter
        w, h = self.size

        # If the index finger tip is in the rectangle region
        if cx - w // 2 < cursor[0] < cx + w // 2 and cy - h // 2 < cursor[1] < cy + h // 2:  # Writing for both x and y coordinates
            colorR = (0, 255, 0)  # We have to always defined at starting
            self.posCenter = cursor

rectList = []
for x in range(5):
    rectList.append(DragRec([x*250+150, 150]))

while True:
    success, img = cap.read()

    img = cv2.flip(img, 1)      # Use to mirror the image, means make it in perfect direction
    img = detector.findHands(img)
    lmList, _ = detector.findPosition(img)

    # if our finger is in right position of rectangle then it will change color and with two finger it will click and we can drag it
    if len(lmList) != 0:
        l, _, _ = detector.findDistance(8, 12, img)
        print(l)
        if l<30:
            cursor = lmList[8][1:]      # Index finger tip land mark
            # Call the update here
            for rect in rectList:
                rect.update(cursor)

    # Draw Solid color
    #    for rect in rectList:
    #        cx, cy = rect.posCenter
    #        w, h = rect.size

    #       cv2.rectangle(img, (cx-w//2, cy-h//2), (cx+w//2, cy+h//2), colorR, cv2.FILLED)

    # Draw transparency
    imgNew = np.zeros_like(img, np.uint8)
    for rect in rectList:
        cx, cy = rect.posCenter
        w, h = rect.size
        cv2.rectangle(imgNew, (cx-w//2, cy-h//2), (cx+w//2, cy+h//2), colorR, cv2.FILLED)

    out = img.copy()
    alpha = 0.1
    mask = imgNew.astype(bool)
    print(mask.shape)
    out[mask] = cv2.addWeighted(img, alpha, imgNew, 1 - alpha, 0)[mask]

    cv2.imshow("Image", out)
    cv2.waitKey(1)