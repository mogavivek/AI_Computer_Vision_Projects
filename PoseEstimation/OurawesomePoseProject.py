import cv2
import time
import PoseModule as pm

cap = cv2.VideoCapture('C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/PoseEstimation/dance.mp4')
pTime = 0
detector = pm.poseDetactor()

# Check if camera opened successfully
if (cap.isOpened() == False):
    print("Error opening video stream or file")

while (cap.isOpened()):
    # Capture frame-by-frame
    success, img = cap.read()
    detector.findPose(img)
    lmlist = detector.findPosition(img, draw=False)
    # For below like particular point video should run in proper manner means point should show by starting, hence to run every video I used the if command
    if len(lmlist) != 0:
        print(lmlist[14])
        cv2.circle(img, (lmlist[14][1], lmlist[14][2]), 10, (0,0,255), cv2.FILLED)
    if success == True:
        # The frame rate is high hence we have to write below code
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (70, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
        # Display the resulting frame
        cv2.imshow('Frame', img)

        # Press Q on keyboard to  exit
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    # Break the loop
    else:
        break

# When everything done, release the video capture object
cap.release()

# Closes all the frames
cv2.destroyAllWindows()
