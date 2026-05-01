import cv2
import time
import mediapipe as mp
import math

class poseDetactor():
    def __init__(self, mode=False, upper_body = False, smooth=True, detectionCon=0.5, trackCon=0.5):

        # We have to write variable self and then we must define the object
        self.mode = mode
        self.upper_body = upper_body
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpPose = mp.solutions.pose
        self.mpDraw = mp.solutions.drawing_utils
        self.pose = self.mpPose.Pose(self.mode, self.upper_body, self.smooth, self.detectionCon, self.trackCon)

    def findPose(self, img, draw=True):
        # Video has its color but we have to write below line for mediapipe
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(imgRGB)
        #print(results.pose_landmarks)
        # The below code is useful to see the marks on body
        if self.results.pose_landmarks:
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)
        return img

    def findPosition(self, img, draw=True):
        self.lmlist = []

        if self.results.pose_landmarks:
            # enumerate use for the count
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                # It depends on us what we want to append
                self.lmlist.append([id, cx, cy])
                #print(self.lmlist)
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255,0,0), cv2.FILLED)
        return self.lmlist


    def findAngle(self, img, p1, p2, p3, draw=True):
        # Get the landmarks
        x1, y1 = self.lmlist[p1][1:]        # we have three value hence we slice after the id number and up to end
        x2, y2 = self.lmlist[p2][1:]
        x3, y3 = self.lmlist[p3][1:]

        # Calculate the angle
        angle = math.degrees(math.atan2(y3-y2, x3-x2) - math.atan2(y1-y2, x1-x2))

        if angle < 0:
            angle += 360

        if draw:
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 3)
            cv2.line(img, (x3, y3), (x2, y2), (255, 255, 255), 3)
            cv2.circle(img, (x1, y1), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x1, y1), 15, (0, 0, 255), 2)
            cv2.circle(img, (x2, y2), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 15, (0, 0, 255), 2)
            cv2.circle(img, (x3, y3), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (x3, y3), 15, (0, 0, 255), 2)
            cv2.putText(img, str(int(angle)), (x2 - 80, y2+50), cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
        return angle

def main():
    # Create a VideoCapture object and read from input file
    # If the input is the camera, pass 0 instead of the video file name
    cap = cv2.VideoCapture('C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/PoseEstimation/slow2.mp4')
    pTime = 0
    detector = poseDetactor()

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


if __name__ == "__main__":
    main()