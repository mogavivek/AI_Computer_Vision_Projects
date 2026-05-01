# We can do as a webcame also but problem is frame rate, hence video is better for understanding
import cv2
import time
import mediapipe as mp

cap = cv2.VideoCapture(0)
# cap = cv1.VideoCapture('C:/Users/vivek/PycharmProjects/Vivekcode/Computer-Vision/PoseEstimation/slow2.mp4')
pTime = 0

mpFaceDetection = mp.solutions.face_detection
mpDraw = mp.solutions.drawing_utils
faceDetection = mpFaceDetection.FaceDetection(0.75)


while (cap.isOpened()):
    success, img = cap.read()

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = faceDetection.process(imgRGB)
    print(results)

    # sometime there will be multiple faces
    if results.detections:
        for id, detection in enumerate(results.detections):

            mpDraw.draw_detection(img, detection)
            #print(id, detection)
            #print(detection.score)
            #print(detection.location_data.relative_bounding_box)
            bboxC = detection.location_data.relative_bounding_box
            ih, iw, ic = img.shape
            bbox = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                   int(bboxC.width * iw), int(bboxC.height * ih)

            cv2.rectangle(img, bbox, (255,0,255), 2)
            # We will put the score
            cv2.putText(img, f'{int(detection.score[0]*100)}%', (bbox[0], bbox[1]-20), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

    if success == True:
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (20,70), cv2.FONT_HERSHEY_PLAIN, 3, (255,0,0), 2)
        cv2.imshow("Image", img)
        # Press Q on keyboard to  exit
        if cv2.waitKey(20) & 0xFF == ord('q'):
            break

        # Break the loop
    else:
        break