from ultralytics import YOLO
import cv2

MODEL = "/home/ilef/pfe_final/11m.pt"
model = YOLO(MODEL)
cap   = cv2.VideoCapture(0)

print("Camera demarree — appuie Q pour quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur camera")
        break

    results = model(frame, conf=0.5, verbose=False)
    frame_annote = results[0].plot()
    
    defauts  = results[0].boxes
    conforme = len(defauts) == 0
    statut   = "CONFORME" if conforme else f"DEFAUT: {results[0].names[int(defauts[0].cls[0])]}"
    print(f">>> {statut} ({len(defauts)} detection)")

    cv2.imshow("Detection Defaut Jean", frame_annote)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()