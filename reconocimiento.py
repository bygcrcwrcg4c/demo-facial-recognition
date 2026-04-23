import face_recognition
import cv2
import numpy as np
import os
import threading
import mediapipe as mp

ROSTROS_DIR = "rostros"
rostros_conocidos = []
nombres_conocidos = []

for archivo in os.listdir(ROSTROS_DIR):
    if archivo.endswith((".jpg", ".png")):
        ruta = os.path.join(ROSTROS_DIR, archivo)
        imagen = face_recognition.load_image_file(ruta)
        encoding = face_recognition.face_encodings(imagen, model="small")
        if encoding:
            rostros_conocidos.append(encoding[0])
            nombres_conocidos.append(os.path.splitext(archivo)[0].upper())

print(f" {len(nombres_conocidos)} rostros cargados: {nombres_conocidos}")

# MediaPipe face detector — min_detection_confidence filters weak detections
mp_face = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.6)

frame_actual = None
resultados = []
lock = threading.Lock()
frame_event = threading.Event()


def mediapipe_a_ubicaciones(detecciones, h, w):
    """Convert MediaPipe relative bboxes to (top, right, bottom, left) pixel tuples."""
    ubicaciones = []
    for det in detecciones:
        bb = det.location_data.relative_bounding_box
        left   = max(0, int(bb.xmin * w))
        top    = max(0, int(bb.ymin * h))
        right  = min(w, int((bb.xmin + bb.width) * w))
        bottom = min(h, int((bb.ymin + bb.height) * h))
        ubicaciones.append((top, right, bottom, left))
    return ubicaciones


def procesar_frame():
    global frame_actual, resultados

    while True:
        frame_event.wait()
        with lock:
            if frame_actual is None:
                frame_event.clear()
                continue
            frame = frame_actual.copy()
            frame_actual = None
            frame_event.clear()

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipe detection on full-resolution frame
        resultado_mp = mp_face.process(rgb)

        nuevos = []
        if resultado_mp.detections:
            ubicaciones = mediapipe_a_ubicaciones(resultado_mp.detections, h, w)
            encodings = face_recognition.face_encodings(rgb, ubicaciones, model="small")

            for enc, (top, right, bottom, left), det in zip(
                encodings, ubicaciones, resultado_mp.detections
            ):
                nombre = "DESCONOCIDO"
                color = (0, 0, 255)
                confianza = det.score[0]

                if rostros_conocidos:
                    distancias = face_recognition.face_distance(rostros_conocidos, enc)
                    mejor = np.argmin(distancias)
                    if distancias[mejor] < 0.5:
                        nombre = nombres_conocidos[mejor]
                        color = (0, 255, 0)

                nuevos.append((top, right, bottom, left, nombre, color, confianza))

        with lock:
            resultados = nuevos


hilo = threading.Thread(target=procesar_frame, daemon=True)
hilo.start()

video = cv2.VideoCapture(0)
frame_count = 0

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame_count += 1

    with lock:
        if frame_count % 5 == 0 and frame_actual is None:
            frame_actual = frame.copy()
            frame_event.set()

    with lock:
        res_actuales = resultados.copy()

    for (top, right, bottom, left, nombre, color, confianza) in res_actuales:
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom), (right, bottom + 30), color, -1)
        etiqueta = f"{nombre} ({confianza:.0%})"
        cv2.putText(frame, etiqueta, (left + 6, bottom + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    fps = video.get(cv2.CAP_PROP_FPS)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Demo Reconocimiento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
