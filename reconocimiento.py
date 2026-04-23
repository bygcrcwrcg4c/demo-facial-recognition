import face_recognition
import cv2
import numpy as np
import os
import threading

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


frame_actual = None
resultados = []
lock = threading.Lock()
frame_event = threading.Event()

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

        small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

        ubicaciones = face_recognition.face_locations(rgb_small, model="hog")
        encodings = face_recognition.face_encodings(rgb_small, ubicaciones, model="small")

        nuevos = []
        for enc, (top, right, bottom, left) in zip(encodings, ubicaciones):
            nombre = "DESCONOCIDO"
            color = (0, 0, 255)

            if rostros_conocidos:
                distancias = face_recognition.face_distance(rostros_conocidos, enc)
                mejor = np.argmin(distancias)
                if distancias[mejor] < 0.5:
                    nombre = nombres_conocidos[mejor]
                    color = (0, 255, 0)

            nuevos.append((top*4, right*4, bottom*4, left*4, nombre, color))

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

    for (top, right, bottom, left, nombre, color) in res_actuales:
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom), (right, bottom + 30), color, -1)
        cv2.putText(frame, nombre, (left + 6, bottom + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    fps = video.get(cv2.CAP_PROP_FPS)
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow("Demo Reconocimiento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()