import os
import threading
import urllib.request

import cv2
import face_recognition
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
# Model – se descarga automáticamente si no existe en el directorio
# ---------------------------------------------------------------------------
MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)

if not os.path.exists(MODEL_PATH):
    print("Descargando modelo de detección facial MediaPipe…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Modelo descargado.")

# ---------------------------------------------------------------------------
# Carga de rostros conocidos desde la carpeta rostros/
# ---------------------------------------------------------------------------
ROSTROS_DIR = "rostros"
rostros_conocidos: list[np.ndarray] = []
nombres_conocidos: list[str] = []

for archivo in os.listdir(ROSTROS_DIR):
    if archivo.endswith((".jpg", ".png")):
        ruta = os.path.join(ROSTROS_DIR, archivo)
        imagen = face_recognition.load_image_file(ruta)
        encoding = face_recognition.face_encodings(imagen, model="small")
        if encoding:
            rostros_conocidos.append(encoding[0])
            nombres_conocidos.append(os.path.splitext(archivo)[0].upper())

print(f" {len(nombres_conocidos)} rostros cargados: {nombres_conocidos}")

# ---------------------------------------------------------------------------
# Detector MediaPipe Tasks (RunningMode.IMAGE → síncrono, sin callbacks)
# La bounding box que devuelve esta API ya está en PÍXELES (no relativa).
# ---------------------------------------------------------------------------
_base_opts = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
_detector_opts = mp_vision.FaceDetectorOptions(
    base_options=_base_opts,
    min_detection_confidence=0.6,
    running_mode=mp_vision.RunningMode.IMAGE,
)
detector = mp_vision.FaceDetector.create_from_options(_detector_opts)


ESCALA_DETECCION = 0.5   # MediaPipe corre sobre frame reducido → ~4× menos píxeles


def detecciones_a_ubicaciones(
    detecciones: list, h: int, w: int, escala: float = 1.0
) -> list[tuple[int, int, int, int]]:
    """Convierte BoundingBox de Tasks API a tuplas (top, right, bottom, left).

    Si escala < 1, las coords vienen del frame reducido y se proyectan al tamaño original.
    """
    ubicaciones = []
    for det in detecciones:
        bb = det.bounding_box
        left   = max(0, int(bb.origin_x / escala))
        top    = max(0, int(bb.origin_y / escala))
        right  = min(w, int((bb.origin_x + bb.width) / escala))
        bottom = min(h, int((bb.origin_y + bb.height) / escala))
        ubicaciones.append((top, right, bottom, left))
    return ubicaciones


# ---------------------------------------------------------------------------
# Estado compartido entre el hilo de procesamiento y el bucle principal
# ---------------------------------------------------------------------------
frame_actual: np.ndarray | None = None
resultados: list = []
lock = threading.Lock()
frame_event = threading.Event()


# ---------------------------------------------------------------------------
# Hilo de procesamiento: detecta + reconoce sin bloquear la captura de video
# ---------------------------------------------------------------------------
def procesar_frame() -> None:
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

        # 1. Detección rápida en frame reducido (4× menos píxeles para MediaPipe)
        h_s, w_s = int(h * ESCALA_DETECCION), int(w * ESCALA_DETECCION)
        rgb_small = cv2.resize(rgb, (w_s, h_s), interpolation=cv2.INTER_AREA)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small)
        resultado_mp = detector.detect(mp_image)

        nuevos: list = []
        if resultado_mp.detections:
            # Proyectar coords de vuelta al tamaño original para face_recognition
            ubicaciones = detecciones_a_ubicaciones(
                resultado_mp.detections, h, w, escala=ESCALA_DETECCION
            )

            # 2. Encodings precisos de face_recognition en frame original
            encodings = face_recognition.face_encodings(rgb, ubicaciones, model="small")

            for enc, (top, right, bottom, left), det in zip(
                encodings, ubicaciones, resultado_mp.detections
            ):
                nombre = "DESCONOCIDO"
                color = (0, 0, 255)   # rojo
                # categories[0].score es la confianza del detector (0-1)
                confianza = det.categories[0].score if det.categories else 0.0

                if rostros_conocidos:
                    distancias = face_recognition.face_distance(rostros_conocidos, enc)
                    mejor = int(np.argmin(distancias))
                    if distancias[mejor] < 0.5:
                        nombre = nombres_conocidos[mejor]
                        color = (0, 255, 0)   # verde

                nuevos.append((top, right, bottom, left, nombre, color, confianza))

        with lock:
            resultados = nuevos


hilo = threading.Thread(target=procesar_frame, daemon=True)
hilo.start()

# ---------------------------------------------------------------------------
# Bucle principal: captura de webcam y visualización
# ---------------------------------------------------------------------------
video = cv2.VideoCapture(0)
frame_count = 0

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame_count += 1

    # Enviar un frame al hilo cada 3 frames (detección más ágil al reducir resolución)
    with lock:
        if frame_count % 3 == 0 and frame_actual is None:
            frame_actual = frame.copy()
            frame_event.set()

    with lock:
        res_actuales = list(resultados)

    for (top, right, bottom, left, nombre, color, confianza) in res_actuales:
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom), (right, bottom + 30), color, cv2.FILLED)
        etiqueta = f"{nombre}  {confianza:.0%}"
        cv2.putText(
            frame, etiqueta, (left + 6, bottom + 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )

    fps = video.get(cv2.CAP_PROP_FPS)
    cv2.putText(
        frame, f"FPS: {int(fps)}", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
    )

    cv2.imshow("Demo Reconocimiento Facial", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
video.release()
cv2.destroyAllWindows()
