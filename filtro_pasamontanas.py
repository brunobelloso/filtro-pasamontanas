"""
Filtro Pasamontañas - Aplicación de realidad aumentada
======================================================
Este script captura video en tiempo real desde la webcam y aplica un efecto
de pasamontañas negro que cubre todo el rostro excepto los ojos y la boca.
También reemplaza el fondo con imágenes aleatorias de la carpeta "fondos".

Utiliza MediaPipe Face Mesh para detectar los 468 puntos faciales y crear
un pasamontañas dinámico que se ajusta a los movimientos de la cara.

Controles:
    - Presiona 'q' para salir de la aplicación
    - Presiona 'f' para cambiar la imagen de fondo
"""

import cv2
import numpy as np
import sys
import os
import random
import glob
import gc
import time
import threading
import wave
import subprocess
from datetime import datetime

# Importar MediaPipe Tasks API (versión nueva)
import mediapipe as mp

# Intentar importar sounddevice para grabación de audio
try:
    import sounddevice as sd
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("AVISO: sounddevice no instalado. Grabacion sin audio.")
    print("       Instalar con: pip install sounddevice")

# Variable global para el dispositivo de audio seleccionado
SELECTED_AUDIO_DEVICE = None


def listar_microfonos():
    """Lista los dispositivos de entrada de audio disponibles."""
    if not AUDIO_AVAILABLE:
        return []

    dispositivos = []
    try:
        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            # Solo dispositivos de entrada (microfonos)
            if dev['max_input_channels'] > 0:
                dispositivos.append({
                    'id': i,
                    'nombre': dev['name'],
                    'canales': dev['max_input_channels'],
                    'sample_rate': dev['default_samplerate']
                })
    except Exception as e:
        print(f"Error listando dispositivos: {e}")

    return dispositivos


def seleccionar_microfono():
    """Permite al usuario seleccionar un micrófono de la lista."""
    global SELECTED_AUDIO_DEVICE

    if not AUDIO_AVAILABLE:
        print("sounddevice no disponible.")
        return None

    microfonos = listar_microfonos()

    if not microfonos:
        print("No se encontraron microfonos.")
        return None

    print("\n" + "=" * 50)
    print("MICROFONOS DISPONIBLES:")
    print("=" * 50)
    for i, mic in enumerate(microfonos):
        print(f"  [{i}] {mic['nombre']}")
    print("=" * 50)

    while True:
        try:
            seleccion = input(f"Selecciona microfono (0-{len(microfonos)-1}): ").strip()
            idx = int(seleccion)
            if 0 <= idx < len(microfonos):
                SELECTED_AUDIO_DEVICE = microfonos[idx]['id']
                print(f"Microfono seleccionado: {microfonos[idx]['nombre']}")
                return SELECTED_AUDIO_DEVICE
            else:
                print("Numero fuera de rango.")
        except ValueError:
            print("Ingresa un numero valido.")
        except KeyboardInterrupt:
            print("\nUsando microfono por defecto.")
            return None

# =============================================================================
# CONFIGURACIÓN DE RENDIMIENTO
# =============================================================================

# Resolución de procesamiento (menor = menos recursos)
PROCESS_WIDTH = 320
PROCESS_HEIGHT = 240

# Resolución de visualización
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

# Procesar segmentación cada N frames (más alto = menos CPU)
SEGMENTATION_INTERVAL = 3

# FPS objetivo (limitar para reducir carga)
TARGET_FPS = 15

# Forzar garbage collection cada N frames
GC_INTERVAL = 60

# Configuración de grabación
RECORDING_FPS = 15
AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 1
RECORDINGS_FOLDER = "grabaciones"


# =============================================================================
# CONFIGURACIÓN DE MEDIAPIPE
# =============================================================================

# Configurar opciones de Face Landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Configurar opciones de Image Segmenter
ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions

# Variable global para almacenar los landmarks detectados
detected_landmarks = None
# Variable global para almacenar la máscara de segmentación
segmentation_mask = None


class VideoRecorder:
    """Clase para manejar la grabación de video y audio."""

    def __init__(self, width, height, fps, output_folder, audio_device=None):
        self.width = width
        self.height = height
        self.fps = fps
        self.output_folder = output_folder
        self.audio_device = audio_device
        self.is_recording = False
        self.stop_audio = False
        self.video_writer = None
        self.audio_data = []
        self.audio_thread = None
        self.audio_lock = threading.Lock()
        self.base_filename = None
        self.video_filename = None
        self.audio_filename = None
        self.final_filename = None

        # Crear carpeta de grabaciones si no existe
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

    def start_recording(self):
        """Inicia la grabación de video y audio."""
        if self.is_recording:
            return False

        # Generar nombre de archivo con timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_filename = os.path.join(self.output_folder, f"grabacion_{timestamp}")
        self.video_filename = f"{self.base_filename}_video.avi"
        self.audio_filename = f"{self.base_filename}_audio.wav"
        self.final_filename = f"{self.base_filename}.mp4"

        # Iniciar grabación de video
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.video_writer = cv2.VideoWriter(
            self.video_filename, fourcc, self.fps, (self.width, self.height)
        )

        # Iniciar grabación de audio en hilo separado
        with self.audio_lock:
            self.audio_data = []
        self.stop_audio = False
        self.is_recording = True

        if AUDIO_AVAILABLE and self.audio_device is not None:
            self.audio_thread = threading.Thread(target=self._record_audio, daemon=True)
            self.audio_thread.start()
            print(f"Grabando audio desde dispositivo {self.audio_device}")

        return True

    def _record_audio(self):
        """Graba audio en un hilo separado usando grabación por bloques."""
        try:
            # Usar grabación por bloques en lugar de callback
            block_size = int(AUDIO_SAMPLE_RATE * 0.1)  # 100ms de audio por bloque

            with sd.InputStream(
                device=self.audio_device,
                samplerate=AUDIO_SAMPLE_RATE,
                channels=AUDIO_CHANNELS,
                dtype='float32',
                blocksize=block_size
            ) as stream:
                print("Stream de audio iniciado")
                while not self.stop_audio:
                    # Leer bloque de audio
                    data, overflowed = stream.read(block_size)
                    if overflowed:
                        print("Warning: Audio buffer overflow")
                    with self.audio_lock:
                        self.audio_data.append(data.copy())

        except Exception as e:
            print(f"Error en grabacion de audio: {e}")
            import traceback
            traceback.print_exc()

    def write_frame(self, frame):
        """Escribe un frame al video."""
        if self.is_recording and self.video_writer is not None:
            self.video_writer.write(frame)

    def stop_recording(self):
        """Detiene la grabación y guarda los archivos."""
        if not self.is_recording:
            return None

        self.is_recording = False
        self.stop_audio = True

        # Esperar a que termine el hilo de audio
        if self.audio_thread is not None:
            self.audio_thread.join(timeout=3)
            self.audio_thread = None

        # Cerrar video writer
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        # Guardar audio
        audio_saved = False
        with self.audio_lock:
            audio_data_copy = list(self.audio_data)

        if AUDIO_AVAILABLE and len(audio_data_copy) > 0:
            try:
                print(f"Guardando audio: {len(audio_data_copy)} bloques capturados")
                audio_array = np.concatenate(audio_data_copy, axis=0)
                audio_int16 = (audio_array * 32767).astype(np.int16)

                with wave.open(self.audio_filename, 'wb') as wf:
                    wf.setnchannels(AUDIO_CHANNELS)
                    wf.setsampwidth(2)  # 16 bits = 2 bytes
                    wf.setframerate(AUDIO_SAMPLE_RATE)
                    wf.writeframes(audio_int16.tobytes())
                audio_saved = True
                print(f"Audio guardado: {self.audio_filename}")
            except Exception as e:
                print(f"Error guardando audio: {e}")
                import traceback
                traceback.print_exc()

        # Intentar combinar video y audio con ffmpeg
        if audio_saved:
            try:
                cmd = [
                    'ffmpeg', '-y',
                    '-i', self.video_filename,
                    '-i', self.audio_filename,
                    '-c:v', 'libx264',
                    '-c:a', 'aac',
                    '-strict', 'experimental',
                    '-shortest',
                    self.final_filename
                ]
                result = subprocess.run(
                    cmd, capture_output=True, text=True,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                )
                if result.returncode == 0:
                    # Eliminar archivos temporales
                    os.remove(self.video_filename)
                    os.remove(self.audio_filename)
                    return self.final_filename
                else:
                    print("ffmpeg no disponible. Video guardado sin audio.")
                    return self.video_filename
            except FileNotFoundError:
                print("ffmpeg no encontrado. Video guardado sin audio.")
                return self.video_filename
        else:
            # Renombrar video a mp4 (aunque sea avi internamente)
            return self.video_filename


def landmarks_callback(result, output_image, timestamp_ms):
    """
    Callback que se ejecuta cuando MediaPipe detecta landmarks faciales.
    """
    global detected_landmarks
    if result.face_landmarks:
        detected_landmarks = result.face_landmarks[0]
    else:
        detected_landmarks = None


def segmentation_callback(result, output_image, timestamp_ms):
    """
    Callback que se ejecuta cuando MediaPipe segmenta la imagen.
    """
    global segmentation_mask
    if result.confidence_masks:
        # La máscara de confianza para la persona (categoría 1)
        segmentation_mask = result.confidence_masks[0].numpy_view()
    else:
        segmentation_mask = None


# =============================================================================
# ÍNDICES DE LANDMARKS DE MEDIAPIPE FACE MESH
# =============================================================================

# Contorno completo del ojo izquierdo (para crear el agujero del ojo)
CONTORNO_OJO_IZQUIERDO = [
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    173, 157, 158, 159, 160, 161, 246
]

# Contorno completo del ojo derecho (para crear el agujero del ojo)
CONTORNO_OJO_DERECHO = [
    362, 382, 381, 380, 374, 373, 390, 249, 263,
    466, 388, 387, 386, 385, 384, 398
]

# Contorno exterior de la boca (labios externos)
CONTORNO_BOCA = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185
]

# Contorno de la cara (silueta exterior del rostro)
CONTORNO_CARA = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]


def obtener_puntos_contorno(landmarks, indices, ancho, alto, expandir=0):
    """
    Extrae los puntos de un contorno específico de los landmarks faciales.

    Args:
        landmarks: Lista de landmarks detectados por MediaPipe
        indices: Lista de índices de los puntos a extraer
        ancho: Ancho del frame de video
        alto: Alto del frame de video
        expandir: Píxeles para expandir el contorno (opcional)

    Returns:
        numpy.ndarray: Array de puntos (x, y) del contorno
    """
    puntos = []
    for idx in indices:
        # Obtener el landmark específico
        punto = landmarks[idx]
        # Convertir coordenadas normalizadas (0-1) a píxeles
        x = int(punto.x * ancho)
        y = int(punto.y * alto)
        puntos.append([x, y])

    puntos = np.array(puntos, dtype=np.int32)

    # Expandir el contorno si se especifica
    if expandir != 0:
        # Calcular el centro del contorno
        centro = np.mean(puntos, axis=0)
        # Expandir cada punto desde el centro
        for i in range(len(puntos)):
            direccion = puntos[i] - centro
            norma = np.linalg.norm(direccion)
            if norma > 0:
                direccion = direccion / norma
                puntos[i] = puntos[i] + (direccion * expandir).astype(np.int32)

    return puntos


def obtener_contorno_cara_convexo(landmarks, ancho, alto, expandir=0):
    """
    Obtiene un contorno convexo que cubre toda la cabeza.
    Expande asimétricamente: más hacia arriba para cubrir el cabello/cráneo,
    y hacia los lados para cubrir las orejas.
    """
    # Usar puntos del contorno facial
    indices_cara_completa = [
        # Frente
        10, 338, 297, 332, 284, 251, 389, 356,
        # Lado derecho
        454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
        # Mentón
        152,
        # Lado izquierdo
        148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
        # Puntos adicionales de la frente para mejor cobertura
        151, 9, 8, 168, 6, 197, 195, 5,
        # Puntos de las sienes
        447, 366, 401, 435, 288,
        227, 137, 177, 215, 58
    ]

    puntos = []
    for idx in indices_cara_completa:
        if idx < len(landmarks):
            punto = landmarks[idx]
            x = int(punto.x * ancho)
            y = int(punto.y * alto)
            puntos.append([x, y])

    puntos = np.array(puntos, dtype=np.int32)

    # Crear casco convexo para garantizar forma convexa
    hull = cv2.convexHull(puntos)

    # Calcular dimensiones de la cara para expansión proporcional
    hull_puntos = hull.reshape(-1, 2)
    centro = np.mean(hull_puntos, axis=0)

    # Calcular altura de la cara (desde frente hasta mentón)
    y_min = np.min(hull_puntos[:, 1])
    y_max = np.max(hull_puntos[:, 1])
    altura_cara = y_max - y_min

    # Expansión asimétrica para cubrir toda la cabeza
    expansion_arriba = int(altura_cara * 0.35)  # 35% extra hacia arriba para el cráneo
    expansion_lateral = int(altura_cara * 0.12)  # 12% extra hacia los lados
    expansion_abajo = int(altura_cara * 0.05)  # 5% extra hacia abajo

    hull_expandido = []
    for punto in hull:
        p = punto[0].astype(np.float64)
        direccion = p - centro

        # Determinar factor de expansión según la dirección
        if direccion[1] < 0:  # Punto está arriba del centro
            # Expansión mayor hacia arriba
            factor_y = expansion_arriba
            factor_x = expansion_lateral
        else:  # Punto está abajo del centro
            factor_y = expansion_abajo
            factor_x = expansion_lateral

        # Aplicar expansión asimétrica
        nuevo_x = p[0] + np.sign(direccion[0]) * factor_x if direccion[0] != 0 else p[0]
        nuevo_y = p[1] + np.sign(direccion[1]) * factor_y if direccion[1] != 0 else p[1]

        # Asegurar que no salga del frame
        nuevo_x = max(0, min(ancho - 1, nuevo_x))
        nuevo_y = max(0, min(alto - 1, nuevo_y))

        hull_expandido.append([[int(nuevo_x), int(nuevo_y)]])

    hull = np.array(hull_expandido, dtype=np.int32)

    # Recalcular casco convexo para suavizar el contorno
    hull = cv2.convexHull(hull)

    return hull


def crear_mascara_pasamontanas(frame, landmarks):
    """
    Crea y aplica el efecto de pasamontañas sobre el frame.

    El pasamontañas cubre toda la cabeza excepto los ojos y la boca,
    creando el efecto característico de una máscara de ski completa.

    Args:
        frame: Frame de video original (BGR)
        landmarks: Lista de landmarks faciales detectados por MediaPipe

    Returns:
        numpy.ndarray: Frame con el pasamontañas aplicado
    """
    alto, ancho = frame.shape[:2]

    # -------------------------------------------------------------------------
    # PASO 1: Obtener todos los contornos necesarios
    # -------------------------------------------------------------------------

    # Contorno convexo de toda la cabeza (expansión automática proporcional)
    puntos_cara = obtener_contorno_cara_convexo(
        landmarks, ancho, alto
    )

    # Contornos de los ojos (agujeros del pasamontañas) - expandidos para visibilidad
    puntos_ojo_izq = obtener_puntos_contorno(
        landmarks, CONTORNO_OJO_IZQUIERDO, ancho, alto, expandir=8
    )
    puntos_ojo_der = obtener_puntos_contorno(
        landmarks, CONTORNO_OJO_DERECHO, ancho, alto, expandir=8
    )

    # Contorno de la boca (agujero del pasamontañas) - expandido para visibilidad
    puntos_boca = obtener_puntos_contorno(
        landmarks, CONTORNO_BOCA, ancho, alto, expandir=5
    )

    # -------------------------------------------------------------------------
    # PASO 2: Crear la máscara del pasamontañas
    # -------------------------------------------------------------------------

    # Crear máscara en blanco (todo transparente inicialmente)
    mascara = np.zeros((alto, ancho), dtype=np.uint8)

    # Dibujar el área de la cara en blanco (área del pasamontañas)
    cv2.fillPoly(mascara, [puntos_cara], 255)

    # Recortar los agujeros para los ojos (ponerlos en negro = transparente)
    cv2.fillPoly(mascara, [puntos_ojo_izq], 0)
    cv2.fillPoly(mascara, [puntos_ojo_der], 0)

    # Recortar el agujero para la boca
    cv2.fillPoly(mascara, [puntos_boca], 0)

    # -------------------------------------------------------------------------
    # PASO 3: Aplicar el pasamontañas negro al frame
    # -------------------------------------------------------------------------

    # Crear una copia del frame para modificar
    resultado = frame.copy()

    # Donde la máscara es blanca (255), aplicar color negro
    resultado[mascara == 255] = [0, 0, 0]  # Negro en BGR

    # -------------------------------------------------------------------------
    # PASO 4: Dibujar contornos definidos para bordes nítidos
    # -------------------------------------------------------------------------

    # Contorno exterior del pasamontañas (borde de la cara)
    cv2.polylines(resultado, [puntos_cara], True, (0, 0, 0), 2, cv2.LINE_AA)

    # Contornos de los agujeros de los ojos
    cv2.polylines(resultado, [puntos_ojo_izq], True, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.polylines(resultado, [puntos_ojo_der], True, (0, 0, 0), 2, cv2.LINE_AA)

    # Contorno del agujero de la boca
    cv2.polylines(resultado, [puntos_boca], True, (0, 0, 0), 2, cv2.LINE_AA)

    return resultado


def descargar_modelos():
    """
    Descarga los modelos de Face Landmarker y Image Segmenter si no existen.
    """
    import urllib.request

    modelos = {
        "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    }

    for nombre, url in modelos.items():
        if not os.path.exists(nombre):
            print(f"Descargando {nombre}...")
            urllib.request.urlretrieve(url, nombre)
            print(f"{nombre} descargado correctamente.")

    return "face_landmarker.task", "selfie_segmenter.tflite"


def cargar_fondos(carpeta="fondos", ancho=640, alto=480):
    """
    Carga las imágenes de fondo de la carpeta especificada.
    Si la carpeta no existe o está vacía, crea un fondo por defecto.
    """
    # Crear carpeta si no existe
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)
        print(f"Carpeta '{carpeta}' creada. Agrega imágenes para usarlas como fondo.")

    # Buscar imágenes en la carpeta
    extensiones = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    imagenes = []
    for ext in extensiones:
        imagenes.extend(glob.glob(os.path.join(carpeta, ext)))

    fondos = []
    for ruta in imagenes:
        img = cv2.imread(ruta)
        if img is not None:
            # Redimensionar al tamaño del frame
            img = cv2.resize(img, (ancho, alto))
            fondos.append(img)
            print(f"  Fondo cargado: {os.path.basename(ruta)}")

    if not fondos:
        # Crear fondo por defecto (gradiente gris oscuro)
        print("No se encontraron imágenes en 'fondos'. Usando fondo por defecto.")
        fondo_defecto = np.zeros((alto, ancho, 3), dtype=np.uint8)
        # Crear gradiente
        for y in range(alto):
            valor = int(30 + (y / alto) * 40)
            fondo_defecto[y, :] = [valor, valor, valor]
        fondos.append(fondo_defecto)

    return fondos


def main():
    """
    Función principal que ejecuta el bucle de captura y procesamiento de video.
    """
    global detected_landmarks, segmentation_mask

    # =========================================================================
    # DESCARGAR MODELOS SI ES NECESARIO
    # =========================================================================

    face_model_path, segmenter_model_path = descargar_modelos()

    # =========================================================================
    # CONFIGURAR FACE LANDMARKER
    # =========================================================================

    face_options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=face_model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        result_callback=landmarks_callback
    )

    # =========================================================================
    # CONFIGURAR IMAGE SEGMENTER
    # =========================================================================

    segmenter_options = ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=segmenter_model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        output_category_mask=False,
        output_confidence_masks=True,
        result_callback=segmentation_callback
    )

    # =========================================================================
    # INICIALIZACIÓN DE LA CÁMARA
    # =========================================================================

    print("Iniciando captura de video...")
    print("Controles:")
    print("  'q' - Salir")
    print("  'f' - Cambiar fondo")
    print("  'r' - Iniciar/detener grabacion")
    print("-" * 40)

    # Intentar abrir la cámara con DirectShow (mejor compatibilidad en Windows)
    print("Abriendo cámara...")
    captura = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # Verificar si la cámara se abrió correctamente
    if not captura.isOpened():
        print("ERROR: No se pudo acceder a la cámara.")
        print("Posibles soluciones:")
        print("  1. Verifica que la cámara esté conectada")
        print("  2. Verifica que no esté siendo usada por otra aplicación")
        print("  3. Verifica los permisos de acceso a la cámara")
        sys.exit(1)

    # Configurar resolución de captura (usamos resolución de display)
    captura.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)

    # Reducir buffer de la cámara para menor latencia de memoria
    captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Obtener información de la cámara
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Resolución de captura: {ancho}x{alto}")
    print(f"Resolución de procesamiento: {PROCESS_WIDTH}x{PROCESS_HEIGHT}")
    print(f"FPS objetivo: {TARGET_FPS}")

    # =========================================================================
    # CARGAR IMÁGENES DE FONDO
    # =========================================================================

    print("Cargando fondos...")
    fondos = cargar_fondos("fondos", PROCESS_WIDTH, PROCESS_HEIGHT)
    indice_fondo = 0
    fondo_actual = fondos[indice_fondo]
    print(f"Total de fondos disponibles: {len(fondos)}")

    # =========================================================================
    # CREAR VENTANA DE VISUALIZACIÓN
    # =========================================================================

    nombre_ventana = "Filtro Pasamontanas - q:salir, f:fondo, r:grabar"

    # =========================================================================
    # SELECCIONAR MICROFONO
    # =========================================================================

    audio_device = None
    if AUDIO_AVAILABLE:
        audio_device = seleccionar_microfono()

    # =========================================================================
    # INICIALIZAR GRABADOR
    # =========================================================================

    recorder = VideoRecorder(DISPLAY_WIDTH, DISPLAY_HEIGHT, RECORDING_FPS, RECORDINGS_FOLDER, audio_device)
    cv2.namedWindow(nombre_ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(nombre_ventana, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    cv2.moveWindow(nombre_ventana, 100, 100)
    print("Ventana creada. Si no la ves, busca en la barra de tareas.")

    # =========================================================================
    # BUCLE PRINCIPAL DE PROCESAMIENTO
    # =========================================================================

    timestamp_face = 0
    timestamp_seg = 0
    frame_count = 0
    frame_interval = 1.0 / TARGET_FPS
    last_frame_time = time.time()
    cached_mask = None  # Cache de la máscara de segmentación

    try:
        with FaceLandmarker.create_from_options(face_options) as landmarker, \
             ImageSegmenter.create_from_options(segmenter_options) as segmenter:
            while True:
                # -------------------------------------------------------------
                # Control de FPS para reducir carga de CPU
                # -------------------------------------------------------------
                current_time = time.time()
                elapsed = current_time - last_frame_time
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
                last_frame_time = time.time()

                # -------------------------------------------------------------
                # Capturar frame de la cámara
                # -------------------------------------------------------------
                exito, frame_original = captura.read()

                if not exito:
                    print("ERROR: No se pudo leer el frame de la cámara")
                    break

                # Voltear horizontalmente para efecto espejo (más natural)
                frame_original = cv2.flip(frame_original, 1)

                # Redimensionar para procesamiento (menor resolución = menos recursos)
                frame = cv2.resize(frame_original, (PROCESS_WIDTH, PROCESS_HEIGHT))

                frame_count += 1

                # -------------------------------------------------------------
                # Capturar valores globales en variables locales (evita race conditions)
                # -------------------------------------------------------------
                current_landmarks = detected_landmarks
                current_mask = segmentation_mask

                # Actualizar cache de máscara si hay nueva
                if current_mask is not None:
                    cached_mask = current_mask.copy()

                # -------------------------------------------------------------
                # Procesar el frame con MediaPipe (a baja resolución)
                # -------------------------------------------------------------

                try:
                    # Convertir BGR (OpenCV) a RGB (MediaPipe)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Crear imagen MediaPipe
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                    # Detectar landmarks faciales (async) - cada frame
                    landmarker.detect_async(mp_image, timestamp_face)
                    timestamp_face += 1

                    # Segmentar persona del fondo (async) - cada N frames para ahorrar recursos
                    if frame_count % SEGMENTATION_INTERVAL == 0:
                        segmenter.segment_async(mp_image, timestamp_seg)
                        timestamp_seg += 1

                except Exception as e:
                    # Si hay error en MediaPipe, continuar sin procesar
                    pass

                # -------------------------------------------------------------
                # Aplicar reemplazo de fondo si hay máscara de segmentación
                # -------------------------------------------------------------

                # Usar máscara cacheada si la actual es None
                mask_to_use = cached_mask

                if mask_to_use is not None and current_landmarks is not None:
                    try:
                        # Crear máscara de persona (valores entre 0 y 1)
                        mask = mask_to_use.copy()

                        # Asegurar que sea 2D
                        if mask.ndim > 2:
                            mask = mask.squeeze()

                        # Asegurar que la máscara tenga el tamaño correcto
                        if mask.shape[:2] != (PROCESS_HEIGHT, PROCESS_WIDTH):
                            mask = cv2.resize(mask, (PROCESS_WIDTH, PROCESS_HEIGHT))

                        # Convertir a 3 canales para mezcla
                        mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

                        # Mezclar: persona del frame original + fondo de la imagen
                        frame = (frame * mask_3ch + fondo_actual * (1 - mask_3ch)).astype(np.uint8)

                        # Aplicar el efecto de pasamontañas sobre el resultado
                        frame = crear_mascara_pasamontanas(frame, current_landmarks)
                    except Exception as e:
                        # Si hay error, mostrar frame sin procesar
                        pass

                elif current_landmarks is not None:
                    try:
                        # Si hay cara pero no segmentación, solo aplicar pasamontañas
                        frame = crear_mascara_pasamontanas(frame, current_landmarks)
                    except Exception as e:
                        pass

                else:
                    # Si no se detecta cara, mostrar pantalla negra para proteger identidad
                    frame = np.zeros((PROCESS_HEIGHT, PROCESS_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(
                        frame,
                        "SENAL INTERRUMPIDA",
                        (PROCESS_WIDTH // 2 - 100, PROCESS_HEIGHT // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                # Escalar frame procesado a resolución de visualización
                frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

                # -------------------------------------------------------------
                # Grabación de video
                # -------------------------------------------------------------
                if recorder.is_recording:
                    recorder.write_frame(frame)
                    # Indicador de grabación (círculo rojo parpadeante)
                    if frame_count % 15 < 10:  # Parpadeo
                        cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
                    cv2.putText(frame, "REC", (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # -------------------------------------------------------------
                # Garbage collection periódico
                # -------------------------------------------------------------
                if frame_count % GC_INTERVAL == 0:
                    gc.collect()

                # -------------------------------------------------------------
                # Mostrar el frame procesado
                # -------------------------------------------------------------

                cv2.imshow(nombre_ventana, frame)

                # -------------------------------------------------------------
                # Verificar teclas presionadas
                # -------------------------------------------------------------

                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord('q') or tecla == ord('Q'):
                    # Detener grabación si está activa antes de salir
                    if recorder.is_recording:
                        archivo = recorder.stop_recording()
                        if archivo:
                            print(f"Grabacion guardada: {archivo}")
                    print("\nCerrando aplicación...")
                    break
                elif tecla == ord('f') or tecla == ord('F'):
                    # Cambiar al siguiente fondo
                    indice_fondo = (indice_fondo + 1) % len(fondos)
                    fondo_actual = fondos[indice_fondo]
                    print(f"Fondo cambiado ({indice_fondo + 1}/{len(fondos)})")
                elif tecla == ord('r') or tecla == ord('R'):
                    # Iniciar o detener grabación
                    if recorder.is_recording:
                        archivo = recorder.stop_recording()
                        if archivo:
                            print(f"Grabacion guardada: {archivo}")
                    else:
                        if recorder.start_recording():
                            print("Grabacion iniciada...")

    except KeyboardInterrupt:
        # Manejar Ctrl+C de forma elegante
        print("\nInterrupción detectada. Cerrando...")

    except Exception as e:
        # Manejar cualquier otro error inesperado
        print(f"\nERROR inesperado: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # =====================================================================
        # LIMPIEZA Y LIBERACIÓN DE RECURSOS
        # =====================================================================

        # Detener grabación si está activa
        if recorder.is_recording:
            archivo = recorder.stop_recording()
            if archivo:
                print(f"Grabacion guardada: {archivo}")

        # Liberar la cámara
        captura.release()

        # Cerrar todas las ventanas de OpenCV
        cv2.destroyAllWindows()

        print("Recursos liberados correctamente")
        print("¡Hasta luego!")


# =============================================================================
# PUNTO DE ENTRADA DEL SCRIPT
# =============================================================================

if __name__ == "__main__":
    main()
