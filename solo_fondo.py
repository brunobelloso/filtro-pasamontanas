"""
Solo Fondo - Aplicacion de reemplazo de fondo
==============================================
Este script captura video en tiempo real desde la webcam y reemplaza
el fondo con imagenes aleatorias de la carpeta "fondos".

Utiliza MediaPipe Image Segmenter para separar la persona del fondo.

Controles:
    - Presiona 'q' para salir de la aplicacion
    - Presiona 'f' para cambiar la imagen de fondo
    - Presiona 'r' para iniciar/detener grabacion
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

# Importar MediaPipe Tasks API (version nueva)
import mediapipe as mp

# Intentar importar sounddevice para grabacion de audio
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
    """Permite al usuario seleccionar un microfono de la lista."""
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
# CONFIGURACION DE RENDIMIENTO
# =============================================================================

# Resolucion de procesamiento (menor = menos recursos)
PROCESS_WIDTH = 320
PROCESS_HEIGHT = 240

# Resolucion de visualizacion
DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

# Procesar segmentacion cada N frames (mas alto = menos CPU)
SEGMENTATION_INTERVAL = 3

# FPS objetivo (limitar para reducir carga)
TARGET_FPS = 15

# Forzar garbage collection cada N frames
GC_INTERVAL = 60

# Configuracion de grabacion
RECORDING_FPS = 15
AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 1
RECORDINGS_FOLDER = "grabaciones"


# =============================================================================
# CONFIGURACION DE MEDIAPIPE
# =============================================================================

# Configurar opciones de Image Segmenter
BaseOptions = mp.tasks.BaseOptions
ImageSegmenter = mp.tasks.vision.ImageSegmenter
ImageSegmenterOptions = mp.tasks.vision.ImageSegmenterOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Variable global para almacenar la mascara de segmentacion
segmentation_mask = None


class VideoRecorder:
    """Clase para manejar la grabacion de video y audio."""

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
        """Inicia la grabacion de video y audio."""
        if self.is_recording:
            return False

        # Generar nombre de archivo con timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_filename = os.path.join(self.output_folder, f"grabacion_{timestamp}")
        self.video_filename = f"{self.base_filename}_video.avi"
        self.audio_filename = f"{self.base_filename}_audio.wav"
        self.final_filename = f"{self.base_filename}.mp4"

        # Iniciar grabacion de video
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.video_writer = cv2.VideoWriter(
            self.video_filename, fourcc, self.fps, (self.width, self.height)
        )

        # Iniciar grabacion de audio en hilo separado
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
        """Graba audio en un hilo separado usando grabacion por bloques."""
        try:
            # Usar grabacion por bloques en lugar de callback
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
        """Detiene la grabacion y guarda los archivos."""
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


def segmentation_callback(result, output_image, timestamp_ms):
    """
    Callback que se ejecuta cuando MediaPipe segmenta la imagen.
    """
    global segmentation_mask
    if result.confidence_masks:
        # La mascara de confianza para la persona (categoria 1)
        segmentation_mask = result.confidence_masks[0].numpy_view()
    else:
        segmentation_mask = None


def descargar_modelo():
    """
    Descarga el modelo de Image Segmenter si no existe.
    """
    import urllib.request

    modelo = "selfie_segmenter.tflite"
    url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"

    if not os.path.exists(modelo):
        print(f"Descargando {modelo}...")
        urllib.request.urlretrieve(url, modelo)
        print(f"{modelo} descargado correctamente.")

    return modelo


def cargar_fondos(carpeta="fondos", ancho=640, alto=480):
    """
    Carga las imagenes de fondo de la carpeta especificada.
    Si la carpeta no existe o esta vacia, crea un fondo por defecto.
    """
    # Crear carpeta si no existe
    if not os.path.exists(carpeta):
        os.makedirs(carpeta)
        print(f"Carpeta '{carpeta}' creada. Agrega imagenes para usarlas como fondo.")

    # Buscar imagenes en la carpeta
    extensiones = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    imagenes = []
    for ext in extensiones:
        imagenes.extend(glob.glob(os.path.join(carpeta, ext)))

    fondos = []
    for ruta in imagenes:
        img = cv2.imread(ruta)
        if img is not None:
            # Redimensionar al tamano del frame
            img = cv2.resize(img, (ancho, alto))
            fondos.append(img)
            print(f"  Fondo cargado: {os.path.basename(ruta)}")

    if not fondos:
        # Crear fondo por defecto (gradiente gris oscuro)
        print("No se encontraron imagenes en 'fondos'. Usando fondo por defecto.")
        fondo_defecto = np.zeros((alto, ancho, 3), dtype=np.uint8)
        # Crear gradiente
        for y in range(alto):
            valor = int(30 + (y / alto) * 40)
            fondo_defecto[y, :] = [valor, valor, valor]
        fondos.append(fondo_defecto)

    return fondos


def main():
    """
    Funcion principal que ejecuta el bucle de captura y procesamiento de video.
    """
    global segmentation_mask

    # =========================================================================
    # DESCARGAR MODELO SI ES NECESARIO
    # =========================================================================

    segmenter_model_path = descargar_modelo()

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
    # INICIALIZACION DE LA CAMARA
    # =========================================================================

    print("Iniciando captura de video...")
    print("Controles:")
    print("  'q' - Salir")
    print("  'f' - Cambiar fondo")
    print("  'r' - Iniciar/detener grabacion")
    print("-" * 40)

    # Intentar abrir la camara con DirectShow (mejor compatibilidad en Windows)
    print("Abriendo camara...")
    captura = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    # Verificar si la camara se abrio correctamente
    if not captura.isOpened():
        print("ERROR: No se pudo acceder a la camara.")
        print("Posibles soluciones:")
        print("  1. Verifica que la camara este conectada")
        print("  2. Verifica que no este siendo usada por otra aplicacion")
        print("  3. Verifica los permisos de acceso a la camara")
        sys.exit(1)

    # Configurar resolucion de captura (usamos resolucion de display)
    captura.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)

    # Reducir buffer de la camara para menor latencia de memoria
    captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Obtener informacion de la camara
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Resolucion de captura: {ancho}x{alto}")
    print(f"Resolucion de procesamiento: {PROCESS_WIDTH}x{PROCESS_HEIGHT}")
    print(f"FPS objetivo: {TARGET_FPS}")

    # =========================================================================
    # CARGAR IMAGENES DE FONDO
    # =========================================================================

    print("Cargando fondos...")
    fondos = cargar_fondos("fondos", PROCESS_WIDTH, PROCESS_HEIGHT)
    indice_fondo = 0
    fondo_actual = fondos[indice_fondo]
    print(f"Total de fondos disponibles: {len(fondos)}")

    # =========================================================================
    # CREAR VENTANA DE VISUALIZACION
    # =========================================================================

    nombre_ventana = "Solo Fondo - q:salir, f:fondo, r:grabar"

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

    timestamp_seg = 0
    frame_count = 0
    frame_interval = 1.0 / TARGET_FPS
    last_frame_time = time.time()
    cached_mask = None  # Cache de la mascara de segmentacion

    try:
        with ImageSegmenter.create_from_options(segmenter_options) as segmenter:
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
                # Capturar frame de la camara
                # -------------------------------------------------------------
                exito, frame_original = captura.read()

                if not exito:
                    print("ERROR: No se pudo leer el frame de la camara")
                    break

                # Voltear horizontalmente para efecto espejo (mas natural)
                frame_original = cv2.flip(frame_original, 1)

                # Redimensionar para procesamiento (menor resolucion = menos recursos)
                frame = cv2.resize(frame_original, (PROCESS_WIDTH, PROCESS_HEIGHT))

                frame_count += 1

                # -------------------------------------------------------------
                # Capturar valores globales en variables locales (evita race conditions)
                # -------------------------------------------------------------
                current_mask = segmentation_mask

                # Actualizar cache de mascara si hay nueva
                if current_mask is not None:
                    cached_mask = current_mask.copy()

                # -------------------------------------------------------------
                # Procesar el frame con MediaPipe (a baja resolucion)
                # -------------------------------------------------------------

                try:
                    # Convertir BGR (OpenCV) a RGB (MediaPipe)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Crear imagen MediaPipe
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

                    # Segmentar persona del fondo (async) - cada N frames para ahorrar recursos
                    if frame_count % SEGMENTATION_INTERVAL == 0:
                        segmenter.segment_async(mp_image, timestamp_seg)
                        timestamp_seg += 1

                except Exception as e:
                    # Si hay error en MediaPipe, continuar sin procesar
                    pass

                # -------------------------------------------------------------
                # Aplicar reemplazo de fondo si hay mascara de segmentacion
                # -------------------------------------------------------------

                # Usar mascara cacheada si la actual es None
                mask_to_use = cached_mask

                if mask_to_use is not None:
                    try:
                        # Crear mascara de persona (valores entre 0 y 1)
                        mask = mask_to_use.copy()

                        # Asegurar que sea 2D
                        if mask.ndim > 2:
                            mask = mask.squeeze()

                        # Asegurar que la mascara tenga el tamano correcto
                        if mask.shape[:2] != (PROCESS_HEIGHT, PROCESS_WIDTH):
                            mask = cv2.resize(mask, (PROCESS_WIDTH, PROCESS_HEIGHT))

                        # Convertir a 3 canales para mezcla
                        mask_3ch = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

                        # Mezclar: persona del frame original + fondo de la imagen
                        frame = (frame * mask_3ch + fondo_actual * (1 - mask_3ch)).astype(np.uint8)

                    except Exception as e:
                        # Si hay error, mostrar frame sin procesar
                        pass

                # Escalar frame procesado a resolucion de visualizacion
                frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

                # -------------------------------------------------------------
                # Grabacion de video
                # -------------------------------------------------------------
                if recorder.is_recording:
                    recorder.write_frame(frame)
                    # Indicador de grabacion (circulo rojo parpadeante)
                    if frame_count % 15 < 10:  # Parpadeo
                        cv2.circle(frame, (30, 30), 15, (0, 0, 255), -1)
                    cv2.putText(frame, "REC", (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # -------------------------------------------------------------
                # Garbage collection periodico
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
                    # Detener grabacion si esta activa antes de salir
                    if recorder.is_recording:
                        archivo = recorder.stop_recording()
                        if archivo:
                            print(f"Grabacion guardada: {archivo}")
                    print("\nCerrando aplicacion...")
                    break
                elif tecla == ord('f') or tecla == ord('F'):
                    # Cambiar al siguiente fondo
                    indice_fondo = (indice_fondo + 1) % len(fondos)
                    fondo_actual = fondos[indice_fondo]
                    print(f"Fondo cambiado ({indice_fondo + 1}/{len(fondos)})")
                elif tecla == ord('r') or tecla == ord('R'):
                    # Iniciar o detener grabacion
                    if recorder.is_recording:
                        archivo = recorder.stop_recording()
                        if archivo:
                            print(f"Grabacion guardada: {archivo}")
                    else:
                        if recorder.start_recording():
                            print("Grabacion iniciada...")

    except KeyboardInterrupt:
        # Manejar Ctrl+C de forma elegante
        print("\nInterrupcion detectada. Cerrando...")

    except Exception as e:
        # Manejar cualquier otro error inesperado
        print(f"\nERROR inesperado: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # =====================================================================
        # LIMPIEZA Y LIBERACION DE RECURSOS
        # =====================================================================

        # Detener grabacion si esta activa
        if recorder.is_recording:
            archivo = recorder.stop_recording()
            if archivo:
                print(f"Grabacion guardada: {archivo}")

        # Liberar la camara
        captura.release()

        # Cerrar todas las ventanas de OpenCV
        cv2.destroyAllWindows()

        print("Recursos liberados correctamente")
        print("Hasta luego!")


# =============================================================================
# PUNTO DE ENTRADA DEL SCRIPT
# =============================================================================

if __name__ == "__main__":
    main()
