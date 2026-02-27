# filtro-pasamontanas

Filtro de realidad aumentada en tiempo real que aplica un efecto pasamontañas negro sobre el rostro detectado por webcam. Usa MediaPipe Face Mesh para mapear 468 landmarks faciales, dejando expuestos solo los ojos y la boca. También reemplaza el fondo con imágenes aleatorias y permite grabar el resultado con audio.

## Características

- Detección de 468 landmarks faciales con MediaPipe Face Mesh
- Máscara dinámica (pasamontañas) que se ajusta al movimiento de la cara
- Reemplazo de fondo con imágenes de la carpeta `fondos/`
- Grabación de video + audio simultánea via sounddevice + FFmpeg
- Selección interactiva de micrófono al iniciar

## Requisitos

- Python 3.9+
- FFmpeg instalado y en el PATH (para grabación con audio)
- Webcam

## Instalación

```bash
git clone https://github.com/brunobelloso/filtro-pasamontanas
cd filtro-pasamontanas

python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/macOS

pip install -r requirements.txt
```

## Uso

```bash
python filtro_pasamontanas.py
```

**Controles durante la ejecución:**

| Tecla | Acción |
|-------|--------|
| `q` | Salir |
| `f` | Cambiar imagen de fondo |

Para usar solo el reemplazo de fondo sin la máscara:

```bash
python solo_fondo.py
```

Para extraer el audio de un video grabado:

```bash
python extraer_audio.py
```

## Estructura

```
filtro_pasamontanas.py   # Script principal — filtro AR + grabación
solo_fondo.py            # Solo reemplazo de fondo, sin máscara
extraer_audio.py         # Utilidad para extraer audio de un video
requirements.txt
fondos/                  # Imágenes de fondo (jpg, webp, jpeg)
```

## Dependencias

| Paquete | Uso |
|---------|-----|
| `opencv-python` | Captura de video y procesamiento de imagen |
| `mediapipe` | Face Mesh — detección de 468 landmarks |
| `numpy` | Operaciones matriciales sobre frames |
| `moviepy` | Utilidades de video |
| `sounddevice` | Captura de audio (opcional, se instala por separado) |

## Licencia

MIT
