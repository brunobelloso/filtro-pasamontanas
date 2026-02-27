import os
from moviepy import VideoFileClip

def extraer_audio():
    # Rutas de las carpetas
    carpeta_grabaciones = "grabaciones"
    carpeta_audios = "audios_capturados"

    # Verificar si la carpeta de grabaciones existe
    if not os.path.exists(carpeta_grabaciones):
        print(f"La carpeta '{carpeta_grabaciones}' no existe.")
        return

    # Obtener la lista de videos en la carpeta de grabaciones
    videos = [v for v in os.listdir(carpeta_grabaciones) if v.endswith((".mp4", ".avi", ".mov"))]

    if not videos:
        print(f"No se encontraron videos en la carpeta '{carpeta_grabaciones}'.")
        return

    # Mostrar la lista de videos al usuario
    print("Videos disponibles en la carpeta 'grabaciones':")
    for i, video in enumerate(videos):
        print(f"{i + 1}. {video}")

    # Pedir al usuario que elija un video
    while True:
        try:
            opcion = int(input("Elige el número del video que quieres procesar: "))
            if 1 <= opcion <= len(videos):
                video_elegido = videos[opcion - 1]
                break
            else:
                print("Opción no válida. Inténtalo de nuevo.")
        except ValueError:
            print("Entrada no válida. Introduce un número.")

    # Rutas de los archivos de entrada y salida
    ruta_video = os.path.join(carpeta_grabaciones, video_elegido)
    nombre_audio = os.path.splitext(video_elegido)[0] + ".mp3"
    ruta_audio = os.path.join(carpeta_audios, nombre_audio)

    print(f"\nExtrayendo audio de '{video_elegido}'...")

    try:
        # Cargar el video y extraer el audio
        video_clip = VideoFileClip(ruta_video)
        audio_clip = video_clip.audio
        audio_clip.write_audiofile(ruta_audio)

        # Cerrar los clips
        audio_clip.close()
        video_clip.close()

        print(f"¡Éxito! Audio guardado en: '{ruta_audio}'")

    except Exception as e:
        print(f"Ocurrió un error durante la extracción: {e}")

if __name__ == "__main__":
    extraer_audio()