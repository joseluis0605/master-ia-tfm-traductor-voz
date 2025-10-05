# Text_to_Speech/voz.py
from gtts import gTTS
from playsound import playsound
from langdetect import detect
import tempfile
import os

class TTS:
    def __init__(self):
        pass  # puedes inicializar parámetros si quieres

    def hablar(self, texto):
        # 🧩 Protección contra texto vacío o inválido
        if not texto or len(texto.strip()) <= 1 or texto.strip() in [".", ",", "!", "?"]:
            print("⚠️ Texto vacío o inválido. No se reproducirá voz.")
            return

        # 🧠 Detección de idioma con fallback
        try:
            idioma_detectado = detect(texto)
            lang = "es" if idioma_detectado == "es" else "en"
        except Exception:
            lang = "en"

        print(f"🔊 Reproduciendo voz en idioma detectado: {lang}")
        tts = gTTS(text=texto, lang=lang)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            archivo_temp = tmp_file.name
            tts.save(archivo_temp)

        playsound(archivo_temp)
        if os.path.exists(archivo_temp):
            os.remove(archivo_temp)
