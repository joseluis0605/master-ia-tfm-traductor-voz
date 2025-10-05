import numpy as np
import sounddevice as sd
import whisper


class SpeechToText:
    def __init__(self, modelo="small", device="cpu", sample_rate=16000):
        print("🔧 Cargando modelo Whisper...")
        self.modelo = whisper.load_model(modelo, device=device)
        self.sample_rate = sample_rate

    def capturar_audio(self):
        print("🎙 Capturando sonido...")
        lista_grabacion = []

        def callback(indata, frames, time, status):
            if status:
                print(status)
            lista_grabacion.append(indata.copy())

        try:
            with sd.InputStream(callback=callback, samplerate=self.sample_rate, channels=1):
                print("Pulsa ENTER para detener la grabación.")
                input()
        except Exception as e:
            print(f"Error al capturar audio: {e}")
            return None, None

        audio_final = np.concatenate(lista_grabacion, axis=0)
        audio_final = audio_final.squeeze(axis=1)
        max_val = np.max(np.abs(audio_final))

        if max_val > 0:
            audio_final = audio_final / max_val
        else:
            audio_final = audio_final.astype("float32")

        return audio_final, self.sample_rate

    def transcribir(self):
        audio, sr = self.capturar_audio()
        if audio is None:
            return None

        print("🧠 Transcribiendo con Whisper...")
        texto_generado = self.modelo.transcribe(audio, fp16=False)
        texto = texto_generado["text"].strip()
        print(f"Texto transcrito: {texto}")
        return texto
