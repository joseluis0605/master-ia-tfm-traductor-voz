from TFM.Speech_to_Text.captura_audio import SpeechToText
from TFM.Traductor.traductor import TraductorTransformer
from TFM.Text_to_Speech.voz import TTS


class AsistenteTraduccion:
    def __init__(self):
        self.speech_to_text = SpeechToText(modelo="small", device="cpu")
        self.traductor = TraductorTransformer("../Entrenamiento/modelo_entrenado.pth", device="cpu")
        self.tts = TTS()

    def ejecutar(self):
        texto_origen = self.speech_to_text.transcribir()
        if not texto_origen:
            print("️No se capturó texto.")
            return

        traduccion = self.traductor.traducir(texto_origen)
        self.tts.hablar(traduccion)


if __name__ == "__main__":
    asistente = AsistenteTraduccion()
    asistente.ejecutar()
