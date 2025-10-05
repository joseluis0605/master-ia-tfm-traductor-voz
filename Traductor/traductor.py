import torch
from TFM.Transformer_Bloque.Transformer import Transformer
from TFM.Tokenizador.Tokenizador import TokenizadorBatch
import pandas as pd
import re

class TraductorTransformer:
    def __init__(self, ruta_pesos, device="cpu", vocab_path=None):
        """
        Inicializa el modelo Transformer y el tokenizador.

        :param ruta_pesos: ruta del archivo .pth con pesos entrenados
        :param device: "cpu" o "cuda"
        :param vocab_path: ruta al vocabulario usado en entrenamiento (opcional, para asegurar compatibilidad)
        """
        self.device = torch.device(device)
        print("🔧 Inicializando modelo Transformer...")

        # === Hiperparámetros del modelo ===
        self.src_vocab_size = 250006
        self.tgt_vocab_size = 250006
        self.d_model = 512
        self.num_heads = 8
        self.num_layers = 6
        self.d_ff = 2048
        self.max_seq_length = 128
        self.dropout = 0.1

        # === Modelo ===
        self.model = Transformer(
            self.src_vocab_size,
            self.tgt_vocab_size,
            self.d_model,
            self.num_heads,
            self.num_layers,
            self.d_ff,
            self.max_seq_length,
            self.dropout
        ).to(self.device)

        # === Cargar pesos entrenados ===
        print("📂 Cargando pesos desde:", ruta_pesos)
        self.model.load_state_dict(torch.load(ruta_pesos, map_location=self.device))
        self.model.eval()

        # === Inicializar tokenizador ===
        # Si pasas vocab_path, úsalo para garantizar compatibilidad
        self.tokenizador = TokenizadorBatch(
            max_length=64,
            batch_size=1,
            device=self.device,
        )

    def traducir(self, texto_no_limpio, max_len_dec=50):
        """Traduce una frase de entrada usando el modelo Transformer entrenado."""
        print(f"\n🗣 Traduciendo texto: {texto_no_limpio}")

        texto = self.limpiar_texto(texto_no_limpio)
        texto = texto.rstrip(".")
        print(texto)

        # --- Tokenización de entrada ---
        entrada_encoder, _ = self.tokenizador.tokenizar_fila(texto, texto)
        entrada_encoder = entrada_encoder.squeeze(0).unsqueeze(0)  # [1, seq_len]

        # 🔍 Depuración: tokens de entrada
        print("🔢 Tokens de entrada (encoder):", entrada_encoder.tolist())

        # --- Tokens especiales ---
        bos_token_id = self.tokenizador.modelo_tokenizador.bos_token_id
        eos_token_id = self.tokenizador.modelo_tokenizador.eos_token_id

        # --- Inicialización del decoder ---
        dec_input = torch.tensor([[bos_token_id]], device=self.device)
        salida_ids = []

        # --- Generación paso a paso ---
        for _ in range(max_len_dec):
            with torch.no_grad():
                output = self.model(entrada_encoder, dec_input)
                next_token = output[:, -1, :].argmax(-1).item()
                salida_ids.append(next_token)
                dec_input = torch.cat(
                    [dec_input, torch.tensor([[next_token]], device=self.device)], dim=1
                )
                if next_token == eos_token_id:
                    break

        # 🔍 Depuración: tokens generados
        print("🔢 Tokens generados (decoder):", salida_ids)

        # --- Decodificar IDs a texto ---
        prediccion = self.tokenizador.modelo_tokenizador.decode(
            salida_ids, skip_special_tokens=True
        )

        # 🔹 Validación: si la predicción es vacía o solo puntuación
        if not prediccion.strip() or prediccion.strip() in [".", ",", "!", "?"]:
            print("⚠️ La traducción generada parece vacía o inválida.")
            return ""

        print(f"✅ Traducción generada: {prediccion}")
        return prediccion


    def limpiar_texto(self, texto, min_len=1, max_len=128, to_lower=True):
        """
        Limpia un texto individual para que sea compatible con el modelo.

        Args:
            texto: cadena de texto a limpiar
            min_len: longitud mínima de palabras
            max_len: longitud máxima de palabras
            to_lower: convertir a minúsculas

        Returns:
            Texto limpio o None si no cumple los criterios de longitud.
        """
        if not texto:
            return None

        # Quitar espacios al inicio y final
        texto = texto.strip()

        # Convertir a minúsculas si se desea
        if to_lower:
            texto = texto.lower()

        # Quitar comillas dobles
        texto = texto.replace('"', '')

        # Quitar caracteres no imprimibles excepto acentos y puntuación básica
        texto = re.sub(r'[^\x20-\x7EáéíóúñÁÉÍÓÚÑüÜ¡¿.,!?;:()\[\]{}\-\'\" ]+', '', texto)

        # Filtrar por número de palabras
        num_palabras = len(texto.split())
        if num_palabras < min_len or num_palabras > max_len:
            return None

        return texto
