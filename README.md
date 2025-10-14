This project implements a voice-to-voice translation system between English and Spanish, developed as part of a Master's Thesis in Artificial Intelligence.
It combines speech recognition, machine translation using a custom Transformer model, and speech synthesis, creating a full pipeline that allows a user to speak in one language and hear the translation in the other.

🎤 Speech Recognition: Converts spoken input into text using a pre-trained ASR model (Whisper).

🧠 Neural Machine Translation (NMT): Translates text between English and Spanish using a custom Transformer built from scratch in PyTorch.

🔊 Speech Synthesis: Converts translated text back into speech (using gTTS).

🔁 Bidirectional Translation: Supports both English → Spanish and Spanish → English.

📈 Evaluation: Translation quality measured using the BLEU score.

🏗️ Architecture

The translation module is based on the Transformer architecture, composed of:

Encoder: Captures the context of the input sentence.

Decoder: Generates the translated output token by token.

Multi-Head Attention and Feed-Forward Networks to model complex linguistic dependencies.

| Parameter      | Value            |
| -------------- | ---------------- |
| d_model        | 512              |
| num_layers     | 6                |
| num_heads      | 8                |
| d_ff           | 2048             |
| dropout        | 0.1              |
| max_seq_length | 128              |
| optimizer      | Adam (lr=0.0001) |
