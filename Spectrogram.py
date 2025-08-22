import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import shutil

# Base folder containing all your audio files
base_folder = 'C:/Users/seana/OneDrive/Documents/tone_detection/Tone'

# Folder to save spectrograms organized by emotion
save_base = 'C:/Users/seana/OneDrive/Documents/tone_detection/Spectrograms_by_Emotion'
os.makedirs(save_base, exist_ok=True)

# Map for emotion names (optional, easier to read)
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# Loop through all files
for root, dirs, files in os.walk(base_folder):
    for file in files:
        if file.endswith('.wav'):
            audio_path = os.path.join(root, file)

            # Parse the 3rd number in the filename
            parts = file.split('-')
            emotion_code = parts[2]
            emotion_name = emotion_map.get(emotion_code, 'unknown')

            # Create folder for this emotion
            save_folder = os.path.join(save_base, emotion_name)
            os.makedirs(save_folder, exist_ok=True)

            # Load audio
            y, sr = librosa.load(audio_path, sr=None)

            # Generate mel spectrogram
            S = librosa.feature.melspectrogram(y=y, sr=sr)
            S_dB = librosa.power_to_db(S, ref=np.max)

            # Plot spectrogram (clean)
            plt.figure(figsize=(6, 6))
            librosa.display.specshow(
                S_dB, sr=sr, x_axis=None, y_axis=None, cmap='viridis')
            plt.axis('off')

            # Save spectrogram with original filename as .png
            save_path = os.path.join(
                save_folder, os.path.splitext(file)[0] + '.png')
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
            plt.close()

print("All spectrograms generated and sorted by emotion!")
