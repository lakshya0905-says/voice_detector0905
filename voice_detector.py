import os
import librosa
import numpy as np

# =========================================
# DATASET PATH
# =========================================
DATASET_PATH = r"C:\Users\KIIT\Desktop\voice_detector\KAGGLE\audio"

# =========================================
# FEATURE EXTRACTION
# =========================================
def extract_features(file_path):

    try:
        # Load audio
        audio, sr = librosa.load(
            file_path,
            sr=22050,
            duration=10
        )

        # Remove silence
        audio, _ = librosa.effects.trim(audio)

        # MFCC
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=20
        )

        # Chroma
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=sr
        )

        # Spectral Contrast
        contrast = librosa.feature.spectral_contrast(
            y=audio,
            sr=sr
        )

        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(
            audio
        )

        features = np.hstack([
            np.mean(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.mean(contrast, axis=1),
            np.mean(zcr, axis=1)
        ])

        # Normalize features
        features = features / np.linalg.norm(features)

        return features

    except Exception as e:

        print("\nError processing:", file_path)
        print(e)

        return None

# =========================================
# LOAD DATASET
# =========================================
real_features = []
fake_features = []

folders = [
    ("REAL", real_features),
    ("FAKE", fake_features)
]

print("\nLoading dataset...")

for folder_name, feature_list in folders:

    folder_path = os.path.join(
        DATASET_PATH,
        folder_name
    )

    print("\nReading:", folder_path)

    if not os.path.exists(folder_path):

        print("Folder not found!")
        continue

    for file in os.listdir(folder_path):

        if file.lower().endswith(
            (".wav", ".mp3", ".ogg", ".flac")
        ):

            file_path = os.path.join(
                folder_path,
                file
            )

            features = extract_features(
                file_path
            )

            if features is not None:

                feature_list.append(features)

                print("Loaded:", file)

# =========================================
# CHECK DATA
# =========================================
if len(real_features) == 0 or len(fake_features) == 0:

    print("\nDataset missing!")
    exit()

# =========================================
# CREATE AVERAGE SIGNATURES
# =========================================
real_average = np.mean(
    np.array(real_features),
    axis=0
)

fake_average = np.mean(
    np.array(fake_features),
    axis=0
)

# Normalize averages
real_average = real_average / np.linalg.norm(real_average)
fake_average = fake_average / np.linalg.norm(fake_average)

print("\nDataset loaded successfully!")

# =========================================
# COSINE SIMILARITY
# =========================================
def cosine_similarity(a, b):

    return np.dot(a, b) / (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )
# =========================================
# ACCURACY TEST
# =========================================

correct = 0
total = len(real_features) + len(fake_features)

# Test REAL files
for feature in real_features:

    real_score = cosine_similarity(
        feature,
        real_average
    )

    fake_score = cosine_similarity(
        feature,
        fake_average
    )

    if real_score > fake_score:
        correct += 1

# Test FAKE files
for feature in fake_features:

    real_score = cosine_similarity(
        feature,
        real_average
    )

    fake_score = cosine_similarity(
        feature,
        fake_average
    )

    if fake_score > real_score:
        correct += 1

accuracy = (correct / total) * 100

print("\n========================")
print("MODEL EVALUATION")
print("========================")
print("Total Samples:", total)
print("Correct Predictions:", correct)
print("Accuracy: {:.2f}%".format(accuracy))
print("========================\n")

# =========================================
# TEST LOOP
# =========================================
while True:

    test_file = input(
        "\nEnter test audio path (or type exit): "
    )

    if test_file.lower() == "exit":
        break

    test_file = test_file.replace('"', '')

    if not os.path.exists(test_file):

        print("File not found!")
        continue

    test_features = extract_features(
        test_file
    )

    if test_features is not None:

        real_score = cosine_similarity(
            test_features,
            real_average
        )

        fake_score = cosine_similarity(
            test_features,
            fake_average
        )

        print("\nREAL Score:", real_score)
        print("FAKE Score:", fake_score)

        if real_score > fake_score:

            print("\nPrediction: REAL HUMAN VOICE")

        else:

            print("\nPrediction: FAKE / AI GENERATED VOICE")
            