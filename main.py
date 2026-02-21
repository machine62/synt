import os
import argparse
from pydub import AudioSegment
import torch
import sys
import torch.serialization
try:
    from TTS.tts.configs.xtts_config import XttsConfig
    torch.serialization.add_safe_globals([XttsConfig])
except ImportError:
    pass
original_load = torch.load
def patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return original_load(*args, **kwargs)
torch.load = patched_load
# -------------------------------

from TTS.api import TTS

def process_text_to_speech(input_file, output_file, speaker_fr, speaker_en):
    # CUDA  ?
    print("--- Diagnostic Matériel & Logiciel ---")
    print(f"Version de Python : {sys.version}")
    print(f"Version de PyTorch : {torch.__version__}")
    
    if torch.cuda.is_available():
        device = "cuda"
        print(f"CUDA est disponible ! Carte détectée : {torch.cuda.get_device_name(0)}")
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = "cpu"
        print("ALERTE : CUDA n'est PAS disponible. Le script tournera sur le CPU (lent).")
    print("----------------------------")

    # Tentative d'importation de Transformers pour forcer le chargement si nécessaire
    try:
        import transformers
        print(f"Version de Transformers : {transformers.__version__}")
    except ImportError:
        print("Erreur : Transformers n'est pas installé correctement.")

    # Chargement du modèle XTTS v2
    print("Chargement du modèle Coqui TTS (XTTS v2)... cela peut prendre un moment la première fois.")
    try:
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    except Exception as e:
        print(f"Erreur lors du chargement du modèle : {e}")
        return

    segments = []
    
    # Lecture du fichier texte ligne par ligne 
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    temp_files = []
    
    print(f"Traitement de {len(lines)} lignes...")
    
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
            
        # Détection de la langue et du texte
        if line.lower().startswith("fr:"):
            lang = "fr"
            text = line[3:].strip()
            speaker = speaker_fr
        elif line.lower().startswith("en:"):
            lang = "en"
            text = line[3:].strip()
            speaker = speaker_en
        else:
            # Par défaut Français 
            lang = "fr"
            text = line
            speaker = speaker_fr

        if not text:
            continue

        temp_path = f"temp_segment_{i}.wav"
        print(f"Génération du segment {i+1} ({lang}): {text[:50]}...")
        
        # Synthèse vocale
        tts.tts_to_file(
            text=text,
            speaker_wav=speaker,
            language=lang,
            file_path=temp_path
        )
        
        segments.append(AudioSegment.from_wav(temp_path))
        temp_files.append(temp_path)

    # Fusion !!!!!!!!
    if segments:
        print(f"Fusion de {len(segments)} segments dans {output_file}...")
        combined = segments[0]
        for segment in segments[1:]:
            # on ajoute temporaisation entre les elements 
            combined += AudioSegment.silent(duration=500)
            combined += segment
            
        combined.export(output_file, format="wav")
        print("Génération terminée avec succès !")
    else:
        print("Aucun texte valide n'a été trouvé pour la génération.")

    # Nettoyage des fichiers temporaires
    for f in temp_files:
        if os.path.exists(f):
            os.remove(f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Générateur de dialogue multilingue avec XTTS v2")
    parser.add_argument("--input", default="input.txt", help="Fichier texte source")
    parser.add_argument("--output", default="output.wav", help="Fichier audio de sortie")
    parser.add_argument("--speaker_fr", default="speaker_fr.wav", help="Fichier wav de référence pour le Français")
    parser.add_argument("--speaker_en", default="speaker_en.wav", help="Fichier wav de référence pour l'Anglais")
    
    args = parser.parse_args()
    
    # Vérification des fichiers de voix
    if not os.path.exists(args.speaker_fr) or not os.path.exists(args.speaker_en):
        print("Attention : Les fichiers de voix de référence (speaker_fr.wav/speaker_en.wav) sont manquants.")

    process_text_to_speech(args.input, args.output, args.speaker_fr, args.speaker_en)
