# synt
POC- genere en text to speech des dialogues francais/anglais

## préparation de l envionnement

```
conda create -n voice_env python==3.11.9 pip
conda activate voice_env
pip install -r requirements.txt
```

Si CUDA :
```
 pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

```


## Lancement de la génération

Editer le fichier input.txt, avec les dialogues, vocabulaire a traduire.

```
python main.py --input input.txt --output dialogue_final.wav --speaker_fr fr_sample.wav --speaker_en en_sample.wav
```

Ce dépot utilise les voix du depot hugging https://huggingface.co/coqui/XTTS-v2/tree/main/samples
Pour un rendu de meilleur qualité utiliser échantillons plus qualitatif.

