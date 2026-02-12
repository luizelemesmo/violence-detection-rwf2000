"""
Configurações globais do projeto.
Centraliza caminhos e hiperparâmetros.
"""

import os
from pathlib import Path

# --- Caminhos ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "RWF-2000"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# --- Dados ---
CLASSES = ["NonFight", "Fight"]
NUM_CLASSES = len(CLASSES)

# Configurações de vídeo
IMG_SIZE = 224          # Input da ResNet
NUM_FRAMES = 16         # Total de frames por vídeo
FRAME_SAMPLE_RATE = 2   # Pula frames se necessário

# --- Treinamento ---
BATCH_SIZE = 16
NUM_EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
DEVICE = "cuda"  # O código trata fallback pra CPU automaticamente

# Garante que as pastas de saída existam
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
