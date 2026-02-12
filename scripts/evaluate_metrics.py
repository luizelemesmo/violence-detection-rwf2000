"""
Gera métricas de avaliação (Matriz de Confusão, ROC, F1-Score).
Usa o modelo treinado para validar performance no conjunto de validação.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import VAL_DIR, MODELS_DIR, RESULTS_DIR, IMG_SIZE, NUM_FRAMES, CLASSES
from dataset import ViolenceVideoDataset
from model import get_model


def collect_predictions(model, dataloader, device):
    # Roda inferência em todo o dataset
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for videos, labels in tqdm(dataloader, desc="Avaliando"):
            videos = videos.to(device)
            outputs = model(videos)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASSES)
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de Confusão")

    # Anotações nas células
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=16)

    plt.colorbar(im, ax=ax, label="Qtd")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"-> CM salva: {save_path.name}")


def plot_roc_curve(y_true, y_probs, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlabel("Falsos Positivos")
    ax.set_ylabel("Verdadeiros Positivos")
    ax.set_title("Curva ROC")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"-> ROC salva: {save_path.name}")


def plot_metrics_bar(report_dict, save_path):
    classes = [c for c in CLASSES if c in report_dict]
    precision = [float(report_dict[c]["precision"]) for c in classes]
    recall = [float(report_dict[c]["recall"]) for c in classes]
    f1 = [float(report_dict[c]["f1-score"]) for c in classes]

    x = np.arange(len(classes))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - width, precision, width, label="Precisão", color="#2ecc71")
    ax.bar(x, recall, width, label="Recall", color="#3498db")
    ax.bar(x + width, f1, width, label="F1-Score", color="#e74c3c")

    ax.set_ylabel("Score")
    ax.set_title("Métricas por Classe")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"-> Barras salvas: {save_path.name}")


def main():
    model_path = MODELS_DIR / "best_violence_detector.pt"
    if not model_path.exists():
        print(f"Model não achado em {model_path}. Treine antes.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Carregando modelo...")
    model = get_model(num_classes=2)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    print("Carregando validação...")
    val_dataset = ViolenceVideoDataset(
        str(VAL_DIR),
        num_frames=NUM_FRAMES,
        img_size=IMG_SIZE,
        is_train=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )

    print("Gerando predições...")
    y_pred, y_true, y_probs = collect_predictions(model, val_loader, device)

    # Resumo no terminal
    print("\n" + "=" * 30)
    print("RESULTADOS")
    print("=" * 30)
    accuracy = (y_pred == y_true).mean() * 100
    print(f"Acurácia: {accuracy:.2f}%")

    report = classification_report(
        y_true, y_pred,
        target_names=CLASSES,
        output_dict=True,
        digits=4,
    )
    print("\nResumo detalhado:")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))

    # Salva metrics.json
    import json

    def to_serializable(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        return obj

    metrics = {
        "accuracy": float(accuracy),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": to_serializable(
            {k: v for k, v in report.items() if isinstance(v, dict)}
        ),
    }
    metrics_path = RESULTS_DIR / "evaluation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nJSON salvo em: {metrics_path}")

    # Gráficos
    print("\nPlotando gráficos...")
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_confusion_matrix(y_true, y_pred, RESULTS_DIR / "confusion_matrix.png")
    plot_roc_curve(y_true, y_probs, RESULTS_DIR / "roc_curve.png")
    plot_metrics_bar(report, RESULTS_DIR / "metrics_per_class.png")

    print("\nPronto!")


if __name__ == "__main__":
    main()
