"""
Script pra testar o modelo em vídeos soltos ou da validação.
"""

import argparse
from pathlib import Path
import torch
import random

from config import VAL_DIR, MODELS_DIR, IMG_SIZE, NUM_FRAMES, CLASSES
from dataset import ViolenceVideoDataset, SingleVideoDataset
from model import get_model


def predict_video(model, video_path: str, device, num_frames: int = NUM_FRAMES):
    # Faz a inferência num vídeo único
    dataset = SingleVideoDataset(
        video_path,
        num_frames=num_frames,
        img_size=IMG_SIZE
    )
    video_tensor = dataset[0].unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(video_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = outputs.argmax(dim=1).item()
        confidence = probs[0][pred_class].item()
    
    return pred_class, confidence, CLASSES[pred_class]


def main():
    parser = argparse.ArgumentParser(description="Testar Detector de Violência")
    parser.add_argument("--video", type=str, help="Arquivo de vídeo .avi")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "best_violence_detector.pt"))
    parser.add_argument("--val-samples", type=int, default=5, help="Qtd de vídeos aleatórios da validação pra testar")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not Path(args.model).exists():
        print(f"Model não achado: {args.model}")
        return
    
    print(f"Carregando {args.model}...")
    model = get_model(num_classes=2)
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    if args.video:
        # Modo arquivo único
        print(f"\nAnalisando: {args.video}")
        pred_class, confidence, class_name = predict_video(model, args.video, device)
        print(f"Resultado: {class_name}")
        print(f"Confiança: {confidence*100:.2f}%")
        
        # Mostra as probabilidades
        probs = f"Fight={confidence*100:.1f}%" if pred_class == 1 else f"NonFight={confidence*100:.1f}%"
        print(f"Detalhe: {probs}")

    else:
        # Modo aleatório da validação
        print(f"\nTestando {args.val_samples} vídeos da validação aleatoriamente...")
        val_dataset = ViolenceVideoDataset(
            str(VAL_DIR),
            num_frames=NUM_FRAMES,
            img_size=IMG_SIZE,
            is_train=False
        )
        
        indices = random.sample(range(len(val_dataset)), min(args.val_samples, len(val_dataset)))
        
        correct = 0
        for idx in indices:
            video_tensor, label = val_dataset[idx]
            video_tensor = video_tensor.unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(video_tensor)
                pred = outputs.argmax(dim=1).item()
                probs = torch.softmax(outputs, dim=1)[0]
            
            video_name = Path(val_dataset.video_paths[idx]).name
            is_correct = (pred == label)
            correct += is_correct
            
            status = "✓" if is_correct else "✗"
            prob_fight = probs[1].item() * 100
            
            print(f"{status} {video_name} | Real: {CLASSES[label]} | Pred: {CLASSES[pred]} (Fight: {prob_fight:.1f}%)")
        
        print(f"\nAcurácia no teste rápido: {correct}/{len(indices)}")


if __name__ == "__main__":
    main()
