"""
Roda o modelo em um vídeo e mostra o resultado na tela com overlay.
Legal pra demonstrar o projeto funcionando.
"""

import argparse
from pathlib import Path
import cv2
import torch
import random # Add random import

from config import VAL_DIR, MODELS_DIR, IMG_SIZE, NUM_FRAMES, CLASSES
from dataset import SingleVideoDataset
from model import get_model


def get_prediction(model, video_path: str, device):
    dataset = SingleVideoDataset(video_path, num_frames=NUM_FRAMES, img_size=IMG_SIZE)
    video_tensor = dataset[0].unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        outputs = model(video_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    
    pred_class = probs.argmax().item()
    return pred_class, probs[0].item(), probs[1].item(), CLASSES[pred_class]


def play_video_with_prediction(video_path: str, pred_class: int, prob_fight: float, 
                               prob_nonfight: float, class_name: str, save_output: str = None):
    # Toca o vídeo usando OpenCV e desenha o resultado
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Erro ao abrir {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(save_output, fourcc, fps, (width, height))
    
    # Verde = Safe, Vermelho = Perigo!
    color = (0, 255, 0) if pred_class == 0 else (0, 0, 255)
    
    print(f"\nVídeo: {Path(video_path).name}")
    print(f"Predição: {class_name} (F: {prob_fight*100:.0f}% / NF: {prob_nonfight*100:.0f}%)")
    print("Espaço para pausar, 'q' para sair.")
    
    paused = False
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop infinito
                continue
            
            # Faixa preta no topo pra facilitar leitura
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            
            # Texto
            label_text = f"{class_name}: {max(prob_fight, prob_nonfight)*100:.1f}%"
            cv2.putText(frame, label_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            
            subtext = f"NonFight: {prob_nonfight*100:.0f}% | Fight: {prob_fight*100:.0f}%"
            cv2.putText(frame, subtext, (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if writer:
                writer.write(frame)
            
            cv2.imshow("Demo Violência", frame)
        
        key = cv2.waitKey(30 if not paused else 0) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            paused = not paused
    
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, help="Caminho do vídeo .avi")
    parser.add_argument("--sample", action="store_true", help="Pega um aleatório da validação")
    parser.add_argument("--save", type=str, help="Salva a demo num arquivo .mp4")
    parser.add_argument("--model", type=str, default=str(MODELS_DIR / "best_violence_detector.pt"))
    parser.add_argument("--num", type=int, default=1, help="Quantos vídeos tocar (se usar --sample)")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not Path(args.model).exists():
        print(f"Model não achado: {args.model}")
        return
    
    model = get_model(num_classes=2)
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    
    if args.video:
        videos = [Path(args.video)]
    elif args.sample:
        all_videos = list(VAL_DIR.glob("Fight/*.avi")) + list(VAL_DIR.glob("NonFight/*.avi"))
        if not all_videos:
            print("Não achei vídeos na validação.")
            return
        videos = random.sample(all_videos, min(args.num, len(all_videos)))
    else:
        print("Use --video ou --sample.")
        return
    
    for video_path in videos:
        pred_class, prob_nonfight, prob_fight, class_name = get_prediction(
            model, str(video_path), device
        )
        
        output_file = args.save
        if args.save and len(videos) > 1:
            # Se for salvar múltiplos, adiciona sufixo
            output_file = str(Path(args.save).with_stem(Path(args.save).stem + "_" + video_path.stem))
        
        play_video_with_prediction(
            str(video_path),
            pred_class, prob_fight, prob_nonfight, class_name,
            save_output=output_file
        )


if __name__ == "__main__":
    main()
