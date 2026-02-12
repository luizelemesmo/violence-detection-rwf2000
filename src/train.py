"""
Script de treinamento.
Roda o loop principal de treino e validação, salvando os melhores modelos.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from tqdm import tqdm

from config import (
    TRAIN_DIR, VAL_DIR, MODELS_DIR, RESULTS_DIR,
    IMG_SIZE, NUM_FRAMES, BATCH_SIZE, NUM_EPOCHS,
    LEARNING_RATE, WEIGHT_DECAY, DEVICE, CLASSES
)
from dataset import ViolenceVideoDataset
from model import get_model


def train_epoch(model, dataloader, criterion, optimizer, device, scaler=None):
    # Loop de treino de uma época
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None
    pin_memory = device.type == "cuda"
    
    pbar = tqdm(dataloader, desc="Treinando")
    
    for videos, labels in pbar:
        videos = videos.to(device, non_blocking=pin_memory)
        labels = labels.to(device, non_blocking=pin_memory)
        
        optimizer.zero_grad()
        
        # Mixed Precision é vida (economiza VRAM e acelera)
        if use_amp:
            with autocast("cuda"):
                outputs = model(videos)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # Fallback pra FP32 padrão
            outputs = model(videos)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": f"{100.0 * correct / total:.2f}%"
        })
    
    return total_loss / len(dataloader), 100.0 * correct / total


def validate(model, dataloader, criterion, device):
    # Loop de validação (sem backprop)
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    pin_memory = device.type == "cuda"
    
    with torch.no_grad():
        for videos, labels in tqdm(dataloader, desc="Validando"):
            videos = videos.to(device, non_blocking=pin_memory)
            labels = labels.to(device, non_blocking=pin_memory)
            
            outputs = model(videos)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Treinamento do Detector de Violência")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Total de épocas")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Tamanho do batch")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate inicial")
    parser.add_argument("--num-frames", type=int, default=NUM_FRAMES, help="Frames por vídeo")
    parser.add_argument("--workers", type=int, default=4, help="Threads do DataLoader")
    parser.add_argument("--use-cache", action="store_true", help="Usa cache .npy se disponível")
    args = parser.parse_args()
    
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # --- Datasets ---
    print("Preparando dados...")
    train_dataset = ViolenceVideoDataset(
        str(TRAIN_DIR),
        num_frames=args.num_frames,
        img_size=IMG_SIZE,
        is_train=True,
        use_cache=args.use_cache
    )
    val_dataset = ViolenceVideoDataset(
        str(VAL_DIR),
        num_frames=args.num_frames,
        img_size=IMG_SIZE,
        is_train=False,
        use_cache=args.use_cache
    )
    
    # --- DataLoaders ---
    # Workers > 0 ajuda muito a não deixar a GPU esperando o disco
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True if device.type == "cuda" else False,
        prefetch_factor=4 if args.workers > 0 else None,
        persistent_workers=True if args.workers > 0 else False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True if device.type == "cuda" else False,
        prefetch_factor=4 if args.workers > 0 else None,
        persistent_workers=True if args.workers > 0 else False,
    )
    
    print(f"Treino: {len(train_dataset)} | Validação: {len(val_dataset)}")
    
    # --- Modelo ---
    model = get_model(num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    
    # Scheduler pra reduzir o LR se o loss estagnar
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )
    
    scaler = GradScaler() if device.type == "cuda" else None
    
    # --- Train Loop ---
    best_val_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    print("\nComeçando o treino...")
    
    for epoch in range(args.epochs):
        print(f"\nÉpoca {epoch + 1}/{args.epochs}")
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_acc)
        
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        
        print(f"Train -> Loss: {train_loss:.4f} | Acc: {train_acc:.2f}%")
        print(f"Val   -> Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%")
        
        # Salva o melhor
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = MODELS_DIR / "best_violence_detector.pt"
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
            }, save_path)
            print(f"-> Novo recorde! Modelo salvo.")
        
        if (epoch + 1) % 5 == 0:
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
            }, MODELS_DIR / f"checkpoint_epoch_{epoch + 1}.pt")
    
    print(f"\nFim! Melhor acc: {best_val_acc:.2f}%")
    
    import json
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
