# Detecção de Violência em Vídeos (RWF-2000)

Projeto de visão computacional pra detectar violência em vídeos de vigilância usando o dataset **RWF-2000**.
A ideia é usar uma ResNet18 pra extrair features de cada frame e fazer a média das predições (late fusion). Simples e funciona bem.

## Dataset

O dataset RWF-2000 tem uns 2000 vídeos de 5 segundos (30fps) divididos em duas classes:
- **Fight** (briga/violência física)
- **NonFight** (movimento normal, abraços etc - pra confundir o modelo)

> **Importante**: O dataset tem ~2GB, então não tá no repo.
> Baixe no [Papers With Code](https://paperswithcode.com/dataset/rwf-2000) e jogue na pasta `RWF-2000/`.
> A estrutura tem que ficar assim:
> `train/Fight`, `train/NonFight`, `val/Fight`, `val/NonFight`.

## Como rodar

### 1. Setup

Cria um venv aí pra não bagunçar seu sistema:

```bash
python -m venv venv
# No Windows: venv\Scripts\activate
# No Mac/Linux: source venv/bin/activate

pip install -r requirements.txt
```

### 2. Otimização (Opcional mas recomendado)

O gargalo do treino é ficar lendo `.avi` toda hora. Fiz um script `preprocess_cache.py` que salva os frames em `.npy`.
Roda ele uma vez e o treino voa depois:

```bash
python src/preprocess_cache.py
```

### 3. Treino

Se rodou o cache:
```bash
python src/train.py --use-cache
```

Se não, vai direto (mas demora mais):
```bash
python src/train.py
```

Dá pra ajustar epochs, batch size etc. Dá uma olhada no `--help` ou no código.

### 4. Testando o modelo

Quer ver se funciona mesmo? Tem uns scripts na pasta `scripts/`:

**Ver métricas (Matriz de confusão, ROC, F1):**
```bash
python scripts/evaluate_metrics.py
```
Isso salva uns gráficos bonitos na pasta `results/`.

**Testar num vídeo específico:**
```bash
python scripts/predict.py --video "caminho/do/video.avi"
```

**Demo Visual (Overlay):**
Esse é legal pra mostrar. Roda o vídeo desenhando a probabilidade de violência em tempo real.
```bash
# Pega um aleatório da validação
python scripts/demo_video.py --sample

# Ou num arquivo seu
python scripts/demo_video.py --video "briga_na_rua.avi"
```

## Estrutura dos Arquivos

- `src/`: O código fonte de verdade (dataset, modelo, treino).
- `scripts/`: Scripts auxiliares pra avaliar e rodar demo.
- `docs/`: Documentação mais detalhada do projeto.
- `models/`: Onde ficam os pesos salvos (`.pt`).

## Referência

Baseado no paper do RWF-2000:
Cheng, M., Cai, K., & Li, M. (2021). RWF-2000: An Open Large Scale Video Database for Violence Detection.
