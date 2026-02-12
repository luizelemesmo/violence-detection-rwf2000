# Detecção de Violência em Vídeos (RWF-2000)

Implementação de um sistema de detecção de violência em vídeos utilizando Deep Learning e o dataset **RWF-2000**.
O projeto utiliza uma **ResNet18** como extrator de características frame-a-frame, combinando as predições através de uma estratégia de *Late Fusion* (média dos scores) para classificar o vídeo inteiro.

## Sobre o Dataset

O **RWF-2000** contém 2000 clipes de vídeo capturados por câmeras de vigilância, com duração de 5 segundos (30 fps), divididos em:
- **Fight**: Cenas com agressão física e violência.
- **NonFight**: Cenas de movimento intenso, interações normais ou abraços (classes difíceis para evitar falsos positivos).

> **Atenção**: O dataset não está incluído neste repositório devido ao tamanho (~2GB).
> É necessário baixá-lo via [Papers With Code](https://paperswithcode.com/dataset/rwf-2000) ou fonte oficial e organizá-lo na pasta `RWF-2000/`.

Estrutura esperada:
```
RWF-2000/
  ├── train/
  │   ├── Fight/
  │   └── NonFight/
  └── val/
      ├── Fight/
      └── NonFight/
```

## Configuração do Ambiente

Recomenda-se o uso de um ambiente virtual para isolar as dependências.

```bash
# Criar e ativar o ambiente
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

# Instalar bibliotecas
pip install -r requirements.txt
```

## Como Utilizar

### 1. Otimização de Dados (Recomendado)

O treinamento direto em arquivos `.avi` pode ser lento devido à decodificação de vídeo em tempo real. O script abaixo extrai os frames e os salva como arquivos NumPy (`.npy`), acelerando drasticamente o carregamento.

```bash
python src/preprocess_cache.py
```

### 2. Treinamento

Para treinar o modelo do zero:

```bash
# Se rodou o preprocessamento (mais rápido):
python src/train.py --use-cache

# Se preferir ler direto dos vídeos:
python src/train.py
```

Principais argumentos:
- `--epochs`: Número de épocas (padrão: 20)
- `--batch-size`: Tamanho do lote (padrão: 16)
- `--lr`: Taxa de aprendizado
- `--workers`: Threads para carregamento de dados

### 3. Avaliação e Métricas

Para gerar a matriz de confusão, curvas ROC e relatório de métricas (F1-Score, Precisão, Recall) no conjunto de validação:

```bash
python scripts/evaluate_metrics.py
```
Os resultados serão salvos na pasta `results/`.

### 4. Inferência (Demo)

Para testar o modelo em vídeos novos ou visualizar o funcionamento em tempo real (overlay com probabilidades):

```bash
# Testar em um vídeo específico
python scripts/demo_video.py --video "caminho/do/video.avi"

# Testar em uma amostra aleatória do conjunto de validação
python scripts/demo_video.py --sample

# Salvar o resultado em vídeo
python scripts/demo_video.py --sample --save output.mp4
```

## Estrutura do Código

- **`src/`**: Núcleo do projeto.
    - `dataset.py`: Carregamento e pré-processamento (Pipeline PyTorch).
    - `model.py`: Definição da arquitetura (ResNet18 adaptada).
    - `train.py`: Loop de treinamento e validação.
- **`scripts/`**: Utilitários para inferência e análise.
    - `evaluate_metrics.py`: Geração de gráficos e métricas detalhadas.
    - `demo_video.py`: Visualização em tempo real.
- **`models/`**: Onde os checkpoints (`.pt`) são salvos.

## Referência

Baseado no artigo original do RWF-2000:
*Cheng, M., Cai, K., & Li, M. (2021). RWF-2000: An Open Large Scale Video Database for Violence Detection.*
