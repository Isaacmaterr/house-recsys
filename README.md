# House Recommender — Ponta Grossa

Sistema de recomendação de imóveis baseado em rede neural + busca vetorial.  
Dado o perfil de um comprador, o modelo sugere as casas mais relevantes do catálogo.

---

## Como funciona

```
Dados do comprador
       │
       ▼
  Codificação em vetor  ◄─── histórico de compras + dados demográficos
       │
       ├──► ChromaDB (cosine similarity) → 100 candidatos
       │
       └──► Rede Neural (TensorFlow.js)  → score de 0–100% por candidato
                                                │
                                                ▼
                                     Top 10 recomendações
```

### Codificação dos imóveis

Cada casa é representada como um vetor com:

| Feature | Tipo |
|---|---|
| Valor de venda | Numérico normalizado |
| Quartos | Numérico normalizado |
| Banheiros | Numérico normalizado |
| Suítes | Numérico normalizado |
| Vagas de garagem | Numérico normalizado |
| Idade média dos compradores | Numérico normalizado |
| Renda salarial média | Numérico normalizado |
| Tamanho de família médio | Numérico normalizado |
| Qtd. de carros média | Numérico normalizado |
| Bairro | One-hot encoding (peso 0.15) |

### Codificação do usuário

- **Com histórico de compras:** média dos vetores das casas já compradas
- **Sem histórico:** vetor de zeros para features da casa + dados demográficos normalizados

### Arquitetura da rede neural

```
Input  →  Dense(128, relu)  →  Dropout(0.3)
       →  Dense(64,  relu)  →  Dropout(0.2)
       →  Dense(32,  relu)
       →  Dense(1,   sigmoid)
```

- **Tarefa:** classificação binária — o usuário compraria esta casa? (0 ou 1)
- **Otimizador:** Adam (lr = 0.001)
- **Loss:** Binary Crossentropy
- **Class weights:** balanceamento automático para compensar o desbalanceamento positivo/negativo
- **Épocas:** 100 | **Batch:** 32 | **Validation split:** 20%

---

## Stack

| Tecnologia | Papel |
|---|---|
| **TensorFlow.js (tfjs-node)** | Treinamento e inferência da rede neural |
| **ChromaDB** | Banco vetorial — pré-filtragem por similaridade de cosseno |
| **Node.js** | Runtime |
| **Docker / Docker Compose** | Ambiente isolado e reproduzível |

---

## Pré-requisitos

- [Docker](https://www.docker.com/) instalado e rodando

---

## Rodando o projeto

**1. Subir os containers**

```bash
make up
```

Isso inicia o container `ml-tensorflow` (Node.js) e o `ml-chromadb` na mesma rede interna.

**2. Executar o sistema de recomendação**

```bash
make run
```

O script vai:
1. Carregar `data/casas_ponta_grossa.csv` e `data/compradores.json`
2. Indexar todos os imóveis no ChromaDB
3. Carregar o modelo salvo em `model/` — ou treinar do zero se não existir
4. Imprimir as top 10 recomendações para cada perfil de exemplo

**3. Debug com inspetor Node.js** *(opcional)*

```bash
make debug
```

Abre a porta `9229` para conectar o debugger do VS Code ou Chrome DevTools.

---

## Estrutura

```
.
├── data/
│   ├── casas_ponta_grossa.csv   # catálogo de imóveis
│   └── compradores.json         # histórico de compradores
├── model/
│   ├── model.json               # arquitetura da rede salva
│   └── weights.bin              # pesos treinados
├── index.js                     # pipeline completo
├── docker-compose.yml
├── Dockerfile
├── Makefile
└── package.json
```

---

## Exemplo de saída

```
=== Recomendações para Isaac ===
 1. [87.3%] 149078-4 | Bairro: Jardim Carvalho | Valor: R$ 380.000 | 3q 2bh 2vg
 2. [81.6%] 132860-4 | Bairro: Uvaranas       | Valor: R$ 290.000 | 2q 1bh 1vg
 ...

=== Recomendações para Carlos (já tem 132860-4) ===
 1. [79.1%] 201453-1 | Bairro: Centro          | Valor: R$ 450.000 | 4q 3bh 2vg
 ...
```

> Imóveis já comprados pelo usuário podem ser excluídos da recomendação passando a lista para `recommend(..., exclude)`.

---

## Modelo persistido

Na primeira execução o modelo é treinado e salvo em `model/`. Nas execuções seguintes ele é carregado diretamente, pulando o treinamento. Para retreinar do zero, basta deletar a pasta `model/`.

```bash
rm -rf model/
make run
```
