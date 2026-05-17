# 🤖 Prompt Engineering For Multi-Agent Systems — TP1

> **Exploration des techniques de Prompt Engineering appliquées à l'interaction avec des LLMs et à l'analyse de sentiments sur des avis Amazon**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=for-the-badge&logo=openai&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-Ultra--Fast-F55036?style=for-the-badge)
![Ollama](https://img.shields.io/badge/Ollama-Local-333333?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

---

## 🎯 Objectifs du TP

Ce TP explore l'utilisation de Python pour interagir avec plusieurs LLMs (OpenAI, Ollama, Groq) et applique les techniques de Prompt Engineering sur un cas concret d'analyse de sentiments.

Les compétences couvertes :

- Interaction avec des LLMs via LangChain et API HTTP
- Tokenisation avec `tiktoken`
- Prompting : Zero-Shot, Few-Shot, Chain-of-Thought
- Capacités multimodales : génération et description d'images
- **Use Case Application** : Analyse de sentiments sur avis Amazon

---

## 📁 Structure du Projet

```
📦 agentic_project1/
├── 📜 tp1.ipynb                  # Notebook principal : LLMs + Prompt Engineering
├── 📜 amazon_sentiment.ipynb     # Use case application : Amazon Polarity
├── 📂 images/                    # Captures de résultats
├── 📜 .env                       # Clés API (non versionné)
├── 📜 requirements.txt           # Dépendances Python
├── 📜 pyproject.toml             # Configuration du projet
└── 📜 README.md
```

---

## 🔧 Installation

### Prérequis

- Python **3.10+**
- [Ollama](https://ollama.ai/) installé localement *(pour les modèles locaux)*
- Clés API **OpenAI** et **Groq**

### Étapes

```bash
# 1. Cloner le repository
git clone https://github.com/TON_USERNAME/agentic_project1.git
cd agentic_project1

# 2. Créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Configurer les variables d'environnement
# Créer un fichier .env avec :
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...

# 5. Lancer Jupyter
jupyter notebook
```

---

## 🧪 Partie 1 — Interaction avec les LLMs

### Tokenisation avec Tiktoken

```python
import tiktoken

encoding = tiktoken.encoding_for_model("gpt-4o")
tokens = encoding.encode("C'est quoi un Agent AI ?")
print(f"Nombre de tokens : {len(tokens)}")
```

### Prompting OpenAI

```python
from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage

model = ChatOpenAI(model="gpt-4o", temperature=0)
response = model.invoke([
    SystemMessage("You are a helpful assistant. Output in Markdown."),
    HumanMessage("C'est quoi un Agent AI ?")
])
```

### Prompting Ollama (Local)

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")
response = llm.invoke([
    SystemMessage("You are a helpful assistant."),
    HumanMessage("C'est quoi un Agent AI ?")
])
```

### Prompting Groq

```python
from langchain_groq import ChatGroq

llm = ChatGroq(model="openai/gpt-oss-120b")
response = llm.invoke([
    SystemMessage("You are a helpful assistant."),
    HumanMessage("C'est quoi un Agent AI ?")
])
```

---

## 🖼️ Partie 2 — Capacités Multimodales

### Génération d'image (Text to Image)

```python
llm_with_tools = ChatOpenAI(model="gpt-4o").bind_tools([
    {"type": "image_generation", "quality": "high"}
])
response = llm_with_tools.invoke([HumanMessage("Un chat qui code du Java")])
```

### Description d'image (Image to Text)

```python
import base64

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

img_b64 = encode_image("img.png")
response = model.invoke([HumanMessage(content=[
    {"type": "text", "text": "Qu'est-ce que tu vois dans cette image ?"},
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
])])
```

---

## 🛒 Partie 3 — Use Case Application : Analyse de Sentiments Amazon

### Dataset : Amazon Polarity

Le dataset `amazon_polarity` (HuggingFace) contient des millions d'avis clients Amazon annotés positif/négatif. Il diffère du dataset IMDB (films) par :

| Caractéristique | IMDB | Amazon Polarity |
|----------------|------|----------------|
| Domaine | Avis de films | Avis produits Amazon |
| Taille | 25 000 | 3 600 000 |
| Langage | Critique cinéma, nuancé | Direct, concret |
| Mots-clés forts | Moins fréquents | `broken`, `love it`, `waste of money`... |

### Pipeline d'évaluation

```
Dataset Amazon
     │
     ├──► Examples Pool  ──► Few-Shot Examples ──► Prompt Assembly
     │                                                    │
     └──► Gold Examples (20) ◄──────────────────────────►│
                                                          │
                                               evaluate_prompt()
                                                          │
                                               Micro F1-Score
```

### Les 3 Stratégies de Prompting

**Zero-Shot** — Aucun exemple, instruction directe :
```
Classify the sentiment of Amazon product reviews as 'positive' or 'negative'.
Answer only 'positive' or 'negative'. Do not explain your answer.
```

**Few-Shot** — 8 exemples équilibrés (4 positifs + 4 négatifs) organisés aléatoirement pour éviter les biais de récence et de l'étiquette majoritaire.

**Chain-of-Thought (CoT)** — Instructions de raisonnement étape par étape :
```
1. Carefully read the review and think through the sentiment options
2. Consider key signals: rating words (excellent, terrible, broken, love, waste...)
3. Estimate the probability of the review being positive
```

### Évaluation sur 10 Runs

```python
num_eval_runs = 10
few_shot_performance = []

for _ in tqdm(range(num_eval_runs)):
    examples = create_examples(examples_df)
    few_shot_prompt = create_prompt(few_shot_system_message, examples, user_message_template)
    score = evaluate_prompt(few_shot_prompt, gold_examples, user_message_template, model)
    few_shot_performance.append(score)

print(f"F1 Moyen : {np.mean(few_shot_performance):.4f}")
print(f"Std      : {np.std(few_shot_performance):.2e}")
```

---

## 📊 Modèles Utilisés

| Plateforme | Modèle | Avantage | Multimodal |
|-----------|--------|----------|-----------|
| ☁️ **OpenAI** | `gpt-4o` | Haute capacité, cloud | ✅ Vision + Génération |
| 🏠 **Ollama** | `llama3.2` | Local, 100% privé | ❌ |
| ⚡ **Groq** | `openai/gpt-oss-120b` | Ultra-rapide | ❌ |

---

## 🔐 Bonnes Pratiques

- 🔑 Clés API stockées dans `.env` *(ignoré par `.gitignore`)*
- 🛡️ Gestion des erreurs avec `try/except`
- ✅ Validation des réponses avant parsing
- 📉 Contrôle des tokens avec `tiktoken`

---

## 📚 Références

- [LangChain Documentation](https://docs.langchain.com/)
- [OpenAI API Reference](https://platform.openai.com/docs)
- [Groq Documentation](https://console.groq.com/docs)
- [Ollama Models](https://ollama.ai/library)
- [Amazon Polarity Dataset — HuggingFace](https://huggingface.co/datasets/amazon_polarity)
- [tiktoken — OpenAI Tokenizer](https://github.com/openai/tiktoken)

---

**👨‍💻 Auteur : [TON NOM]**  
**📅 Mai 2026 · 🎓 TP1 — Prompt Engineering for Multi-Agent Systems · ENSET**
