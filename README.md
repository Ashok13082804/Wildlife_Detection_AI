# 🌿 Wildlife Detection AI System (Offline Edition)

An AI-powered Wildlife Detection and Biological Classification platform built to run **100% offline**. It utilizes advanced PyTorch models (YOLOv8 + ResNet50) for fine-grained object localization and classification, along with a local Retrieval-Augmented Generation (RAG) system using ChromaDB, Sentence-Transformers, and Ollama to provide interactive biology tutoring.

---

## ✨ Features
- **Object Localization**: Uses YOLOv8 to detect animals and draw bounding boxes.
- **Fine-Grained Species Classification**: Uses ResNet50 to predict the exact species.
- **Visual AI Explainability**: Generates Grad-CAM attention heatmaps showing why the AI made a decision.
- **Offline RAG Knowledge Copilot**: Embeds local PDFs, TXTs, CSVs using `all-MiniLM-L6-v2` and answers questions using a local LLM.
- **Premium Glassmorphism UI**: Beautiful, fully responsive frontend with interactive image comparisons and real-time chat.
- **Reporting**: Export your scans to beautifully structured PDF reports.

---

## 🚀 Setup & Execution Instructions

Follow these instructions to run the application completely offline on your respective operating system.

### 🍎 macOS

**1. Create & Activate Virtual Environment**
Open Terminal in the project directory and run:
```bash
python3 -m venv venv
source venv/bin/activate
```

**2. Install Dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**3. Setup Offline AI Copilot (Ollama)**
- Download Ollama from [ollama.com](https://ollama.com).
- Open a separate Terminal and pull/run the local model:
```bash
ollama run llama3:8b
```

**4. Start the Application**
```bash
python app.py
```
Open your browser and navigate to: `http://localhost:5001`

---

### 🪟 Windows

**1. Create & Activate Virtual Environment**
Open PowerShell in the project directory and run:
```powershell
python -m venv venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\Activate.ps1
```

**2. Install Dependencies**
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**3. Setup Offline AI Copilot (Ollama)**
- Download the Ollama Windows installer from [ollama.com](https://ollama.com).
- Open a separate PowerShell or Command Prompt and run the local model:
```powershell
ollama run llama3:8b
```

**4. Start the Application**
```powershell
python app.py
```
Open your browser and navigate to: `http://localhost:5001`

---

## 🗂️ Adding Offline Data
To add new animals or information to the AI Copilot:
1. Navigate to the `knowledge_base` folder.
2. Drop in your `.txt`, `.csv`, or `.pdf` files.
3. Open the web app, go to the **Database / Admin** tab, and click **Rebuild Vector Store**. The AI will ingest the new data offline!
