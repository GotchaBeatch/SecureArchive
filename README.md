# SecureArchive: Privacy-First Corporate Knowledge Base

An air-gapped, autonomous AI assistant designed for secure retrieval and reasoning over sensitive corporate documentation. Built with **LangChain**, **vLLM**, and **ChromaDB**.

## 🛡️ The Mission

Modern enterprises face the "LLM Dilemma": leverage the power of Large Language Models or protect intellectual property from third-party data leaks. **SecureArchive** solves this by providing a fully local, high-performance RAG pipeline that never transmits data outside your firewall.

## 🚀 Key Corporate Features

- **Total Air-Gap Compatibility**: Runs entirely locally via **vLLM**, ensuring no internal documents ever leave your infrastructure.
- **Autonomous Reasoning (ReAct)**: Unlike standard search bars, this agent uses the **Reasoning and Acting** pattern to autonomously decide when to consult the knowledge base and how to synthesize complex answers.
- **Data Sanitization Pipeline**: Features a built-in preprocessing layer that uses RegEx to clean raw document content (removing redundant whitespace, excessive newlines, and PDF/Word artifacts) before indexing to improve retrieval relevance.
- **Persistent Vector Intelligence**: Indexes manuals, technical specs in the formats PDFs, Word docs and text files into a high-performance **ChromaDB** instance with disk-persistence.
- **Hardware Optimized**: Leverages **AWQ-Quantized models** to deliver enterprise-grade performance on standard consumer/consumer NVIDIA GPUs (min 8GB VRAM).

## 🛠️ Architecture Overview

- **Engine**: LangChain (ReAct Agent Framework)
- **Inference**: vLLM (Optimized Local Serving)
- **Vector Store**: ChromaDB
- **UI**: Gradio (Secure Intra-net Chat Portal)

## 🛠️ Prerequisites

- **Operating System**: Linux (Recommended for vLLM support).
- **Hardware**: NVIDIA GPU with at least 8GB VRAM (for the default 4B quantized model).
- **Software**:
  - [Docker](https://docs.docker.com/engine/install/) (with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html))

## 📦 Installation

1. **Clone the Repository**

2. **Create the Environment**

    ```bash
    python -m venv .venv
    source .venv/bin/activate
    ```

3. **Install Python Dependencies**

    ```bash
    pip install -r requirements.txt
    ```

## ⚙️ Configuration

1. **Prepare Your Documents**

    Place any files you want the agent to know about in the `documents/` folder. Supported formats:
    - **PDF** (`.pdf`)
    - **Word Documents** (`.docx`, `.doc`)
    - **Plain Text** (`.txt`)

2. **Model Configuration (Optional)**

    The project is configured to use `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit` by default. You can change the `MODEL_NAME` variable in `agent.py` if you wish to use a different model hosted on your vLLM instance.

## 🏃 Usage

### Step 1: Start the vLLM Server

Start the LLM inference server using Docker. This command mounts your HuggingFace cache to avoid re-downloading models.

```bash
sudo docker run --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface:Z \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai:latest \
    --model cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit \
    --gpu-memory-utilization 0.9 \
    --max-model-len 15000 \
    --enforce-eager
```

*Wait until you see "Uvicorn running on <http://0.0.0.0:8000>" in the logs.*

### Step 2: Run the Agent

**Option A: Command Line Interface (CLI)**
Run the agent directly in your terminal.

```bash
python agent.py
```

**Option B: Web Interface (Gradio)**
Launch a user-friendly chat interface in your browser.

```bash
python gradio_app.py
```

Open your browser to `http://localhost:7860`.

## 📄 License

[MIT](LICENSE)
