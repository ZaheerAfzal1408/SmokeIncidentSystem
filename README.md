# Smoke Incident System: Autonomous Multi-Agent Industrial Monitoring

![Industrial Monitoring Status](https://img.shields.io/badge/Status-Operational-success)
![AI Engine](https://img.shields.io/badge/Engine-LSTM%20Autoencoder-blue)
![Architecture](https://img.shields.io/badge/Architecture-Multi--Agent-orange)

The **Smoke Incident System** is a high-fidelity industrial safety platform designed for autonomous smoke alarm monitoring and incident detection. It transitions standard IoT sensor telemetry into actionable, human-readable diagnostics through a sophisticated hierarchy of deep learning models and reasoning agents.

---

## 🚀 Key Features

*   **Autonomous Monitoring Pipeline**: A persistent background task (`backend/main.py`) that monitors raw sensor data, triggers model training, and generates status reports every 3 hours.
*   **Deep Learning Intelligence**: Utilizes **LSTM Autoencoders** to learn specific environmental baselines for every room in the facility, detecting subtle behavioral shifts that simple threshold alarms might miss.
*   **Multi-Agent Reasoning Chain**: Managed by **LangGraph**, the "Foreman" chatbot uses a chain of specialized agents:
    *   **The Investigator**: Performs root-cause analysis on telemetry patterns.
    *   **The Advisor**: Generates immediate and preventative safety recommendations.
*   **Intensity-Graded Reporting**: Moves beyond binary "Incident/Normal" checks to a 4-point intensity scale (**Critical**, **Warning**, **Normal**, **No Data**) based on battery health, thermal spikes, and AI reconstruction errors.
*   **Deterministic Guardrails**: Zero-latency room detection that instantly recognizes facility locations even with minor user spelling errors.

---

## 🛠 Technology Stack

### Intelligence & Backend
- **Python 3.13** & **FastAPI**: Core logic and high-performance API orchestration.
- **LangGraph & LangChain**: Multi-agent framework for intelligent reasoning.
- **TensorFlow/Keras**: Deep learning engine for time-series incident detection.
- **PostgreSQL**: Primary data store for historical sensor telemetry.
- **Scikit-Learn**: Data preprocessing and MinMaxScaler synchronization.

### Frontend Dashboard
- **React 18**: Dynamic, glassmorphic user interface.
- **Vite**: Modern frontend build tool.
- **Framer Motion**: Smooth micro-animations for an interactive user experience.

---

## 📂 Project Structure

```text
├── backend/            # Primary ML Pipeline & Data Hub
│   ├── main.py         # Autonomous Overseer & Background Pipeline
│   ├── status_evaluator.py # Central Graded Intensity Logic (Critical/Warning/Normal)
│   ├── database/       # DB utilities and Smoke-specific fetchers
│   ├── data/           # Structured reports and local telemetry snapshots
│   └── models/         # Persistent LSTM (.h5) models & scalers (.pkl)
├── chatbot/            # Multi-Agent Supervisor API
│   ├── api.py          # FastAPI server with LangGraph Intelligence
│   ├── tools_industrial.py # Logic Bridge for AI incident Detection
│   └── asset_mapping.py # Facility Hierarchy & Deterministic Guardrails
├── frontend/           # React Dashboard
└── archive/            # Legacy artifacts and historical test scripts
```

---

## 🧠 Core Intelligence: The LSTM Autoencoder

The system treats every room as a unique environment. Our **LSTM Autoencoder** works by:
1.  **Compression**: Reducing the high-dimensional sensor data (Temp, Humi, Battery) into a low-dimensional "bottleneck."
2.  **Reconstruction**: Attempting to rebuild the original data from the bottleneck.
3.  **incident Scoring**: If the reconstruction error (Mean Squared Error) is significantly high compared to the room's learned baseline, the system flags a potential incident.

---

## 🏁 Getting Started

### 1. Environment Configuration
Create a `.env` file in the project root:
```env
POSTGRES_URI=postgresql://user:pass@host/dbname
GROQ_API_KEY=your_key_here
```

### 2. Installation
```powershell
# Install Backend Dependencies
pip install -r chatbot/requirements.txt

# Install Frontend Dependencies
cd frontend
npm install
```

### 3. Running the System
The system requires three parallel services:
1.  **Background Monitor**: `python backend/main.py`
2.  **Chatbot Intelligence**: `python chatbot/api.py`
3.  **Frontend Interface**: `npm run dev`

---

## 📜 License
Internal Industrial Use Only. Prepared by **The Foreman Team**.
