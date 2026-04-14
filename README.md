# Evolving Scheduling Heuristics via Cartesian Genetic Programming for Dynamic Energy Management


## 📌 Overview
This project provides a model-free approach to evolve symbolic and interpretable scheduling heuristics for energy systems. Unlike traditional Deep Reinforcement Learning (DRL), our method yields fully transparent decision-making rules that are robust across various grid scenarios.

## 🚀 Quick Start
### 1. Installation
Python 3.9+ is recommended.

### 2. Run Training
To execute the algorithm on a specific case study (e.g., ADN-EES Node-25):
```bash
python CGP_ADN-EES.py --node_count 25 --run_name 'ADN-ESS' --train 'True' --agent_class 'CGP'
```
