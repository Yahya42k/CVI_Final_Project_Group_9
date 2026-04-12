# CVI_Final_Project_Group_9
Self-Driving Car Simulation project uisng CNN



## Quick Setup

Download Anaconda and use Anaconda prompt to execute conda commands.

```bash
conda create -n finalproject python=3.8 -y
conda activate finalproject
pip install -r requirements.txt
```

### Verify

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
python -c "import eventlet, socketio, flask, numpy, pandas, cv2; print('ok')"
```

### Folder structure

```bash
Final_Project/
├── data/
│   ├── IMG/
│   ├── driving_log.csv
├── scripts/
│   ├── prepare_dataset.py
│   ├── balance_dataset.py
│   ├── augment.py
│   ├── preprocess.py
│   ├── data_generator.py
│   ├── model.py
│   ├── train.py
│   └── split_dataset.py
├── TestSimulation.py
├── requirements.txt
├── package_list.txt
└── README.md
```
