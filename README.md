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

### Data collection and Simulator setup.

Use the udacity Self driving car simulator. 
```bash
https://github.com/udacity/self-driving-car-sim
```
Download the zip Version 1, 12/09/16 for desired target platform.  
For this repo windows64 version. 
Run the .exe for data collection in Training mode.  


### Data
Download data from the below link  
Create a folder named data in the root of the project  
Place IMG and .csv file inside the folder.  
```bash
https://drive.google.com/drive/folders/1M-XAePDSHGue4DJXPmZbhqAzH4tGh1Fn?usp=sharing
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


### Pipeline Execution order.
In order to run the pipeline please make sure to activate the conda environment.  
Run the scripts in the below order.  
1. Run prepare_dataset.py 
2. Run balance_dataset.py 
3. Run split_dataset.py 
4. Run train.py 

