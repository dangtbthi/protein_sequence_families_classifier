# Protein Sequence Classifier using Char-RNN

This project builds a Deep Learning model using a **Character-Level Recurrent Neural Network (Char-RNN)** architecture in PyTorch. The model is designed to process character sequences (such as Amino Acid sequences) and classify them into their respective families.

## Dataset
The training data is sourced from Kaggle.
This project integrates the `kagglehub` library directly into the code. When executed, the script will **automatically download** the dataset to your local machine based on the configuration in the `config.json` file, eliminating the need for manual downloads.

## Installation Guide

To run this project, please follow these steps:

**Step 1: Clone this repository**
```bash
git clone https://github.com/dangtbthi/protein_sequence_families_classifier
cd protein_sequence_families_classifier
```

**Step 2: Create and activate a virtual environment**
Using a virtual environment prevents dependency conflicts and ensures the project runs smoothly.
On Windows
```bash
conda activate .\venv
```

**Step 3: Step 3: Install required dependencies**
```bash
pip install -r requirements.txt
```

**Step 4: Train Model**
```bash
python main.py
```
Once training is complete, the best-performing model weights will be automatically saved as best_model.pth.
**Step 5: Test
```bash
python test.py
```

**Step 6: Monitor with TensorBoard**
This project logs training metrics (Loss and Accuracy) for visualization. To view the charts, open a new terminal, activate your virtual environment, and run the following command:
```bash
tensorboard --logdir=runs
```
After running the command, open your web browser and navigate to http://localhost:6006.