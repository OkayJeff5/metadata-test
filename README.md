# IoT Classification with PyTorch

This project demonstrates a simple IoT classification task using synthetic data with PyTorch. The goal is to classify IoT device data into different categories.

## Project Structure

- `src/`: Contains the Python code for the project.
  - `generate_iot_data.py`: Generates synthetic IoT data.
  - `dataset.py`: Contains PyTorch Dataset and DataLoader helpers.
  - `model.py`: Defines the neural network model.
  - `train.py`: Contains the training and testing loop.
  - `utils.py`: Provides utility functions like saving metrics to JSON.
- `requirements.txt`: Lists the Python dependencies.
- `.gitignore`: Specifies files and directories to be ignored by git.

## Setup

1. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

2. Run the classification script:
   ```
   python src/iot_classification.py
   ```

## Requirements

- Python 3.x
- PyTorch
- NumPy
- Pandas
- Scikit-learn
