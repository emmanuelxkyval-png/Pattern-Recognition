# K-Nearest Neighbor Classification - Pattern Recognition Mini Project

This project explores instance-based machine learning by building and tuning a K-Nearest Neighbor (KNN) classifier using Python and Scikit-learn. The model is trained and evaluated on the Breast Cancer Wisconsin dataset to predict whether a breast tumor is malignant or benign.

## Dataset Description

The Breast Cancer Wisconsin dataset is a standard classification dataset:
- Total Samples: 569
- Total Features: 30 numerical features (representing cell nuclei properties such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension).
- Target Classes:
  - 0: Malignant (212 samples)
  - 1: Benign (357 samples)
- Missing Values: None

## Project Workflow

1. **Exploration**: Loading the dataset and plotting histograms to visualize the differing scales of features (e.g., mean area ranges up to 2500, while mean smoothness is below 0.2).
2. **Data Splitting**: Splitting the dataset into an 80% training set and 20% test set, stratified by the target class to maintain class balance.
3. **Feature Scaling**: Standardizing features using `StandardScaler` fitted only on the training set to prevent data leakage.
4. **Hyperparameter Tuning**: Finding the optimal number of neighbors (k) by evaluating k values of [1, 3, 5, 7, 9, 11] using 5-fold cross-validation on the training set.
5. **Final Evaluation**: Retraining the model with the optimal k and calculating performance metrics on the test set (Accuracy, Precision, Recall, F1-Score, and Confusion Matrix).
6. **Inference**: Testing the model's predictions on new, reconstructed sample data profiles.

## Setup Instructions

### Prerequisites
- Python 3.10+ (tested with Python 3.14.0)
- Virtual Environment tool (`venv`)

### Installation & Execution
Follow these steps in your terminal to set up the environment and run the notebook:

1. Clone or navigate to the repository directory:
   ```bash
   cd Pattern-Recognition
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```

3. Activate the virtual environment:
   - On Windows (PowerShell):
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - On Windows (CMD):
     ```cmd
     .venv\Scripts\activate.bat
     ```
   - On Linux/macOS:
     ```bash
     source .venv/bin/activate
     ```

4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Run the notebook in place (executes and saves all outputs):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace knn_classification.ipynb
   ```

## Key Findings

- **Feature Scaling**: Feature scaling was crucial. Because KNN relies on Euclidean distance, features with larger ranges (like area) would have dominated features with smaller ranges (like smoothness) without standardization.
- **Optimal Parameter**: 5-fold cross-validation identified k = 3 as the optimal hyperparameter (achieving a mean cross-validation accuracy of 96.92%, tied with k = 7 and k = 9).
- **Test Performance**: The final model (k = 3) achieved outstanding results on the test set:
  - Accuracy: 98.25%
  - Precision (Benign): 97.30%
  - Recall (Benign): 100.00%
  - Precision (Malignant): 100.00%
  - Recall (Malignant): 95.24%
- **Confusion Matrix**:
  - True Malignant: 40 | False Positive: 2
  - False Negative: 0  | True Benign: 72
- **Medical Significance**: Having a False Negative count of 0 (Recall of 100.00% for benign prediction meaning no malignant case was predicted as benign) is highly desirable in medical diagnosis to ensure no patient with a malignant tumor goes undetected.
