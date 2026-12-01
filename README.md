# ChurnX – Bank Customer Churn Prediction Using ANN

ChurnX is an Artificial Neural Network (ANN) based project that predicts whether a bank customer is likely to leave the bank. It uses customer-related information to identify patterns associated with customer churn.

The idea behind this project is simple: if banks can identify customers who are more likely to leave, they can take timely steps to improve customer satisfaction and retention.

## Project Overview

This project uses the Bank Customer Churn Modelling dataset to build a binary classification model using an Artificial Neural Network.

The model takes customer information as input and predicts whether the customer will stay with the bank or leave.

## Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn
- **Environment:** Goggle Colab

## Dataset

The project uses the `Churn_Modelling.csv` dataset.

It contains customer details such as:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Account Balance
- Number of Products
- Credit Card Status
- Active Member Status
- Estimated Salary

**Target Variable:** `Exited`

- `0` – Customer stays with the bank.
- `1` – Customer leaves the bank.

Customer identifiers and other non-predictive columns are excluded during model preparation.

## Project Workflow

### 1. Data Loading and Preparation
Loaded the dataset using Pandas and separated independent features (X) from the target variable (y).

### 2. Feature Engineering
- Applied one-hot encoding to the Geography and Gender columns using `pd.get_dummies()`.
- Removed the original categorical columns after encoding.
- Combined the encoded columns with the remaining numerical features.

### 3. Train-Test Split
Split the dataset into:
- 80% Training Data
- 20% Testing Data

Used `random_state=0` to maintain reproducibility.

### 4. Feature Scaling
Applied StandardScaler to bring numerical features to a comparable scale. (uses Z-score to normalize values i.e mean=0 and S.D=1)

The scaler was fitted on the training data and then used to transform the testing data.

### 5. ANN Model Architecture

Built a sequential Artificial Neural Network using TensorFlow/Keras.

| Layer | Configuration |
|---|---|
| Input Layer | 11 neurons |
| Hidden Layer 1 | 7 neurons, ReLU |
| Hidden Layer 2 | 6 neurons, ReLU |
| Output Layer | 1 neuron, Sigmoid |

The sigmoid activation function produces a probability between 0 and 1 for final output layer, which is used to classify customers into churn and non-churn categories.

### 6. Model Training

The model was compiled and trained using:

- **Optimizer:** Adam
- **Learning Rate:** 0.01
- **Loss Function:** Binary Crossentropy
- **Evaluation Metric:** Accuracy
- **Batch Size:** 10
- **Maximum Epochs:** 1000
- **Validation Split:** 33% of training data

Also implemented Early Stopping to monitor validation loss and stop training when improvement becomes limited. (21 epochs)

### 7. Model Evaluation

Generated predictions on the test dataset and applied a threshold of 0.5 to classify customers.

Evaluated the model using:

- Confusion Matrix
- Accuracy Score
- Training and Validation Accuracy Curves
- Training and Validation Loss Curves

## Project Structure

```text
ChurnX/
│
├── Churn_Modelling.csv
├── training ANN.ipynb
├── README.md
└── requirements.txt
```

## Key Learnings

- Understanding customer churn as a binary classification problem.
- Performing feature engineering and categorical encoding.
- Applying feature scaling before training a neural network.
- Building an ANN using TensorFlow and Keras.
- Understanding activation functions, optimizers, and loss functions.
- Using Early Stopping to monitor model training.
- Evaluating classification performance using a confusion matrix and accuracy.

## Future Scope

- Improve churn detection by analyzing additional customer behavior patterns.
- Build an interactive interface to make predictions for individual customers.
- Explore techniques to improve the identification of customers likely to churn.

---
