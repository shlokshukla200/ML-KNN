# 🤖 K-Nearest Neighbors (KNN) from Scratch using Python

🧠 **A minimal and intuitive implementation of the K-Nearest Neighbors (KNN) classification algorithm built completely from scratch using NumPy and Python’s standard libraries.**  
This project demonstrates how KNN works internally — from calculating distances to making predictions via majority voting.

---

## 🧩 What is KNN?

**K-Nearest Neighbors (KNN)** is a simple, non-parametric, and instance-based learning algorithm used for classification and regression tasks.  
It classifies a data point based on the *majority label* among its **k closest neighbors** in the feature space.

💡 No training is required — the algorithm simply memorizes the dataset and predicts based on proximity!

---

## 🏗️ Project Structure

├── knn_from_scratch.py # Main implementation file
├── README.md # Documentation

yaml
Copy code

---

## ⚙️ Libraries Used

- 🧮 **NumPy** — for mathematical operations and vectorized computations  
- 📚 **collections.Counter** — for efficient majority voting among nearest neighbors  

---

## 🚀 Implementation Details

### 1️⃣ Euclidean Distance Function
Calculates the distance between two data points:
```python
def euclidean_distance(point1, point2):
    return np.sqrt(np.sum((np.array(point1) - np.array(point2))**2))
2️⃣ KNN Prediction Function
Finds the k nearest neighbors and predicts the class label via majority voting:

python
Copy code
def knn_predict(training_data, training_labels, test_point, k):
    distances = []
    for i in range(len(training_data)):
        dist = euclidean_distance(test_point, training_data[i])
        distances.append((dist, training_labels[i]))
    distances.sort(key=lambda x: x[0])
    k_nearest_labels = [label for _, label in distances[:k]]
    return Counter(k_nearest_labels).most_common(1)[0][0]
💻 Example Usage
python
Copy code
# Training data
training_data = [[1, 2], [2, 3], [3, 4], [6, 7], [7, 8]]
training_labels = ['A', 'A', 'A', 'B', 'B']

# Test point
test_point = [4, 5]
k = 3

# Prediction
prediction = knn_predict(training_data, training_labels, test_point, k)
print(f"The predicted class for {test_point} is: {prediction}")
📊 Output:
kotlin
Copy code
The predicted class for [4, 5] is: A
The predicted class for [7, 6] is: B
