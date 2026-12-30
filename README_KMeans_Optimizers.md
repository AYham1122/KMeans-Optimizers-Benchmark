# K-Means Clustering with 5 Optimizers & Silhouette Evaluation

This project explores **Unsupervised Learning** by implementing **K-Means Clustering from scratch (NumPy)** and optimizing its centroids using **5 different gradient-based optimizers**. Each optimizer is implemented in a separate Jupyter/Kaggle Notebook, evaluated using the **Silhouette Score**, and compared in a dedicated comparison notebook.

---

## 📊 Dataset

* **Name:** [Mall Customer Segmentation Data (Kaggle)](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
* **File:** `Mall_Customers.csv`
* **Features Used:**
  * `Annual Income (k$)`
  * `Spending Score (1-100)`
* **Preprocessing:** Features are standardized using `StandardScaler` from `scikit-learn` to ensure fair distance calculations across both dimensions.

---

## 📁 Project Structure

| Notebook | Optimizer | Description |
| :--- | :--- | :--- |
| `01_KMeans_Batch_GD_Silhouette.ipynb` | **Batch Gradient Descent (GD)** | Updates centroids once per epoch using all points in each cluster. Smooth and stable convergence. |
| `02_KMeans_SGD_Silhouette.ipynb` | **Stochastic Gradient Descent (SGD)** | Updates the closest centroid after each single shuffled data point. Fast initial drop with slight oscillations. |
| `03_KMeans_MiniBatch_Silhouette.ipynb` | **Mini-Batch GD** | A balanced middle ground updating centroids using small batches (`batch_size=32`). |
| `04_KMeans_RMSProp_Silhouette.ipynb` | **RMSProp** | Adapts the learning rate for each centroid using a moving average of squared gradients. |
| `05_KMeans_Adam_Silhouette.ipynb` | **Adam** | Combines Momentum and RMSProp with bias correction for fast and stable convergence. |
| `KMeans_Optimizers_Comparison.ipynb` | **Comparison Notebook** | Runs all 5 optimizers side-by-side and compares Silhouette Score, Final Loss (MSE), Execution Time, and Loss Curves. |

---

## ⚙️ Methodology

1. **Data Preprocessing:** Load `Mall_Customers.csv`, extract the 2 numerical features, and apply `StandardScaler`.
2. **Clustering Algorithm:** Initialize $k = 5$ centroids randomly and iteratively minimize the Mean Squared Error (Inertia / Loss):

   $$
   \mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} \|x_i - c_{\text{label}(i)}\|^2
   $$
3. **Evaluation Metric:** Compute the **Silhouette Score** (ranging from $-1$ to $+1$) to measure cluster cohesion and separation.
4. **Visualization:**
   * Cluster scatter plots with final centroids.
   * Loss curves across epochs.
   * Side-by-side comparison charts (Zoomed first 20 epochs, Execution Time, Silhouette Score, and Final MSE Loss).

---

## 📈 Key Insights

* Because the **Mall Customers** dataset is small (200 rows) and well-separated into 5 clear clusters, all 5 optimizers converge to a **very similar Silhouette Score**.
* The main differences appear in the **optimization path**:
  * **Batch GD:** Smooth, monotonic loss reduction.
  * **SGD:** Fast initial convergence with noticeable oscillation.
  * **Mini-Batch GD:** Faster and smoother balance between GD and SGD.
  * **RMSProp & Adam:** Adaptive step sizes lead to rapid and stable convergence.

---

## 🛠️ Requirements & How to Run

To run the notebooks locally or on **Kaggle / Google Colab**:

```bash
pip install numpy pandas matplotlib scikit-learn
```

1. Download `Mall_Customers.csv` from Kaggle (or attach the dataset directly via **Add Input** on Kaggle).
2. Update the file path in Cell 2 of each notebook if needed.
3. Run the cells sequentially.

---

## 👤 Author

Created for the **Machine Learning (Unsupervised Learning)** assignment.