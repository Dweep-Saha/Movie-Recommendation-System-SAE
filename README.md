# Movie Recommendation System using Stacked Autoencoders (SAE)

A high-performance deep learning-based movie recommendation system built from scratch using **PyTorch**. This model implements a **Stacked Autoencoder (SAE)** architecture to predict user ratings for unseen movies based on the classic MovieLens 1M dataset.

## 🚀 Key Features
* **Efficient Data Preprocessing:** Utilizes fast NumPy advanced vector indexing instead of slow nested loops for user-item matrix conversion.
* **Symmetric SAE Architecture:** Designed with robust linear layers `(nb_movies -> 20 -> 10 -> 20 -> nb_movies)` paired with Scaled Exponential Linear Units (SELU) for effective latent feature extraction.
* **Highly Optimized Regularization:** Employs strong L2 Regularization (`weight_decay=0.5`) to prevent overfitting on the highly sparse MovieLens matrix.
* **Inference Pipeline:** Ready-to-use script to generate top-k absolute movie recommendations for any specific user.

## 📊 Performance & Results
* **Training Epochs:** 200
* **Target Metric:** Root Mean Squared Error (RMSE)
* **Final Test Loss:** **0.7655** (Highly competitive for the MovieLens 1M benchmark)

## 🛠️ Tech Stack
* **Framework:** PyTorch
* **Data Manipulation:** NumPy, Pandas
* **Environment:** Jupyter Notebook / Python 3

## 📖 How it Works
1. **Data Alignment:** Movie IDs and User IDs are mapped to 0-based indices for tensor compatibility.
2. **Autoencoder Training:** The neural network learns a compressed, low-dimensional representation of user preferences (encoding) and then reconstructs the full rating vector (decoding).
3. **Recommendation:** For a given user, the model predicts ratings for all unrated movies, filters them, and outputs the top-k highest-rated movie IDs.
