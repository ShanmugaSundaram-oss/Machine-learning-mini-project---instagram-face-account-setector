# Instagram Fake Account Detection: Machine Learning Mini Project

## 1. INTRODUCTION

The rapid growth of social media platforms has brought a parallel rise in malicious activities, prominently through the creation of fake accounts. On platforms like Instagram, fake accounts are often used for spamming, spreading misinformation, phishing, and inflating engagement metrics (like followers and likes) artificially. These malicious actors degrade the user experience, undermine digital trust, and pose significant security risks. 

Machine Learning (ML) offers a robust solution to identify anomalous patterns associated with non-genuine users. By analyzing metadata—such as the ratio of numbers in a username, bio length, follower-to-following ratios, and profile picture presence—ML algorithms can classify accounts as "Real" or "Fake" with high precision. This project aims to build a scalable, data-driven web application capable of evaluating Instagram profile attributes in real-time, leveraging classification algorithms to predict an account's authenticity instantly.

## 2. PROBLEM STATEMENT

To develop a robust and efficient Machine Learning model capable of accurately classifying Instagram accounts as either genuine (real) or malicious (fake) based on publicly available profile metadata, and to deploy this model via an interactive web interface for real-time predictions.

## 3. GOAL

The primary goals of this project are to:
1. Engineer a pipeline that extracts meaningful insights from Instagram profile metadata.
2. Train and evaluate multiple classification algorithms (Logistic Regression, Random Forest, and XGBoost) to identify optimal prediction performance.
3. Provide a user-friendly, real-time web application (InstaGuard) that allows users to input profile characteristics and receive an instant authenticity verdict with a confidence score.
4. Visualize the performance metrics, prediction probabilities, and feature importances to ensure model transparency.

## 4. THEORETICAL BACKGROUND

### 4.1 Theoretical Background
The problem of detecting fake accounts is a standard **Binary Classification** task in supervised learning. The target variable is discrete: `0` representing a real account and `1` representing a fake account. The input space consists of various continuous and categorical features derived from user profiles. 

The models evaluated in this project include:
1. **Logistic Regression:** A linear model that estimates the probability of a binary outcome using the sigmoid function.
2. **Random Forest:** An ensemble learning method that constructs multiple decision trees during training and outputs the mode of the classes for classification.
3. **XGBoost (eXtreme Gradient Boosting):** A highly efficient and scalable implementation of gradient boosted decision trees.

### 4.2 Mathematical Intuition

**Logistic Regression**
The hypothesis in Logistic Regression relies on the sigmoid function $\sigma(z)$:
$$ h_\theta(x) = \frac{1}{1 + e^{-(\theta^T x)}} $$
The cost function (Log Loss) used to optimize the weights $\theta$ is:
$$ J(\theta) = -\frac{1}{m} \sum_{i=1}^{m} [y_i \log(h_\theta(x_i)) + (1 - y_i) \log(1 - h_\theta(x_i))] $$

**Random Forest**
Random Forest relies on **Bagging (Bootstrap Aggregating)**. For a given dataset $D$, it builds $B$ decision trees $T_1, T_2, ..., T_B$.
The final prediction $\hat{y}$ for a new instance $x$ is the majority vote of the individual trees:
$$ \hat{y} = \text{mode} \{ \hat{y}_1, \hat{y}_2, \ldots, \hat{y}_B \} $$
Where $\hat{y}_b$ is the prediction of the $b$-th tree.

**XGBoost**
Gradient Boosting minimizes an objective function $Obj(\Theta)$ comprising a loss function $L$ and a regularization term $\Omega$:
$$ Obj(\Theta) = \sum_{i=1}^{n} L(y_i, \hat{y}_i) + \sum_{k=1}^{K} \Omega(f_k) $$
Where $\hat{y}_i = \sum_{k=1}^{K} f_k(x_i)$. The regularization term $\Omega(f)$ penalizes complex trees to prevent overfitting.

### 4.3 Literature Survey
Previous studies on social media bot detection have extensively used graph-based approaches and Natural Language Processing (NLP) on post contents. However, metadata-based detection remains critical because sophisticated bots often generate realistic text (LLM-driven bots). Decision trees, Random Forests, and Support Vector Machines (SVMs) are historically popular choices.

### 4.4 Justification for Algorithm Choice
* **Random Forest** is chosen for its robustness against overfitting and its ability to handle non-linear relationships and interactions among user profile features seamlessly. 
* **XGBoost** is selected due to its superior execution speed, high accuracy, and capability to handle implicit missing values (if any), often dominating Kaggle competitions for structured data.
* **Logistic Regression** serves as a strong, interpretable baseline.

## 5. ALGORITHM EXPLANATION WITH EXAMPLE

Let's trace how a Random Forest classifier evaluates an account's authenticity based on our defined features. 

**Sample Data Profile X:**
- Has Profile Pic? `Yes (1)`
- Numbers in Username Ratio: `0.7`
- Bio Description Length: `10 chars`
- Number of Posts: `2`
- Follower Count: `15`
- Following Count: `1500`
- Private: `No (0)`

**Execution Trace:**
1. The Random Forest consists of multiple decision trees.
2. **Tree 1** might check: `Follower Count < 50`? (Yes) -> `Following Count > 1000`? (Yes) -> Predict: **Fake (1)**
3. **Tree 2** might check: `Bio Description Length < 20`? (Yes) -> `Numbers in Username > 0.5`? (Yes) -> Predict: **Fake (1)**
4. **Tree 3** might check: `Has Profile Pic == 1`? (Yes) -> `Posts < 5`? (Yes) -> Predict: **Fake (1)**
5. The ensemble aggregates the predictions. All trees output `1`.
6. Final Output: **1 (Fake)**.

*Graphs and charts mapping feature importances clearly highlight that low follower count relative to high following counts, alongside high ratios of numbers in a username, are strong indicators of fake behavior.*

## 6. IMPLEMENTATION CODE AND DATASET

### 6.1 Dataset Used

| Category | Description / Example |
| :--- | :--- |
| **Dataset Name** | Instagram Fake Account Synthetic Dataset |
| **Domain** | Social Media Security / Bot Detection |
| **Objective** | Binary Classification (Real vs Fake) |
| **Data Source** | Synthetic / Generated |
| **Number of Samples** | Dynamic (Generated at runtime, balanced dataset) |
| **Data Type** | Tabular |
| **Instance Description** | Each sample represents a single Instagram user's profile metadata |
| **Features (Inputs)** | `profile_pic`, `nums_in_username`, `fullname_words`, `name_equals_username`, `description_length`, `external_url`, `private`, `num_posts`, `num_followers`, `num_following` |
| **Feature Types** | Numerical, Categorical (Binary) |
| **Target Variable** | `fake` (0 = Real, 1 = Fake) |
| **Number of Classes** | 2 |
| **License** | Open Source / Educational |
| **Version** | v1.0 |

For this project, the **Synthetic Dataset** is dynamically generated representing typical patterns found in actual Instagram fake and real accounts. 
* Real accounts are simulated to have higher followers compared to following, longer bios, and higher posts.
* Fake accounts are simulated with a high likelihood of having no profile picture, high digit ratios in usernames, short or empty bios, and a massive following with minimal followers.

### 6.2 Implementation Code Overview
The web application is built on a Flask (Python) backend mapping an HTML/JS/CSS frontend.
* `app.py`: Handles synthetic dataset generation, data scaling using `StandardScaler`, model training with Scikit-Learn and XGBoost, and exposes `/api/predict` and `/api/stats` REST endpoints.
* `script.js` / `index.html`: Implements an interactive multi-section Single Page Application (SPA), sending JSON payloads to the `/api/predict` endpoint, and rendering predictions and visualization parameters using Chart.js.

## 7. OUTPUT CONFIGURATIONS

### 7.1 Accuracy, Precision, Recall, and F1 Score Definitions
The metrics used to visualize performance:
* **Accuracy:** The ratio of correctly predicted observations to the total observations.
* **Precision:** How many of the positively classified accounts were truly fake. $TP / (TP + FP)$
* **Recall (Sensitivity):** Out of all the actual fake accounts, how many did the model find. $TP / (TP + FN)$
* **F1 Score:** The harmonic mean of Precision and Recall. Crucial when class distributions are imbalanced.

### 7.2 Result Configurations
The front-end renders these results:
1. **Model Comparison Table:** Displays Accuracy, Precision, Recall, and F1 scores side-by-side for the models.
2. **Bar Charts:** Visualizes the metrics comparison.
3. **Feature Importance (Horizontal Bar):** Shows the dominance of certain features (e.g., Follower/Following ratio) over others.
4. **Verdict Badges:** Shows `✅ REAL ACCOUNT` or `🚨 FAKE ACCOUNT` along with confidence percentage dynamically loading.

## 8. RESULTS AND FUTURE ENHANCEMENT

### 8.1 Possibility and Comparison
This metadata-based architecture is highly effective, executing predictions within milliseconds. Compared to pure NLP or CNN-based (image evaluation) models, our ML structured-data approach is significantly lighter computationally. It serves as an excellent first-layer defense in filtering spammers before heavy NLP deep learning models are applied.

### 8.2 Future Enhancements
* **Integration of NLP:** Analyzing the text semantics of user comments or actual bios using transformers (like BERT) to detect spam language.
* **Computer Vision:** Implementing Face Detection algorithms or OCR on profile pictures to ensure the user is an actual human instead of an AI-generated or stock photo.
* **Graph Neural Networks (GNN):** Examining connection networks (nodes as users, edges as followings) to identify bot clusters dynamically.

## 9. REFERENCES

1. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. O'Reilly Media.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
3. Ferrarra, E., et al. (2016). *The rise of social bots*. Communications of the ACM, 59(7).
4. Scikit-learn Documentation: Supervised Learning. https://scikit-learn.org/stable/supervised_learning.html
5. XGBoost Documentation. https://xgboost.readthedocs.io/
