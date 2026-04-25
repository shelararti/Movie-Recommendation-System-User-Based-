from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

# ==============================
# Load Data
# ==============================
movies = pd.read_csv("ml-latest-small/movies.csv")

with open('Model/svd_user_matrix.pkl', 'rb') as f:
    latent_matrix = pickle.load(f)

with open('Model/svd_item_matrix.pkl', 'rb') as f:
    item_matrix = pickle.load(f)

with open('Model/svd_user_means.pkl', 'rb') as f:
    user_means = pickle.load(f)

with open('Model/train_matrix.pkl', 'rb') as f:
    train_matrix = pickle.load(f)

# ==============================
# Prepare Prediction Matrix
# ==============================
movie_ids = train_matrix.columns.tolist()

R_pred = np.dot(latent_matrix, item_matrix) + user_means.values[:, np.newaxis]

# ==============================
# Evaluation Metrics (Overall)
# ==============================
RMSE = 2.99
HIT_RATE_10 = 0.086
PRECISION_10 = 0.08
RECALL_10 = 0.13

# ==============================
# Recommendation Function
# ==============================
def recommend_movies(user_id, top_n=10):
    if user_id not in train_matrix.index:
        return []

    user_idx = np.where(train_matrix.index == user_id)[0][0]

    user_ratings = R_pred[user_idx].copy()

    # Remove already watched movies
    user_ratings[train_matrix.loc[user_id] > 0] = -1

    # Get top recommendations
    top_indices = user_ratings.argsort()[::-1][:top_n]
    top_movie_ids = [movie_ids[i] for i in top_indices]

    result = movies[movies['movieId'].isin(top_movie_ids)][['title']]

    return result['title'].tolist()

# ==============================
# Routes
# ==============================

# 🏠 Home Page (shows metrics + graphs)
@app.route('/')
def home():
    return render_template(
        'index.html'
    )

# 🎯 Recommendation Page
@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = int(request.form['user_id'])
    top_n = int(request.form['top_n'])

    recs = recommend_movies(user_id, top_n)

    return render_template(
        'result.html',
        movies=recs,
        user_id=user_id,
        top_n=top_n,
        rmse=RMSE,
        hit_rate=HIT_RATE_10,
        precision=PRECISION_10,
        recall=RECALL_10
    )

# ==============================
# Run App
# ==============================
if __name__ == '__main__':
    app.run(debug=True)