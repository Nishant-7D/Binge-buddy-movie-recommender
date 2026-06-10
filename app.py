from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle
import requests
import re
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

OMDB_API_KEY = "7b4be1cf"

df = pd.read_pickle("df.pkl")
tfidf_matrix = pickle.load(open("tfidf_matrix.pkl", "rb"))
indices = pickle.load(open("indices.pkl", "rb"))


def get_poster(title):

    url = f"http://www.omdbapi.com/?t={title}&apikey={OMDB_API_KEY}"

    try:
        response = requests.get(url, timeout=2)
        data = response.json()

        if data.get("Poster") and data["Poster"] != "N/A":
            return data["Poster"]

    except Exception:
        pass

    return "/static/no-poster.jpg"


def recommend(movie_name):

    movie_name = movie_name.strip().lower()

    movie_list = {title.lower(): title for title in indices.index}

    if movie_name not in movie_list:
        if movie_name not in movie_list:
            return [{
        "title": "Movie Not Found",
        "overview": "Sorry, this movie is not available in our database. Try another movie.",
        "genres": "Search Again",
        "rating": 0,
        "popularity": 0,
        "poster": "/static/no-poster.jpg"
    }]

    actual_title = movie_list[movie_name]

    idx = indices[actual_title]

    print("User searched:", actual_title)
    print("Movie found at index:", idx)
    print("Title at that index:", df.iloc[idx]["title"])

    scores = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    movie_indices = scores.argsort()[::-1][1:6]

    print("\nRecommended Movies:")

    recommendations = []

    for i in movie_indices:

        print(df.iloc[i]["title"], "->", scores[i])

        poster_url = get_poster(df.iloc[i]["title"])

        recommendations.append({

            "title": df.iloc[i]["title"],

            "overview": str(df.iloc[i]["overview"]),

            "genres": " | ".join(
                re.findall(
                    r'[A-Z][a-z]*',
                    str(df.iloc[i]["genres"])
                )
            ),

            "rating": float(df.iloc[i]["vote_average"]),

            "popularity": float(df.iloc[i]["popularity"]),

            "poster": poster_url
        })

    return recommendations


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def get_recommendations():

    data = request.get_json()

    movie = data["movie"]

    result = recommend(movie)

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)