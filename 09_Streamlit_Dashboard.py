# python -m streamlit run 10_Streamlit_Dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# PAGE SETTINGS
st.set_page_config(
    page_title="Movie Recommendation System",layout="wide")


# DATASET AND MODEL PATHS
DataSet_Path = 'C:/Brainy_Beam/18_11_Movie_Recommendation_System_Project/Dataset'
FeatureData_Path = os.path.join(DataSet_Path, 'FeatureData')
CleanDataSet_Path = os.path.join(DataSet_Path, 'CleanDataSet')
Model_Path = 'C:/Brainy_Beam/18_11_Movie_Recommendation_System_Project/Models'


# LOAD DATASET AND MODELS
@st.cache_resource
def load_data():

    movies = pd.read_csv(os.path.join(FeatureData_Path, 'final_movies_features.csv'))
    tfidf_matrix = joblib.load(os.path.join(Model_Path, 'tfidf_matrix.pkl'))
    user_rating_matrix = joblib.load(os.path.join(Model_Path, 'user_rating_matrix.pkl'))
    similarity_matrix = joblib.load(os.path.join(Model_Path, 'similarity_matrix.pkl'))

    return movies, tfidf_matrix, user_rating_matrix, similarity_matrix


movies, tfidf_matrix, user_rating_matrix, similarity_matrix = load_data()


# 4. CONTENT-BASED RECOMMENDATION
def content_based_recommendation(movie_title):

    matched_movies = movies[
        movies['title'].str.lower() == movie_title.lower()
]

    if matched_movies.empty:
        return None

    movie_index = matched_movies.index[0]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similarity_indices = similarity_scores.argsort()[::-1]

    recommended_indices = similarity_indices[1:11]

    recommended_movies = movies.iloc[
        recommended_indices
    ][['title']].copy()

    recommended_movies['similarity_score'] = similarity_scores[
        recommended_indices
    ]

    return recommended_movies.reset_index(drop=True)



# COLLABORATIVE RECOMMENDATION

def collaborative_recommendation(movie_title):

    matched_movies = movies[
        movies['title'].str.lower() == movie_title.lower()
    ]

    if matched_movies.empty:
        return None

    movie_id = matched_movies.iloc[0]['id']

    if movie_id not in user_rating_matrix.index:
        return None

    movie_index = user_rating_matrix.index.get_loc(movie_id)

    similarity_scores = similarity_matrix[movie_index]

    similarity_indices = similarity_scores.argsort()[::-1]

    recommended_movie_ids = user_rating_matrix.index[
        similarity_indices[1:11]
    ]

    recommended_movies = movies.set_index('id').reindex(
        recommended_movie_ids
    )[['title']].dropna().copy()

    return recommended_movies.reset_index(drop=True)



# HYBRID RECOMMENDATION

def hybrid_recommendation(movie_title):

    matched_movies = movies[
        movies['title'].str.lower() == movie_title.lower()
    ]

    if matched_movies.empty:
        return None

    movie_id = matched_movies.iloc[0]['id']

    if movie_id not in user_rating_matrix.index:
        return None

    movie_index = movies[movies['id'] == movie_id].index[0]

    content_similarity_scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    collaborative_movie_index = user_rating_matrix.index.get_loc(movie_id)

    collaborative_similarity_scores = similarity_matrix[
        collaborative_movie_index
    ]

    collaborative_movie_ids = user_rating_matrix.index

    content_scores = pd.DataFrame({
        'id': movies['id'].values,
        'content_score': content_similarity_scores
    })

    collaborative_scores = pd.DataFrame({
        'id': collaborative_movie_ids,
        'collaborative_score': collaborative_similarity_scores
    })

    hybrid_scores = pd.merge(
        content_scores,
        collaborative_scores,
        on='id',
        how='inner'
    ).copy()

    hybrid_scores = hybrid_scores[
        hybrid_scores['id'] != movie_id
    ].copy()

    scaler = MinMaxScaler()

    hybrid_scores[['content_score', 'collaborative_score']] = scaler.fit_transform(
        hybrid_scores[['content_score', 'collaborative_score']]
    )

    hybrid_scores['hybrid_score'] = (
        0.6 * hybrid_scores['content_score'] +
        0.4 * hybrid_scores['collaborative_score']
    )

    top_10_movies = hybrid_scores.sort_values(
        by='hybrid_score',
        ascending=False
    ).head(10)

    hybrid_recommended = top_10_movies.merge(
        movies[['id', 'title']],
        on='id',
        how='left'
    )

    return hybrid_recommended[
        ['title', 'content_score', 'collaborative_score', 'hybrid_score']
    ].reset_index(drop=True)



# DASHBOARD TITLE

st.title('Movie and Entertainment Recommendation System')

st.write(
    "Discover movies using Content-Based, "
    "Collaborative and Hybrid Recommendation."
)

st.divider()


# MOVIE SELECTION
movie_titles = movies['title'].dropna().unique().tolist()

selected_movie = st.selectbox(
    "Select a Movie:",
    movie_titles
)



# RECOMMENDATION METHOD BUTTONS

st.subheader("Choose Recommendation Method")

if "recommendation_method" not in st.session_state:
    st.session_state.recommendation_method = None

col1, col2, col3 = st.columns(3)

with col1:

    if st.button(
        "Content-Based Filtering",
        use_container_width=True,
        key="content_btn"
    ):

        st.session_state.recommendation_method = "Content-Based Filtering"


with col2:

    if st.button(
        "Collaborative Filtering",
        use_container_width=True,
        key="collaborative_btn"
    ):

        st.session_state.recommendation_method = "Collaborative Filtering"


with col3:

    if st.button(
        "Hybrid Recommendation",
        use_container_width=True,
        key="hybrid_btn"
    ):

        st.session_state.recommendation_method = "Hybrid Recommendation"



# RECOMMEND MOVIES BUTTON

st.write("")

if st.button(
    "Recommend Movies",
    use_container_width=True,
    key="recommend_movies_btn"
):

    if st.session_state.recommendation_method is None:
        st.warning("Please select a recommendation method!")

    elif st.session_state.recommendation_method == "Content-Based Filtering":
        recommended_movies = content_based_recommendation(selected_movie)

        if recommended_movies is None:
            st.warning("Movie Not Found!")

        else:
            st.subheader("Content-Based Recommendations")
            st.dataframe(
                recommended_movies,
                use_container_width=True,
                hide_index=True
            )

    elif st.session_state.recommendation_method == "Collaborative Filtering":
        recommended_movies = collaborative_recommendation(selected_movie)

        if recommended_movies is None:
            st.warning("Movie Not Available in Collaborative Filtering Dataset!")

        else:
            st.subheader("Collaborative Filtering Recommendations")
            st.dataframe(
                recommended_movies,
                use_container_width=True,
                hide_index=True
            )

    elif st.session_state.recommendation_method == "Hybrid Recommendation":
        recommended_movies = hybrid_recommendation(selected_movie)

        if recommended_movies is None:
            st.warning(
                "Movie Not Available in Hybrid Recommendation Dataset!"
            )

        else:
            st.subheader("Hybrid Recommendations")
            st.dataframe(
                recommended_movies,
                use_container_width=True,
                hide_index=True
            )

