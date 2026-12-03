# Movie-And-Entertainment-Recommendation-System
Movie Recommendation System using Content-Based, Collaborative and Hybrid Filtering

## Project Overview

The **Movie and Entertainment Recommendation System** is a machine learning-based project designed to recommend movies to users based on their interests, preferences, and viewing patterns.

The system uses Content-Based Filtering, Collaborative Filtering, and Hybrid Recommendation techniques to generate relevant movie recommendations.

The project also includes an interactive web dashboard developed using Streamlit, allowing users to explore movies and receive recommendations through a user-friendly interface.

## Project Objectives

- To develop an intelligent movie recommendation system.
- To understand and preprocess movie-related datasets.
- To implement Content-Based Filtering.
- To implement Collaborative Filtering.
- To combine recommendation techniques using a Hybrid Recommendation approach.
- To develop an interactive dashboard using Streamlit.
- To provide personalized movie recommendations.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib
- **Machine Learning:** Scikit-learn
- **Recommendation Techniques:** Content-Based Filtering, Collaborative Filtering, Hybrid Recommendation
- **Model Storage:** Pickle (.pkl)
- **Web Framework:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code

## Dataset Information

The project uses movie-related datasets containing information such as:

- Movie details and metadata
- Movie genres
- Movie keywords
- Movie credits
- User ratings
- Movie links

The dataset includes the following original files:

- `movies_metadata.csv`
- `credits.csv`
- `keywords.csv`
- `links.csv`
- `links_small.csv`
- `ratings.csv`
- `ratings_small.csv`

Cleaned datasets and extracted movie features are also included in the project data.

### Download Dataset and Trained Models

[Download Dataset and Model Files from Google Drive](https://drive.google.com/drive/folders/1NEz13oj-lN5h5dqyz77AV1KFOywHWiTv?usp=sharing)

After downloading, place the Dataset and Models folders in the project directory according to the project structure.

## Project Workflow

### 1. Data Collection
Collected movie-related datasets from different CSV files.

### 2. Data Preprocessing
Cleaned the datasets, handled missing values, and prepared the data for further processing.

### 3. Exploratory Data Analysis (EDA)
Explored the dataset to understand movie distributions, ratings, genres, and other patterns.

### 4. Feature Extraction
Extracted relevant movie features to prepare data for recommendation algorithms.

### 5. Content-Based Filtering
Implemented a recommendation approach that suggests movies based on movie features and similarity.

### 6. Collaborative Filtering
Implemented a recommendation approach using user-rating patterns and similarities between users or movies.

### 7. Hybrid Recommendation
Combined Content-Based and Collaborative Filtering techniques to generate recommendations.

### 8. Evaluation
Included an evaluation notebook for examining the recommendation system.

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/RiddhiDarji07/Movie-And-Entertainment-Recommendation-System.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Movie-And-Entertainment-Recommendation-System
```

### Step 3: Download Dataset and Model Files

Download the Dataset and trained model files from the Google Drive link provided above.

Place them in the appropriate project folders.

### Step 4: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Dashboard

```bash
streamlit run 09_Streamlit_Dashboard.py
```

The Streamlit application will open in your browser.

## Key Features

- Movie recommendations using Content-Based Filtering.
- Recommendations using Collaborative Filtering.
- Hybrid movie recommendation approach.
- Processed movie datasets and extracted features.
- Interactive Streamlit dashboard.
- Machine learning-based recommendation techniques.

## Application

The project includes a Streamlit-based dashboard that provides an interactive interface for exploring and receiving movie recommendations.


## Author

**Riddhi Darji**

GitHub: [@RiddhiDarji07](https://github.com/RiddhiDarji07)

## 📄 License

This project is developed for educational and learning purposes.

---

⭐ If you find this project interesting, consider giving it a star on GitHub!
