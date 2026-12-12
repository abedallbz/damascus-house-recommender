# 🏠 Damascus House Recommendation System

A **content-based recommendation system** that suggests similar homes from **6,205 Arabic real-estate listings** in Damascus and Rif Dimashq. You pick a house you like, and the system returns the listings that are most similar in price, size, rooms, area, property type and description.

![Python](https://img.shields.io/badge/Python-3.8-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-NearestNeighbors-orange) ![Colab](https://img.shields.io/badge/Google-Colab-yellow) ![Arabic NLP](https://img.shields.io/badge/Text-Arabic-green)

---

## ✨ Highlights

- Cleans real-world **Arabic** listing data, including spam and off-topic text scraped alongside the ads.
- Combines **numeric and categorical features** into one feature space: StandardScaler for the numbers, one-hot encoding for the categories.
- Uses **k-Nearest Neighbours with cosine similarity** to find the most similar homes.
- **Explains every recommendation** by showing exactly which features the suggested homes share with the selected one.
- Saves the trained model with `pickle`, so recommendations are instant without retraining.
- Links listings to **room photos** (bedroom, kitchen, living room and more) so recommendations can be shown visually.

---

## 🧠 How it works

```mermaid
flowchart LR
    A[Raw listings CSV] --> B[Cleaning<br/>missing values + spam filter]
    B --> C[Feature engineering<br/>scaling + one-hot encoding]
    C --> D[NearestNeighbors<br/>cosine similarity]
    D --> E[Top-k similar homes<br/>+ shared features]
```

1. **Load and inspect** the listings dataset (6,205 rows × 7 columns).
2. **Handle missing values.** Missing `Price` and `Space` values are filled with the most frequent value (mode), and missing descriptions get a default contact message.
3. **Filter noisy text.** Some descriptions were unrelated social-media comments, not property descriptions. A keyword filter keeps only real property text (e.g. منزل، شقة، فيلا، حديقة، مصعد، مطل) and replaces the rest with a neutral default.
4. **Visualize Arabic text.** A word cloud of all descriptions, made readable with `arabic-reshaper` and `python-bidi`.
5. **Build features.** Numeric columns are standardized, and `Area`, `Type` and `Description` are one-hot encoded.
6. **Fit the model.** `NearestNeighbors(metric="cosine")` is trained on the encoded feature matrix and saved to disk.
7. **Recommend.** For a selected listing, the model returns its nearest neighbours. A reference table shows *why* each home was suggested.

![Word cloud of listing descriptions](assets/wordcloud.png)

---

## 📊 Dataset

| Column | Description | Example |
|---|---|---|
| `Area` | Neighbourhood and district | منطقة المزة، مزة الجلاء |
| `Price` | Price in Syrian pounds | 100,000,000 |
| `Type` | Property type | منزل / شقة / فيلا |
| `Description` | Short Arabic description | منزل مطل على الشارع، يملك حديقة جانبية ومزود بمصعد |
| `Space` | Size in m² | 150 |
| `No. of Bedrooms` | Number of bedrooms | 3 |
| `No. of Bathrooms` | Number of bathrooms | 2 |

An extended version (`houses_clean_with_images_final.csv`) links each listing to sample room photos (bathroom, bedroom, dining room, kitchen, living room) from a house-room image dataset, for displaying the recommendations.

---

## 🔍 Example

**The user is interested in listing #250:** a house (منزل) in **Dummar Project (منطقة دمر، مشروع دمر)**, 150 m², 2 bedrooms, 2 bathrooms, "overlooking the playground, with a side garden".

**Recommended homes:**

| Listing | Area | Type | Space | Bedrooms | Bathrooms |
|---|---|---|---|---|---|
| 1750 | دمر، مشروع دمر | منزل | 150 m² | 2 | 2 |
| 4570 | دمر، مشروع دمر | منزل | 150 m² | 2 | 2 |
| 550 | دمر، مشروع دمر | منزل | 150 m² | 2 | 2 |
| 3910 | دمر، مشروع دمر | منزل | 150 m² | 2 | 2 |
| 5650 | دمر، مشروع دمر | منزل | 150 m² | 2 | 1 |

All suggestions share the same area, property type, size and description as the selected home. The only difference is one fewer bathroom in the last suggestion, which is exactly why it ranks lower.

---

## 🛠️ Tech stack

- **Python**: pandas, NumPy
- **Machine learning**: scikit-learn (`StandardScaler`, `NearestNeighbors`)
- **Visualization**: Matplotlib, Seaborn, Plotly, WordCloud
- **Arabic text**: arabic-reshaper, python-bidi
- **Environment**: Google Colab and Google Drive

---

## 🚀 Getting started

```bash
git clone https://github.com/abedallbz/damascus-house-recommender.git
cd damascus-house-recommender
pip install pandas numpy scikit-learn matplotlib seaborn plotly wordcloud arabic-reshaper python-bidi
jupyter notebook house_recommendation_system.ipynb
```

> The notebook was written in Google Colab and reads data from Google Drive. To run it locally, put the CSV files in a `data/` folder, put an Arabic font (e.g. `arial.ttf`) next to the notebook, and update the file paths in the loading cells.

**Use the saved model:**

```python
import pickle

model = pickle.load(open("my_recommendation_model.pickle", "rb"))
query = data_encoded_scaled.iloc[[250]]          # the house the user likes
dist, idx = model.kneighbors(query, n_neighbors=6)
recommendations = [i for i in idx[0] if i != 250][:5]   # drop the house itself
```

---

## 📁 Project structure

```
damascus-house-recommender/
├── house_recommendation_system.ipynb   # full pipeline: cleaning → features → model → examples
├── my_recommendation_model.pickle      # trained NearestNeighbors model
├── data/
│   ├── my_dataset.csv                  # raw listings
│   └── houses_clean_with_images_final.csv
├── assets/
│   └── wordcloud.png
└── README.md
```

---

## ⚠️ Limitations

- The dataset has little variety in some columns (e.g. only a few distinct prices and descriptions), so many listings are near-duplicates and get very similar scores.
- Descriptions are one-hot encoded as whole sentences, so the model doesn't understand their meaning. "Garden" and "side garden" count as different values.
- The selected house is returned as one of its own neighbours and has to be filtered out.
- Evaluation is qualitative (inspecting the recommendations), because there is no user-interaction data to measure accuracy.

## 🔮 Future work

- Represent Arabic descriptions with **text embeddings** (e.g. AraBERT) instead of one-hot encoding.
- Add **user preferences and filters** (budget range, minimum bedrooms, preferred districts).
- Use **geographic distance** between neighbourhoods as a similarity feature.
- Build a **hybrid recommender** once user clicks or favourites are available.
- Deploy as a simple **web app** (Streamlit or Flask) that shows recommended homes with their room photos.

---

## 👤 Author

**[abedallbz](https://github.com/abedallbz)**. Feedback and suggestions are welcome!
