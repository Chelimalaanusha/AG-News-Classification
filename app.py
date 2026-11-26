
import streamlit as st
import requests

st.set_page_config(
    page_title="AG News Classification",
    page_icon="📰",
    layout="centered"
)

API_URL = "http://127.0.0.1:8000/predict"

st.title("📰 AG News Classification")

st.subheader("News Article Category Prediction")

st.write(
    "Enter a news article to predict its category."
)

st.divider()

news = st.text_area(
    "Enter your news article:",
    height=180,
    placeholder="Type your news article here..."
)

if st.button("Predict Category", type="primary"):

    if not news.strip():

        st.warning("Please enter a news article.")

    else:

        try:

            response = requests.post(
                API_URL,
                json={"news": news},
                timeout=60
            )

            if response.status_code == 200:

                result = response.json()

                if "predicted_category" in result:

                    category = result["predicted_category"]

                    category_details = {
                        "World": "🌍 World News",
                        "Sports": "⚽ Sports News",
                        "Business": "💼 Business News",
                        "Sci/Tech": "💻 Science & Technology News"
                    }

                    st.success("Prediction completed!")

                    st.subheader("Predicted Category")

                    st.markdown(
                        f"## {category_details.get(category, category)}"
                    )

                else:

                    st.error(result.get("error", "Prediction failed."))

            else:

                st.error("Backend returned an error.")

        except requests.exceptions.ConnectionError:

            st.error("Cannot connect to FastAPI. Start backend first.")

        except requests.exceptions.RequestException as e:

            st.error(f"API request failed: {e}")


st.divider()

st.subheader("About Project")

st.write("""
This application classifies news articles into four categories.

- World
- Sports
- Business
- Sci/Tech

NLP Technique: TF-IDF

Backend: FastAPI

Frontend: Streamlit
""")
