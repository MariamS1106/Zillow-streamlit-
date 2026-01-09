import streamlit as st 
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics.pairwise import rbf_kernel
import joblib
import numpy as np
import sys


class LogTransformer: pass
class cluster_similarity: pass

import __main__
__main__.LogTransformer = LogTransformer
__main__.cluster_similarity = cluster_similarity


# customized funcs
class LogTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, base=10):
        super().__init__()
        self.base = base

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X, y=None):
        assert X.shape[1] == self.n_features_in_
        return np.log1p(X)


# kmeans customized func
class cluster_similarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=15, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.encoder = BinaryEncoder()

    def fit(self, X, y=None, sample_weight=None):

        X_encoded = self.encoder.fit_transform(X)
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        self.kmeans.fit(X_encoded, sample_weight=sample_weight)
        return self

    def transform(self, X):
        X_encoded = self.encoder.transform(X)
        return rbf_kernel(X_encoded, self.kmeans.cluster_centers_)

import __main__
__main__.LogTransformer = LogTransformer
__main__.cluster_similarity = cluster_similarity


df = pd.read_csv('modified_zillow.csv')

# page structure 
st.markdown("<h1 style='text-align: center;'>Customize your dream house features</h1>", unsafe_allow_html=True)
st.markdown("---")


with st.expander("Location Details", expanded=True):
    col1, col2, col3 = st.columns(3)

    state = col1.selectbox("State", options=sorted(df['state'].unique()))

    city = col2.selectbox("City", options=sorted(df[df['state']==state]['city'].unique()))

    zipcode = col3.selectbox("Zip Code", options=sorted(df[df['city']==city]['zip_code'].unique()))

with st.expander("House Features"):
    c1, c2, c3 = st.columns(3)

    bedrooms = c1.selectbox("Bedrooms", options=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
    bathrooms = c2.selectbox("Bathrooms", options=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0])
    year = c3.slider("Year Built", 1900, 2026, 2010)

    area = st.slider("Total Area (sqft)", 
                    int(df['area'].min()), 
                    int(df['area'].max()), 
                    int(df['area'].mean()))

    col_a, col_b = st.columns(2)
    property_type = col_a.selectbox("Property Type", options=sorted(df['property_type'].unique()))
    lot_size = col_b.slider("Lot Size (sqft)", 
                            0, 
                            int(df['lot_size'].max()), 
                            int(df['lot_size'].mean()))






# model and pipelines loading
model = joblib.load('final_stacking_model.pkl')
preprocessor = joblib.load('preprocessor.pkl')
similarity_tool = joblib.load('similarity_transformer.pkl')

if st.button("Predict House Price", type="primary"):

    input_df = pd.DataFrame([{
        'bedroom': bedrooms, 
        'bathroom': bathrooms, 
        'built_year': year,
        'area': area, 
        'lot_size': df['lot_size'].mean(), 
        'property_type': 'Single Family', 
        'city': city, 
        'state': state, 
        'zip_code': zipcode
    }])


    # all feature preprocessing
    processed_basic = preprocessor.transform(input_df)

    # zip code preprocessing for kmeans
    sim_features = similarity_tool.transform(input_df[['zip_code']])


    final_features = np.c_[processed_basic, sim_features]


    prediction = model.predict(final_features)

    # price in $
    final_price = np.exp(prediction)[0]


    st.divider()
    st.balloons() 
    st.success(f"### Estimated Market Value: ${final_price:,.2f}")


    st.info("Note: This prediction is based on real-time Zillow data patterns and AI stacking models.")
