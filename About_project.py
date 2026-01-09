import streamlit as st
import pandas as pd

# side-bar features
# st.sidebar.title('Pages')
# st.sidebar.radio(label='go to :', options=['About project', 'Data insights', 'preprocessed data-frame'])

# page body
st.markdown("<h1 style='text-align: center;'>Real Estate Explorer: Zillow Data Hub</h1>", unsafe_allow_html=True)
st.image('assets/Zillow-Logo-2008-2019.png', width=700)

st.markdown('### Turn Data Into Doorsteps')
st.text('Ever wondered what your dream home will be worth?!')
st.text('Don’t just browse listings, dive deep into Zillow’s market trends to Make your move based on real-time data, not guesswork.')

st.markdown("---")
st.markdown('### Source:')
st.text('Scraped from Zillow Real Estate')
st.text('Last Sync 2 weeks ago (dec 2025)')

st.markdown("---")
st.markdown('### Overview:')
st.text('The dataset contains real estate information uses to predict a house\'s price.')

st.markdown("---")
st.markdown('### Size:')
st.text('Rows: 10258\nFeature: 8')
st.text('features are:\nhouse_location : House adress\nhouse_price(target) : House price\nbedroom : bedroom count\nbathroom : bathroom count\narea : Actual living area\nproperty_type : House type\nbuilt_year : Year\nlot_size : Total house area')

st.markdown("---")
st.markdown('### A snip of the dataframe:')

df = pd.read_csv('zillow_real_estate.csv')

# to streamlit
st.dataframe(df.head(10))

