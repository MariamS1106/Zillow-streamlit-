import streamlit as st 
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

df = pd.read_csv('modified_zillow.csv')

# page structure 
st.markdown("<h1 style='text-align: center;'>Zillow data insights</h1>", unsafe_allow_html=True)
tab1, tab2 = st.tabs(['general insights', 'bi-variate plots'])

with tab1:
    st.subheader('Distribution of each feature:')
    st.write("<h5 style='text-align: center;'>Distribution of categorical feature</h5>",unsafe_allow_html=True)

    cat_cols = df.select_dtypes("O").columns
    for col in cat_cols:
        if df[col].nunique() < 10:
            fig, axes = plt.subplots(figsize=(8, 6))
            sns.countplot(df, y=df[col], ax=axes)
            plt.title(f"Countplot of {col}")
            st.pyplot(fig)
        else:
            fig, axes = plt.subplots(figsize=(8, 6))
            dff = df.groupby(col)[['house_price']].count().reset_index().rename(columns={'house_price': 'count'}).sort_values(by='count', ascending=False).head(10)
            sns.barplot(y=dff[col], x=dff['count'])
            plt.title(f"Countplot of {col}")
            st.pyplot(fig)

    st.markdown('---')
    st.write("<h5 style='text-align: center;'>Distribution of numerical feature</h5>",unsafe_allow_html=True)

    num_cols = df.select_dtypes("number").columns
    for col in num_cols:
        if df[col].nunique() == 2:
            fig, axes = plt.subplots(figsize=(8, 6))
            sns.histplot(df, x=df[col], bins= 2, ax=axes)
            plt.xticks([0, 1])
            plt.title(f"distribution of {col}")
            st.pyplot(fig)
        else:
            fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(8,6))
            sns.histplot(df, x=df[col], kde=True, ax=axes[0])
            sns.boxplot(df, x=df[col], ax=axes[1])
            plt.title(f"distribution of {col}")
            fig.suptitle(f"Distribution of {col}", fontsize=14) 
            st.pyplot(fig)


with tab2:
    var_title = st.subheader('effect of categorical columns on the target \'house price\' :')

    cate_option = st.selectbox(label='The effect of', options=['property_type', 'city', 'state', 'zip_code'])


    if st.button('apply effect', key='apply_effect_1'):
        var_title.write(f"<h5 style='text-align: center;'>effect of \'{cate_option}\' on the target \'house price\' </h5>",unsafe_allow_html=True)
        dff = df.groupby(cate_option)[['house_price']].median().reset_index().head(10)
        fig = px.bar(dff, x='house_price', y=cate_option , color=cate_option, title=f"top 10 expensive {cate_option}")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('---')
    var_title = st.subheader('effect of numerical columns on the target \'house price\' :')
    num_option = st.selectbox(label='The effect of', options=['bedroom', 'bathroom', 'area', 'lot_size', 'built_year'])

    if st.button('apply effect', key='apply_effect_2'):
        var_title.write(f"<h5 style='text-align: center;'>effect of \'{num_option}\' on the target \'house price\' </h5>",unsafe_allow_html=True)

        fig = px.scatter(df, x='house_price', y=num_option, color='house_price', trendline='ols', title=f'How {num_option} impact the price')
        st.plotly_chart(fig, use_container_width=True)
