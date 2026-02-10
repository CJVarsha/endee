import streamlit as st
from endee_client import search
from PIL import Image

st.set_page_config(layout="wide", page_title="Endee Labs Multi-Modal Search")
st.title("🔍 Endee Labs - IMAGE-TO-IMAGE Search Demo")
st.markdown("**Upload image → Find similar images via CLIP + Qdrant**")

col1, col2 = st.columns(2)

with col1:
    st.header("📝 Text Search")
    text_query = st.text_input("Try 'cat', 'car', 'dog'", value="cat")
    if st.button("🔎 Text Search", type="primary"):
        results = search(text_query)
        for r in results:
            st.image(f"data/{r['metadata']['image_filename']}", 
                    caption=r['metadata']['description'], width=150)

with col2:
    st.header("🖼️ Image Search")
    uploaded = st.file_uploader("Upload JPG/PNG", type=['jpg','png'])
    if uploaded:
        query_img = Image.open(uploaded).convert('RGB')
        st.image(query_img, caption="Your query", width=250)
        
        if st.button("🔎 Find Similar Images"):
            results = search(query_img)
            st.success(f"✅ Found {len(results)} similar images!")
            for r in results:
                st.image(f"data/{r['metadata']['image_filename']}", 
                        caption=r['metadata']['description'], width=150)

st.markdown("---")
st.caption("🏆 Endee Labs Multi-Modal Demo | Feb 2026")
