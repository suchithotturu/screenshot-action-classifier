"""The single user workflow: classify images and browse their categories."""
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from classifier.features import decode
from classifier.labels import NAMES
from classifier.production import predict_folder

st.set_page_config(page_title="Screenshot classifier", layout="wide")
st.title("Screenshot classifier")
folder = st.text_input("Image folder", placeholder="Path to your screenshot folder")
if st.button("Classify images", type="primary", disabled=not folder.strip()):
    progress = st.progress(0, text="Reading images")
    try:
        result = predict_folder(
            folder, progress=lambda n, total: progress.progress(n/max(total, 1), text=f"{n} of {total} files"))
        st.session_state["result"] = result
        st.session_state["root"] = str(Path(folder).expanduser().resolve())
        st.session_state["generation"] = st.session_state.get("generation", 0) + 1
    except (OSError, ValueError, RuntimeError) as error:
        st.error(str(error))
    progress.empty()

# Retain the completed predictions while users filter, page, and export the gallery.
if "result" in st.session_state:
    result = st.session_state["result"]
    rows = result["items"]
    counts = Counter(row.get("category") for row in rows if row["status"] == "ok")
    st.caption(f"{sum(counts.values())} classified · "
               f"{sum(row['status']=='error' for row in rows)} processing errors · "
               f"{sum(row['status']=='skipped' for row in rows)} skipped")
    category = st.selectbox("Category", ["All", *[key for key in NAMES if counts[key]]],
                            format_func=lambda key: "All" if key == "All" else f"{NAMES[key]} ({counts[key]})")
    visible = [r for r in rows if r["status"] == "ok" and category in ("All", r["category"])]
    pages = max(1, (len(visible)+11)//12)
    page = st.number_input("Page", min_value=1, max_value=pages, value=1,
                           key=f"page_{st.session_state['generation']}_{category}")
    columns = st.columns(3)
    for index, row in enumerate(visible[(page-1)*12:page*12]):
        with columns[index%3]:
            try:
                image, _ = decode((Path(st.session_state["root"])/row["path"]).read_bytes())
                st.image(image, width="stretch")
            except (OSError, ValueError):
                st.warning("Image is no longer available.")
            st.write(row["category_name"])
            st.caption(Path(row["path"]).name)
    problems = [r for r in rows if r["status"] != "ok"]
    if problems:
        with st.expander("Files that could not be classified"):
            for row in problems:
                st.write(f"{row['path']} — {row.get('reason', row['status'])}")
    st.download_button("Download category results", pd.DataFrame(rows).to_csv(index=False),
                       file_name="screenshot-categories.csv", mime="text/csv")
