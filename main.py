import streamlit as sl
import langchain_helper as lch
import textwrap

sl.title("Youtube Assistant")

with sl.sidebar:
    with sl.form(key='my-form'):
        youtube_url=sl.sidebar.text_area(
            label="What is the youtube url?",
            max_chars=50
        )
        query=sl.sidebar.text_area(
            label="Ask me about the video!!",
            max_chars=50,
            key="query"
        )

        submit_button = sl.form_submit_button(label="Submit")

if query and youtube_url:
    db = lch.create_vector_db_from_youtube_url(youtube_url)
    response = lch.get_response_from_query(db, query)
    sl.subheader("Answer: ")
    sl.text(textwrap.fill(response, width=80))