from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from uipath_langchain.chat.models import UiPathChat
from uipath_langchain.embeddings import UiPathOpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

load_dotenv()

embed_model = UiPathOpenAIEmbeddings(model="text-embedding-ada-002")

#video_url = "https://www.youtube.com/watch?v=lG7Uxts9SXs"
#my_query = "Brief about second project discussed"

llm_model = UiPathChat(
        model="anthropic.claude-3-7-sonnet-20250219-v1:0",
        temperature=0,
        max_tokens=4097,
        timeout=None,
        max_retries=2
    )

def create_vector_db_from_youtube_url(video_url: str) -> FAISS:
    loader = YoutubeLoader.from_youtube_url(video_url)
    transcript = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(transcript)

    db = FAISS.from_documents(docs,embed_model)
    return db

def get_response_from_query(db, query, k=4):
    #Text ada can handle 8192
    docs = db.similarity_search(query, k=k)
    docs_page_content = " ".join([d.page_content for d in docs])

    prompt = PromptTemplate(
        input_variables=["question", docs],
        template="""
        You are a helpful youtube assistant that can answer questions about videos based on the video's transcript.

        Answer the following question: {question}
        By searching the following video transcript: {docs}

        Only use the factual information from the transcript to answer the question.

        If you feel like you don't have enough information to answer the question, say "I don't know".

        Your answers should be deatiled.
        """,
    )
    chain = LLMChain(llm=llm_model, prompt=prompt)
    response = chain.run(question=query, docs=docs_page_content)
    response = response.replace("\n","")
    return response

#if __name__ == "__main__":
#    vec_db = create_vector_db_from_youtube_url(video_url)
#    print(get_response_from_query(vec_db, my_query))