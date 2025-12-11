from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup

def load_and_extract(url):
    # 1. Load website with JavaScript rendered using Playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle")
        html = page.content()
        browser.close()

    # 2. Parse HTML and preserve links
    soup = BeautifulSoup(html, "html.parser")

    # Convert <a href="..."> to "text (link)"
    for a in soup.find_all("a"):
        text = a.get_text(strip=True)
        href = a.get("href", "")
        if href:
            replacement = f"{text} ({href})"
        else:
            replacement = text
        a.replace_with(replacement)

    # 3. Extract clean readable text
    clean_text = soup.get_text(separator="\n", strip=True)

    return clean_text

url = "https://dhina17.dev"
#loader = WebBaseLoader(url)
text = load_and_extract(url)

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_text(text=text)
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma.from_texts(chunks, embedding=embeddings)

llm = Ollama(model="llama3")
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

while True:
    q = input("You: ").strip()
    if q.lower() in ("exit", "quit"):
        break
    result = qa(q)
    print(result["result"])
