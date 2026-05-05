# import all Libraries
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Set Environment Variable
from dotenv import load_dotenv
import os
load_dotenv()

# Load the PDF to texts
def load_pdf(mypdf):
    reader = PdfReader(mypdf)
    text = ""
    print(len(reader.pages))
    for page in reader.pages:
        text += page.extract_text()
    return text

# Split the Text to Chunks
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    return splitter.split_text(text)

# Create Embedding and load it to Chroma DB
def create_vectorstore(splitted_text):
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    Vectorstore = Chroma.from_texts(splitted_text,embeddings)
    return Vectorstore

# Build the Chain Model
def build_qa_chain(Vectorstore):
    #Create a LLM
    llm = ChatGroq(
        api_key= os.getenv("GROQ_API_KEY"),
        model_name = "llama-3.3-70b-versatile",
        temperature=0)
    
    #Define the Prompt
    prompt_template = """
    Use the following context to answer the question clearly and concisely.
    If you don't know the answer, say "I couldn't find that in the document."

    Context: {context}
    Question: {question}
    Answer:
    """

    #Create Prompt Template
    prompt = PromptTemplate(
        template = prompt_template,
        input_variables = ['context','question']
    )

    retreiver = Vectorstore.as_retriever(search_kwargs={'k':3})

    # Modern LCEL(Langchain Expression Language) chain 
    chain = (
        {"context": retreiver, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

# Main Function 
def Main_function(mypdf,Question):
    print('Loading PDF..')
    Text = load_pdf(mypdf)

    print('Splitting Text..')
    Chunks = split_text(Text)

    print('Creating Embeddings...')
    Vectorstore = create_vectorstore(Chunks)

    print('Building QA chain...')
    qa_chain = build_qa_chain(Vectorstore)

    print('Retrieving Answer')
    Answer = qa_chain.invoke(Question)

    print(f'Answer: {Answer}')

if __name__ == '__main__':
    Main_function('Test_file.pdf','What is this document about?')
    


