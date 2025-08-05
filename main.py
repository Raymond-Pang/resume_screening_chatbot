import marimo

__generated_with = "0.13.15"
app = marimo.App(width="medium", layout_file="layouts/main.grid.json")


@app.cell
def _(mo):
    mo.md(r"""# Step 1: Import Necessary Libraries and set up the API""")
    return


@app.cell
def _():
    import os
    from PyPDF2 import PdfReader
    import marimo as mo
    from openai import OpenAI
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return Document, FAISS, HuggingFaceEmbeddings, OpenAI, PdfReader, mo, os


@app.cell
def _(HuggingFaceEmbeddings):
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return (embeddings,)


@app.cell
def _(OpenAI):
    # LLM model configuration
    # should be changed to text area (modify later!!!)
    api_key = ""
    base_url = ""
    model = "meta-llama/Llama-3.1-8B-Instruct"

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )
    return client, model


@app.cell
def _(mo):
    # this cannot upload the files into our folder (no use!!!)
    files = mo.vstack([mo.ui.file(label="Upload Resumes", filetypes=[".pdf"], kind="button", multiple=True), mo.ui.file(filetypes=[".pdf"], kind="area", multiple=True)])

    files
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    # Step 2: Prepare Candidate Resumes
    ## please change the folder directory 
    ## dataset is from Kaggle https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset?select=data
    """
    )
    return


@app.cell
def _(Document, PdfReader, os):
    # Directory containing the PDF resume files (should be changed!!!)
    resumes_dir = "testing_resumes/"

    # List all PDF files in the resumes directory
    pdf_files = [f for f in os.listdir(resumes_dir) if f.endswith('.pdf')]

    candidate_resumes = []

    # Load each PDF into a Document object
    for pdf_file in pdf_files:
        file_path = os.path.join(resumes_dir, pdf_file)
        with open(file_path, 'rb') as f:
            reader = PdfReader(f)
            text = ''
            for page in reader.pages:
                text += page.extract_text()
            doc = Document(page_content=text)
            doc.metadata = {"tag": f"Candidate-{pdf_file[:-4]}"}
            candidate_resumes.append(doc)

    # check the number of resumes loaded
    print(f"the number of resumes loaded: {len(candidate_resumes)}")
    return (candidate_resumes,)


@app.cell
def _(candidate_resumes):
    # view the records
    candidate_resumes
    return


@app.cell
def _(mo):
    mo.md(r"""# Step 3: Prepare Job Description and Vector Store""")
    return


@app.cell
def _(mo):
    job_desc = mo.ui.text_area(label="Job Description", full_width=True)
    return (job_desc,)


@app.cell
def _(job_desc):
    job_desc
    return


@app.cell
def _(FAISS, candidate_resumes, embeddings, job_desc):
    # Create vector store from candidate resumes
    vector_store = FAISS.from_documents(candidate_resumes, embeddings)

    # Retrieve 3 relevant resumes from the vector store (select the number you want to retrieve!!!)
    relevant_resumes = vector_store.similarity_search(job_desc.value, k=3)
    return (relevant_resumes,)


@app.cell
def _(mo):
    mo.md(
        """
    # Shortlist Candidates (Top 3):
    ## used in the UI
    """
    )
    return


@app.cell
def _(mo, relevant_resumes):
    # display in the marimo ui
    accordion_content = {}

    for candidate in relevant_resumes:
        candidate_tag = candidate.metadata['tag']
        accordion_content[candidate_tag] = candidate.page_content

    mo.accordion(accordion_content)
    return


@app.cell
def _(mo):
    mo.md(
        r"""
    # Step 4: LLM Chatbot Configuration
    ## prompt engineering and parameters may improve the performance
    """
    )
    return


@app.cell
def _(relevant_resumes):
    prompt = """
    You are an expert in resume screening. Given the job description and candidate resumes, evaluate each candidate's suitability for the position.
    Provide a brief screening result for each candidate, summarize on their relevant experience, skills, and qualifications.

    Bellow are the candidate resumes:
    {}
    """

    # add the retrieval result into the prompt
    system_prompt = prompt.format(relevant_resumes)
    return (system_prompt,)


@app.cell
def _(mo):
    # temperature 0 produces more deterministic output
    temp = mo.ui.slider(
        start=0, stop=1, step=0.1, show_value=True, label="Temperature"
    )

    temp
    return (temp,)


@app.cell
def _(mo):
    # to get consistent response
    seed = mo.ui.text(label="Seed")

    seed
    return (seed,)


@app.cell
def _(seed):
    print(seed.value)
    return


@app.cell
def _(client, mo, model, seed, system_prompt, temp):
    def llm_model(user_messages): 
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_messages[-1].content}
            ],
            # parameters to control the response (can be adjusted to check the response quality)
            temperature=temp.value,
            seed=seed.value
        )   
        return response

    mo.ui.chat(llm_model)
    return


if __name__ == "__main__":
    app.run()
