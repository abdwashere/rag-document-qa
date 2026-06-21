import os
import gradio as gr
from rag_pipeline import (
    load_and_split_documents,
    build_vector_store,
    get_llm_client,
    query_rag,
)

VECTOR_STORE_DIR = "vector_store"
UPLOAD_DIR = "documents"

llm_client = get_llm_client()
current_vector_db = None
uploaded_filenames = []


def process_documents(files):
    global current_vector_db, uploaded_filenames

    if not files:
        return "⚠️ Please upload at least one PDF.", ""

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    saved_paths = []

    for file in files:
        # Gradio gives us a temp file path; copy it into our documents folder
        filename = os.path.basename(file.name)
        dest_path = os.path.join(UPLOAD_DIR, filename)
        with open(file.name, "rb") as src, open(dest_path, "wb") as dst:
            dst.write(src.read())
        saved_paths.append(dest_path)
        if filename not in uploaded_filenames:
            uploaded_filenames.append(filename)

    chunks = load_and_split_documents(saved_paths)
    current_vector_db = build_vector_store(chunks, persist_dir=VECTOR_STORE_DIR)

    status = f"✅ Processed {len(saved_paths)} file(s), {len(chunks)} chunks created."
    file_list = "\n".join(f"- {f}" for f in uploaded_filenames)
    return status, file_list


def answer_question(question, history):
    global current_vector_db

    if history is None:
        history = []

    if current_vector_db is None:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "⚠️ Please upload and process a document first."})
        return history

    if not question.strip():
        return history

    result = query_rag(current_vector_db, llm_client, question)
    sources_text = ", ".join(str(s) for s in result["sources"])
    answer_with_sources = f"{result['answer']}\n\n📄 Sources: {sources_text}"

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer_with_sources})
    return history


with gr.Blocks(title="RAG Document Q&A") as demo:
    gr.Markdown("# 📚 RAG Document Q&A\nUpload PDF(s), then ask questions about their content.")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload PDF(s)",
                file_count="multiple",
                file_types=[".pdf"],
            )
            process_btn = gr.Button("Process Documents", variant="primary")
            status_box = gr.Textbox(label="Status", interactive=False)
            files_box = gr.Textbox(label="Loaded documents", interactive=False)

        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Q&A", height=400)
            question_box = gr.Textbox(label="Ask a question", placeholder="What is Ohm's law?")
            ask_btn = gr.Button("Ask")

    process_btn.click(
        fn=process_documents,
        inputs=[file_input],
        outputs=[status_box, files_box],
    )

    ask_btn.click(
        fn=answer_question,
        inputs=[question_box, chatbot],
        outputs=[chatbot],
    ).then(
        fn=lambda: "",
        outputs=[question_box],
    )

    question_box.submit(
        fn=answer_question,
        inputs=[question_box, chatbot],
        outputs=[chatbot],
    ).then(
        fn=lambda: "",
        outputs=[question_box],
    )

demo.launch()