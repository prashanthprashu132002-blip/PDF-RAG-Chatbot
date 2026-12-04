# PDF RAG Chatbot

A Streamlit application that extracts text from PDFs, splits it into chunks, embeds the chunks, stores them in ChromaDB, retrieves relevant passages, and asks Gemini to answer using the retrieved context.

## Requirements
- Python 3.10 or newer
- A Gemini API key
- Internet connection for Gemini embedding and answer generation

## Setup (Windows / VS Code)

1. Extract this project folder.
2. Open the folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:

   ```powershell
   py -m venv venv
   ```

5. Activate it:

   ```powershell
   .\venv\Scripts\activate
   ```

6. Install packages:

   ```powershell
   pip install -r requirements.txt
   ```

7. Get an API key from Google AI Studio: https://aistudio.google.com/apikey
8. Copy `.env.example` and rename the copy to `.env`.
9. Open `.env` and replace the placeholder with your key:

   ```text
   GEMINI_API_KEY=your_actual_key
   ```

10. Run the app:

   ```powershell
   streamlit run app.py
   ```

11. In the browser, upload a text-based PDF, click **Process PDF**, and ask a question.

## How it works
1. `pypdf` extracts text page by page.
2. The app splits page text into overlapping chunks.
3. Gemini embeddings convert chunks and questions into vectors.
4. ChromaDB stores vectors and retrieves similar chunks.
5. Gemini generates an answer from the retrieved PDF context.

## Important notes
- The app currently indexes one PDF at a time; processing another PDF replaces the previous index.
- Scanned/image-only PDFs need OCR before text extraction.
- Keep `.env` private. Never upload API keys to GitHub.
- Answers can still be imperfect. Check the cited page numbers against the source PDF.
