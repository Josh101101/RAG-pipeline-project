import os
import fitz 


def load_pdfs_from_directory(data_dir: str):

    documents = []

    for file_name in os.listdir(data_dir):
        if not file_name.lower().endswith(".pdf"):
            continue

        file_path = os.path.join(data_dir, file_name)
        pdf = fitz.open(file_path)

        for page_number in range(len(pdf)):
            page = pdf[page_number]
            text = page.get_text()

            if not text or not text.strip():
                continue

            documents.append(
                {
                    "text": text.strip(),
                    "source": file_name,
                    "page": page_number + 1, 
                }
            )

        pdf.close()

    return documents
