import pdfplumber
from pathlib import Path
from typing import List, Dict
from llama_index.core.schema import Document

class DocumentLoader:
    @staticmethod
    def load_pdf(file_name) -> List[Documents]:
        file_path = Path(file_name)

        if not file_path.exists():
            raise FileNotFoundError(f'The file {file_name} does not exist.')

        documents = []

        with pdfplumber.open(file_path) as f:
            for page_no, page in enumerate(f.pages, start=1):
                page_text = page.extract_text()
                if not page_text or not page_text.strip():
                    continue
                
                doc_id = f"{file_path.name}::p{page_no}"

                documents.append(
                    Document(
                        id = doc_id,
                        text=page_text.strip(),
                        metadata={
                            "file_name": file_path.name,
                            "file_path": str(file_path),
                            "page": page_no,
                            "total_pages": len(f.pages),
                            "source": str(file_path),   # document identity
                            "loader": "pdfplumber",     # parser identity
                        },
                    )
                )
        
            if not documents:
                raise ValueError(
                    f"No extractable text found in {file_path.name}. "
                )

        return documents
