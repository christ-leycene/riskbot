import pymupdf
from docx import Document
import tiktoken

# On utilise l'encodage standard des modèles récents
ENCODING = tiktoken.get_encoding("cl100k_base")

def extract_and_chunk(file_path: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    """
    Extrait le texte d'un PDF ou DOCX et le découpe en chunks de ~512 tokens.
    """
    full_text = ""

    # 1. Extraction selon le type de fichier
    if file_path.lower().endswith(".pdf"):
        doc = pymupdf.open(file_path)
        for page in doc:
            full_text += page.get_text() + "\n"
        doc.close()
        
    elif file_path.lower().endswith(".docx"):
        doc = Document(file_path)
        # Paragraphes
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        # Tableaux
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text)
        full_text = "\n".join(parts)
        
    else:
        raise ValueError(f"Format non supporté : {file_path}")

    # 2. Découpage (Chunking)
    tokens = ENCODING.encode(full_text)
    chunks = []
    start = 0
    
    while start < len(tokens):
        # On prend un morceau de 'chunk_size'
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        
        # On convertit les tokens en texte lisible
        chunks.append(ENCODING.decode(chunk_tokens))
        
        # Si on est à la fin du document, on arrête la boucle
        if end == len(tokens):
            break
            
        # On avance en gardant le chevauchement (overlap)
        start = end - overlap

    return chunks

# --- TEST DU SCRIPT ---
if __name__ == "__main__":
    # Remplace par ton fichier PDF ou DOCX
    fichier_test = "sample_text.pdf" 
    
    print(f"--- Test de Chunking sur : {fichier_test} ---")
    liste_chunks = extract_and_chunk(fichier_test)
    
    print(f"Nombre total de chunks créés : {len(liste_chunks)}\n")
    
    for i, chunk in enumerate(liste_chunks):
        # On compte combien de tokens fait le chunk pour vérifier
        nb_tokens = len(ENCODING.encode(chunk))
        print(f"--- Chunk {i + 1} ({nb_tokens} tokens) ---")
        print(chunk)
        print("-" * 40)