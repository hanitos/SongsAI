
import json
import re
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union
from rank_bm25 import BM25Okapi
from collections import defaultdict
from sentence_transformers import SentenceTransformer

# ---------- Helpers: cleaning & extraction ----------

def strip_markdown_links(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)



def extract_song_block_from_markdown(markdown: str) -> str:
    """
    Find the song block by locating the row that contains the song header + credits.
    This avoids picking '# stats.mako.co.il is blocked'.
    """
    # Find the song header row (it appears inside a table row in your markdown)
    m = re.search(r"\|\s*#\s+.*?<br>\*\*מילים:", markdown, flags=re.DOTALL)
    if not m:
        return ""

    start = m.start()

    # Cut until the "report an error" section (end of lyrics area)
    end = len(markdown)
    for marker in ["דווח על טעות", "תגובות"]:
        idx = markdown.find(marker, start)
        if idx != -1:
            end = min(end, idx)

    return markdown[start:end]

def _unwrap_table_row(line: str) -> str:
    # Converts: "| # title<br>.... | |     |"  -> "# title<br>...."
    if not line.strip().startswith("|"):
        return line.strip()

    # split table row into cells, keep meaningful first cell
    cells = [c.strip() for c in line.split("|") if c.strip()]
    if not cells:
        return ""
    # ignore separator rows like '---'
    if all(set(c) <= set("-:") for c in cells):
        return ""
    return cells[0]


def parse_title_artist_lyrics(block: str) -> Dict[str, str]:
    """
    Parses a Shironet/Firecrawl markdown block and returns:
    {title, artist, lyrics}

    Handles:
    - Song content embedded inside markdown tables (| ... | ... |)
    - <br> line breaks
    - Markdown links: [text](url) -> text
    - Removes credits lines (מילים/לחן)
    - Stops before UI sections (דווח על טעות / תגובות)
    """

    if not block:
        return {"title": "", "artist": "", "lyrics": ""}

    # 1) Helper: remove Markdown links but keep the visible text
    def strip_markdown_links(text: str) -> str:
        return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # 2) Helper: Shironet content often appears in the FIRST table cell.
    #    This keeps the first meaningful cell and drops the trailing table garbage.
    def cut_table_tail(line: str) -> str:
        s = line.strip()
        if not s.startswith("|"):
            return s

        # split row into cells, keep first meaningful cell (non-empty, not just ---)
        cells = [c.strip() for c in s.split("|")]
        for c in cells:
            if not c:
                continue
            # skip separator-like cells
            if set(c) <= set("-:"):
                continue
            return c
        return ""

    # 3) First, unwrap table rows BEFORE expanding <br> into new lines
    lines_raw = block.splitlines()
    lines_raw = [cut_table_tail(ln) for ln in lines_raw]
    text = "\n".join(lines_raw)

    # 4) Convert HTML breaks to real newlines, remove markdown formatting
    text = text.replace("<br>", "\n")
    text = strip_markdown_links(text)
    text = text.replace("**", "")

    # 5) Clean lines while preserving blank lines (useful for verse detection)
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        s = line.strip()

        # stop at UI sections if they still appear
        if "דווח על טעות" in s or "תגובות" in s:
            break

        # drop images/buttons leftovers
        if "![" in s or "![](" in s:
            continue

        # keep blank lines (but we'll collapse multiple later)
        cleaned_lines.append(s)

    # 6) Collapse multiple consecutive blank lines into one
    compact: List[str] = []
    prev_empty = False
    for s in cleaned_lines:
        is_empty = (s == "")
        if is_empty and prev_empty:
            continue
        compact.append(s)
        prev_empty = is_empty

    # 7) Extract title + artist
    title = ""
    artist = ""

    i = 0

    # Skip any leading empties
    while i < len(compact) and compact[i] == "":
        i += 1

    # Title line usually starts with "# "
    if i < len(compact) and compact[i].startswith("# "):
        title = compact[i][2:].strip()
        i += 1

    # Skip empties between title and artist
    while i < len(compact) and compact[i] == "":
        i += 1

    # Artist is often the next non-empty line
    if i < len(compact):
        artist = compact[i].strip()
        i += 1

    # 8) Skip credits lines (מילים/לחן) if present
    while i < len(compact):
        s = compact[i].strip()
        if s == "":
            i += 1
            continue
        if "מילים:" in s or "לחן:" in s:
            i += 1
            continue
        break

    # 9) The rest is lyrics; trim leading/trailing blanks
    lyrics_lines = compact[i:]

    while lyrics_lines and lyrics_lines[0] == "":
        lyrics_lines.pop(0)
    while lyrics_lines and lyrics_lines[-1] == "":
        lyrics_lines.pop()

    lyrics = "\n".join(lyrics_lines).strip()

    return {"title": title, "artist": artist, "lyrics": lyrics}

# ---------- Chunking (“בתים”) ----------

def chunk_lyrics_into_verses(lyrics: str,
                            lines_per_chunk: int = 6,
                            overlap: int = 1) -> List[str]:
    """
    Preferred: split by blank lines into verses.
    Fallback: fixed-size chunks of N lines with overlap.
    """
    if not lyrics:
        return []

    lines = lyrics.splitlines()

    # Try verse split by blank lines
    verses: List[List[str]] = []
    current: List[str] = []
    for ln in lines:
        if ln.strip() == "":
            if current:
                verses.append(current)
                current = []
        else:
            current.append(ln.strip())
    if current:
        verses.append(current)

    # If we got multiple verses, use them
    if len(verses) >= 2:
        return ["\n".join(v) for v in verses if v]

    # Fallback: fixed-size chunks
    nonempty = [ln.strip() for ln in lines if ln.strip()]
    chunks: List[str] = []
    step = max(1, lines_per_chunk - overlap)
    for start in range(0, len(nonempty), step):
        chunk_lines = nonempty[start:start + lines_per_chunk]
        if chunk_lines:
            chunks.append("\n".join(chunk_lines))
    return chunks


# ---------- Tokenization for BM25 ----------

_hebrew_punct_re = re.compile(r"[^\w\u0590-\u05FF]+", re.UNICODE)

def tokenize_hebrew(text: str) -> List[str]:
    """
    Simple tokenization: keep Hebrew letters/numbers/underscore as tokens.
    (MVP: no stemming/lemmatization).
    """
    text = text.lower()
    text = _hebrew_punct_re.sub(" ", text)
    return [t for t in text.split() if t]


# ---------- Build corpus from Firecrawl JSON files ----------

def load_firecrawl_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_chunk_corpus(raw_dir: Path) -> List[Dict[str, Any]]:
    """
    Returns a list of chunks with metadata:
    {song_id, title, artist, chunk_id, text}
    """
    items: List[Dict[str, Any]] = []
    json_files = sorted(raw_dir.glob("*.json"))

    for fp in json_files:
        data = load_firecrawl_json(fp)

        # Firecrawl outputs sometimes have 'markdown' top-level
        markdown = data.get("markdown") # or data.get("data", {}).get("markdown") or ""
        # url = data.get("url") or data.get("data", {}).get("url") or ""

        block = extract_song_block_from_markdown(markdown)
        parsed = parse_title_artist_lyrics(block)

        title, artist, lyrics = parsed["title"], parsed["artist"], parsed["lyrics"]
        if not lyrics:
            continue

        song_id = fp.stem  # e.g. shironet_11554
        verses = chunk_lyrics_into_verses(lyrics, lines_per_chunk=6, overlap=1)

        for j, v in enumerate(verses):
            items.append({
                "song_id": song_id,
                "title": title,
                "artist": artist,
                "url": data.get("metadata", {}).get("url", ""),
                "chunk_id": f"{song_id}_v{j+1}",
                "text": v
            })

    return items


# ---------- Search + dedup by song ----------

def search_bm25(query: str,
                bm25,
                chunks: List[Dict[str, Any]],
                tokenized_corpus: List[List[str]],
                top_k_chunks: int = 20,
                top_k_songs: int = 5,
                evidence_per_song: int = 2,
                return_bm25_chunks: bool = False) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:

    q_tokens = tokenize_hebrew(query)
    scores = bm25.get_scores(q_tokens)

    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k_chunks]

    # collect chunk-level hits
    bm25_chunks = []
    grouped = defaultdict(list)
    for i in ranked_idx:
        hit = chunks[i].copy()
        hit["score"] = float(scores[i])
        bm25_chunks.append(hit)
        grouped[hit["song_id"]].append(hit)

    results = []
    for song_id, hits in grouped.items():
        hits_sorted = sorted(hits, key=lambda x: x["score"], reverse=True)
        song_score = hits_sorted[0]["score"]
        results.append({
            "song_id": song_id,
            "title": hits_sorted[0]["title"],
            "artist": hits_sorted[0]["artist"],
            "url": hits_sorted[0]["url"],
            "score": song_score,
            "evidence": [h["text"] for h in hits_sorted[:evidence_per_song]]
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    results = results[:top_k_songs]

    if return_bm25_chunks:
        return results, bm25_chunks
    return results

def build_embeddings(model: SentenceTransformer,
                     chunks: List[Dict[str, Any]],
                     batch_size: int = 64) -> np.ndarray:
    texts = [c["text"] for c in chunks]
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True  # חשוב לקוסיין מהיר
    )
    return np.asarray(emb, dtype=np.float32)

def search_semantic(query: str,
                    model: SentenceTransformer,
                    chunk_embeddings: np.ndarray,
                    chunks: List[Dict[str, Any]],
                    top_k_chunks: int = 20) -> List[Dict[str, Any]]:
    q_emb = model.encode([query], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype=np.float32)[0]

    # cosine similarity (כי מנורמל)
    scores = chunk_embeddings @ q_emb  # (N,)
    ranked_idx = np.argsort(-scores)[:top_k_chunks]

    semantic_chunks = []
    for i in ranked_idx:
        hit = chunks[int(i)].copy()
        hit["score"] = float(scores[int(i)])
        semantic_chunks.append(hit)

    return semantic_chunks

def build_semantic_index(chunks: List[Dict],
                         model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
                         batch_size: int = 64):
    """
    Returns: model, embeddings (N,D) L2-normalized
    """
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # important: enables fast cosine via dot product
    )
    return model, emb


def rrf_fuse_chunks(bm25_chunks: List[Dict[str, Any]],
                    semantic_chunks: List[Dict[str, Any]],
                    k: int = 60) -> List[Dict[str, Any]]:
    """
    מחזיר רשימת chunks מאוחדת עם fused_score לפי RRF.
    דורש שלכל chunk יש chunk_id ייחודי.
    """
    fused = {}

    # rank-based contribution
    for rank, ch in enumerate(bm25_chunks, start=1):
        cid = ch["chunk_id"]
        if cid not in fused:
            fused[cid] = ch.copy()
            fused[cid]["bm25_score"] = ch.get("score", 0.0)
            fused[cid]["semantic_score"] = 0.0
            fused[cid]["fused_score"] = 0.0
        fused[cid]["fused_score"] += 1.0 / (k + rank)

    for rank, ch in enumerate(semantic_chunks, start=1):
        cid = ch["chunk_id"]
        if cid not in fused:
            fused[cid] = ch.copy()
            fused[cid]["bm25_score"] = 0.0
            fused[cid]["semantic_score"] = ch.get("score", 0.0)
            fused[cid]["fused_score"] = 0.0
        else:
            fused[cid]["semantic_score"] = ch.get("score", 0.0)
        fused[cid]["fused_score"] += 1.0 / (k + rank)

    fused_list = list(fused.values())
    fused_list.sort(key=lambda x: x["fused_score"], reverse=True)
    return fused_list

def aggregate_songs_from_chunks(chunks_ranked: List[Dict[str, Any]],
                                score_field: str,
                                top_k_songs: int,
                                evidence_per_song: int) -> List[Dict[str, Any]]:
    grouped = defaultdict(list)
    for ch in chunks_ranked:
        grouped[ch["song_id"]].append(ch)

    results = []
    for song_id, hits in grouped.items():
        hits_sorted = sorted(hits, key=lambda x: x[score_field], reverse=True)
        song_score = float(hits_sorted[0][score_field])
        results.append({
            "song_id": song_id,
            "title": hits_sorted[0]["title"],
            "artist": hits_sorted[0]["artist"],
            "url": hits_sorted[0]["url"],
            "score": song_score,
            "evidence": [h["text"] for h in hits_sorted[:evidence_per_song]]
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k_songs]



def search_hybrid(query: str,
                  bm25,
                  chunks: List[Dict[str, Any]],
                  tokenized_corpus: List[List[str]],
                  st_model: SentenceTransformer,
                  chunk_embeddings: np.ndarray,
                  top_k_chunks: int = 30,
                  top_k_songs: int = 5,
                  evidence_per_song: int = 2,
                  rrf_k: int = 60) -> Dict[str, Any]:

    # BM25
    bm25_song_results, bm25_chunks = search_bm25(
        query=query,
        bm25=bm25,
        chunks=chunks,
        tokenized_corpus=tokenized_corpus,
        top_k_chunks=top_k_chunks,
        top_k_songs=top_k_songs,
        evidence_per_song=evidence_per_song,
        return_bm25_chunks=True
    )

    # Semantic
    semantic_chunks = search_semantic(
        query=query,
        model=st_model,
        chunk_embeddings=chunk_embeddings,
        chunks=chunks,
        top_k_chunks=top_k_chunks
    )

    # Hybrid fuse at chunk level
    hybrid_chunks = rrf_fuse_chunks(bm25_chunks=bm25_chunks,
                                    semantic_chunks=semantic_chunks,
                                    k=rrf_k)[:top_k_chunks]

    # Aggregate to songs using fused_score
    hybrid_song_results = aggregate_songs_from_chunks(
        chunks_ranked=hybrid_chunks,
        score_field="fused_score",
        top_k_songs=top_k_songs,
        evidence_per_song=evidence_per_song
    )

    return {
        "hybrid_results": hybrid_song_results,
        "bm25_results": bm25_song_results,
        "bm25_chunks": bm25_chunks,
        "semantic_chunks": semantic_chunks,
        "hybrid_chunks": hybrid_chunks
    }


if __name__ == "__main__":
    RAW_DIR = Path("data/raw/firecrawl")
    chunks = build_chunk_corpus(RAW_DIR)
    print(f"Loaded {len(chunks)} chunks.")

    tokenized_corpus = [tokenize_hebrew(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    # Semantic setup (פעם אחת)
    st_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    chunk_embeddings = build_embeddings(st_model, chunks, batch_size=64)

    while True:
        q = input("\nQuery (or 'exit'): ").strip()
        if q.lower() == "exit":
            break

        out = search_hybrid(
            query=q,
            bm25=bm25,
            chunks=chunks,
            tokenized_corpus=tokenized_corpus,
            st_model=st_model,
            chunk_embeddings=chunk_embeddings,
            top_k_chunks=30,
            top_k_songs=5,
            evidence_per_song=2,
            rrf_k=60
        )

        # תדפיסי את תוצאת ההיבריד כברירת מחדל
        for r in out["hybrid_results"]:
            print("\n---")
            print(f"{r['title']} — {r['artist']}  (hybrid_score={r['score']:.6f})")
            for ev in r["evidence"]:
                print("\n" + ev)

