"""Indeks Qdrant per halaman dengan pencarian semantik dan kata kunci."""

from functools import lru_cache
import hashlib
import json
import os
import re

from .config import OUT, DATA, CIS, TERMS, QDRANT, EMBEDDER


def norm(s):
    return " ".join(
        s.replace("\u00ad", "").replace("Y ou", "You").replace("T o ", "To ").split()
    )


def windows(body, size=85, overlap=15):
    words = body.split()
    for i in range(0, len(words), size - overlap):
        yield " ".join(words[i : i + size])
        if i + size >= len(words):
            break


def documents():
    from pypdf import PdfReader

    chunks = []
    for filename in [CIS, TERMS]:
        for page_no, page in enumerate(
            PdfReader(DATA / "docs" / filename).pages, start=1
        ):
            body = norm(page.extract_text() or "")
            if not body:
                raise ValueError(f"Halaman kosong {filename}, {page_no}")

            def add(section, body):
                chunks.append(
                    dict(file=filename, page=page_no, section=section, text=norm(body))
                )

            if filename == CIS and page_no == 1:
                layout = page.extract_text(extraction_mode="layout")
                plans = [
                    norm(line)
                    for line in layout.splitlines()
                    if re.search(r"nbn\s+\d+\s*/\s*\d+.*\$", line)
                ]
                if not plans:
                    raise ValueError("Tabel harga Superloop tidak terbaca")
                add("Harga", " | ".join(plans))
                add("Promo", norm(layout).split("nbn Home Broadband")[0])
            if filename == CIS and page_no == 2:
                for title, start, end in [
                    ("Pembatalan", "Cancelling Your Plan", "Payment Accept"),
                    ("Pembayaran", "Billing", "Cancelling Your Plan"),
                ]:
                    if start in body:
                        add(
                            title,
                            start
                            + " "
                            + body.split(start, 1)[1].split(end, 1)[0][:720],
                        )
            if filename == TERMS and "13. Cancellation by You" in body:
                add(
                    "Kontrak",
                    "13. Cancellation by You "
                    + body.split("13. Cancellation by You", 1)[1].split(
                        "14. Consequence", 1
                    )[0][:1600],
                )
            for part in windows(body):
                add("Dokumen", part)
    return chunks


def client():
    from qdrant_client import QdrantClient

    if QDRANT:
        return QdrantClient(url=QDRANT, timeout=45, check_compatibility=False)
    return QdrantClient(path=str(OUT / "qdrant"))


@lru_cache(maxsize=1)
def encoder():
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(2)
    # Dengan path lokal, tokenizer tidak meminta metadata model lewat internet.
    cached_path = snapshot_download(EMBEDDER, local_files_only=True)
    return SentenceTransformer(cached_path, device="cpu", local_files_only=True)


def embed(texts, mode):
    if mode == "semantic":
        return encoder().encode(
            texts, normalize_embeddings=True, show_progress_bar=False, batch_size=8
        )
    from sklearn.feature_extraction.text import HashingVectorizer

    return (
        HashingVectorizer(n_features=2048, alternate_sign=False, ngram_range=(1, 2))
        .transform(texts)
        .toarray()
    )


def build_index(mode=None):
    from qdrant_client.models import Distance, VectorParams, PointStruct

    chunks = documents()
    mode = mode or os.getenv("EMBEDDING_MODE", "auto")
    if mode == "auto":
        try:
            encoder()
            mode = "semantic"
        except (OSError, ImportError, ValueError, RuntimeError):
            mode = "lexical"
    if mode not in ("semantic", "lexical"):
        raise ValueError("Gunakan semantic, lexical, atau auto")
    token = hashlib.sha256(
        json.dumps([mode, chunks], sort_keys=True).encode()
    ).hexdigest()[:12]
    collection = "retensi_" + token
    db = client()
    try:
        if not db.collection_exists(collection):
            n = 384 if mode == "semantic" else 2048
            db.create_collection(
                collection,
                vectors_config=VectorParams(size=n, distance=Distance.COSINE),
            )
        if db.count(collection, exact=True).count != len(chunks):
            vec = embed([c["text"] for c in chunks], mode)
            pts = [
                PointStruct(id=i, vector=v.tolist(), payload=c)
                for i, (v, c) in enumerate(zip(vec, chunks, strict=True))
            ]
            db.upsert(collection_name=collection, points=pts, wait=True)
        if db.count(collection, exact=True).count != len(chunks):
            raise RuntimeError("Indeks Qdrant belum lengkap")
    finally:
        db.close()
    info = dict(mode=mode, collection=collection, count=len(chunks))
    (OUT / "index.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Qdrant", info, flush=True)
    return info


def topics(q):
    q = q.lower()
    words = {
        "Promo": r"diskon|promo|discount|potongan|voucher|cashback",
        "Pembatalan": r"batal|berhenti|putus|cancel|terminat|penalti|denda|tutup layanan",
        "Kontrak": r"kontrak|contract|ketentuan|perjanjian|syarat",
        "Pembayaran": r"pembayaran|gagal bayar|refund|kartu|payment|pengembalian|tagihan terlambat",
        "Harga": r"kecepatan|harga|paket|murah|mbps|plan|turun kelas|hemat|banding|upgrade|downgrade|biaya bulanan|alternatif|tawarkan|tawaran|penawaran|rekomendasi|superloop|retensi|opsi",
    }
    return [k for k, v in words.items() if re.search(v, q)]


def cari_ketentuan_paket(pertanyaan, k=4):
    info = json.loads((OUT / "index.json").read_text())
    tags = topics(pertanyaan)
    if "Pembatalan" in tags and "Kontrak" not in tags:
        tags.insert(1, "Kontrak")
    translate = {
        "Harga": "monthly charge nbn speeds",
        "Promo": "promotional offers discounts",
        "Pembatalan": "cancelling your plan cancellation fees notice period",
        "Kontrak": "contract term termination agreement",
        "Pembayaran": "billing failed payment fees",
    }
    query = pertanyaan + " " + " ".join(translate[t] for t in tags)
    vec = embed([query], info["mode"])[0].tolist()
    db = client()
    try:
        hits = db.query_points(
            collection_name=info["collection"],
            query=vec,
            limit=info["count"],
            with_payload=True,
        ).points
    finally:
        db.close()
    # Prioritaskan bagian dokumen spesifik yang benar-benar diambil dari koleksi.
    selected = []
    for tag in tags:
        item = next((p.payload for p in hits if p.payload["section"] == tag), None)
        if item:
            selected.append(item)
    if not selected:
        selected = [h.payload for h in hits if h.score > 0.3][:2]
    return selected[:k]


if __name__ == "__main__":
    build_index()
