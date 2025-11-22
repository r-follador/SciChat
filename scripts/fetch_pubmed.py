#!/usr/bin/env python3
"""
Download PubMed records via NCBI E-utilities and upsert them into scichat_papers.

Env vars (defaults in parentheses):
  DB_HOST (localhost)
  DB_PORT (5432)
  DB_NAME (scichat)
  DB_USER (postgres)
  DB_PASSWORD
  NCBI_API_KEY (optional but recommended for higher rate limits)
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sys
from typing import Dict, Iterable, List, Optional

import psycopg
import requests
import xml.etree.ElementTree as ET


ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

DB_HOST= "localhost"
DB_PORT= "5433"
DB_NAME= "scichat"
DB_USER= "postgres"
DB_PASSWORD= "my-postgres-password"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch PubMed entries into scichat_papers.")
    parser.add_argument(
        "query",
        help="E-utilities search query (e.g. 'NBK25497[BOOK] OR scichat').",
    )
    parser.add_argument(
        "-n",
        "--max-results",
        type=int,
        default=50,
        help="Maximum number of PubMed IDs to fetch.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="How many IDs to fetch per efetch call (<=200).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and parse but do not write to the database.",
    )
    return parser.parse_args()


def db_connect() -> psycopg.Connection:
    conn = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    conn.autocommit = False
    return conn


def esearch_ids(term: str, max_results: int, api_key: Optional[str]) -> List[str]:
    params = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": max_results,
    }
    if api_key:
        params["api_key"] = api_key
    resp = requests.get(ESEARCH_URL, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return data.get("esearchresult", {}).get("idlist", [])


def chunked(seq: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def parse_article(pubmed_article: ET.Element) -> Dict[str, object]:
    pmid = pubmed_article.findtext(".//MedlineCitation/PMID")
    title = pubmed_article.findtext(".//Article/ArticleTitle")

    abstract_parts = [t.text or "" for t in pubmed_article.findall(".//Abstract/AbstractText")]
    abstract = "\n".join([p.strip() for p in abstract_parts if p.strip()]) or None

    authors: List[str] = []
    for author in pubmed_article.findall(".//AuthorList/Author"):
        last = author.findtext("LastName")
        fore = author.findtext("ForeName")
        collective = author.findtext("CollectiveName")
        if collective:
            authors.append(collective)
        elif last and fore:
            authors.append(f"{fore} {last}")
        elif last:
            authors.append(last)

    journal = pubmed_article.findtext(".//Journal/Title")

    pub_date = _extract_pub_date(pubmed_article)

    return {
        "pubmed_id": pmid,
        "title": title,
        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
        "abstract": abstract,
        "authors": authors or None,
        "journal": journal,
        "pub_date": pub_date,
    }


def _extract_pub_date(pubmed_article: ET.Element) -> Optional[dt.date]:
    # Try ArticleDate first, then JournalIssue PubDate.
    year = pubmed_article.findtext(".//Article/ArticleDate/Year")
    month = pubmed_article.findtext(".//Article/ArticleDate/Month")
    day = pubmed_article.findtext(".//Article/ArticleDate/Day")

    if not year:
        pubdate = pubmed_article.find(".//Journal/JournalIssue/PubDate")
        if pubdate is not None:
            year = pubdate.findtext("Year") or pubdate.findtext("MedlineDate")
            month = pubdate.findtext("Month")
            day = pubdate.findtext("Day")

    if not year:
        return None

    try:
        y = int(year[:4])
        m = _month_to_int(month) if month else 1
        d = int(day) if day and day.isdigit() else 1
        return dt.date(y, m, d)
    except Exception:
        return None


def _month_to_int(month: str) -> int:
    month = month.strip()
    if month.isdigit():
        return int(month)
    lookup = {
        "Jan": 1,
        "Feb": 2,
        "Mar": 3,
        "Apr": 4,
        "May": 5,
        "Jun": 6,
        "Jul": 7,
        "Aug": 8,
        "Sep": 9,
        "Oct": 10,
        "Nov": 11,
        "Dec": 12,
    }
    return lookup.get(month[:3].title(), 1)


def efetch_details(ids: List[str], api_key: Optional[str]) -> List[Dict[str, object]]:
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml",
    }
    if api_key:
        params["api_key"] = api_key
    resp = requests.get(EFETCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    return [parse_article(article) for article in root.findall(".//PubmedArticle")]


def upsert_documents(conn: psycopg.Connection, docs: Iterable[Dict[str, object]]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO scichat_papers (
                pubmed_id, title, url, abstract, authors, journal, pub_date
            )
            VALUES (
                %(pubmed_id)s, %(title)s, %(url)s, %(abstract)s, %(authors)s, %(journal)s, %(pub_date)s
            )
            ON CONFLICT (pubmed_id) DO UPDATE
            SET
                title = EXCLUDED.title,
                url = EXCLUDED.url,
                abstract = EXCLUDED.abstract,
                authors = EXCLUDED.authors,
                journal = EXCLUDED.journal,
                pub_date = EXCLUDED.pub_date
            """,
            list(docs),
        )
    conn.commit()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    api_key = os.getenv("NCBI_API_KEY")

    logging.info("Searching PubMed for: %s", args.query)
    ids = esearch_ids(args.query, args.max_results, api_key)
    logging.info("Found %d PubMed IDs", len(ids))
    if not ids:
        return 0

    all_docs: List[Dict[str, object]] = []
    for batch in chunked(ids, min(args.batch_size, 200)):
        logging.info("Fetching details for %d IDs", len(batch))
        docs = efetch_details(batch, api_key)
        all_docs.extend(docs)

    logging.info("Parsed %d documents", len(all_docs))

    if args.dry_run:
        for doc in all_docs:
            logging.info("Would upsert PMID %s: %s", doc["pubmed_id"], doc["title"])
        return 0

    with db_connect() as conn:
        upsert_documents(conn, all_docs)
    logging.info("Upserted %d documents into scichat_papers", len(all_docs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
