#!/usr/bin/env python3
"""
Download PubMed records via NCBI E-utilities and upsert them into scichat_papers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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


def _esearch_json(params: Dict) -> Dict:
    resp = requests.get(ESEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    try:
        return resp.json()
    except requests.exceptions.JSONDecodeError as e:
        # Helpful debug if NCBI sends a broken JSON error again
        snippet = resp.text[:500]
        raise RuntimeError(
            f"ESearch returned non-JSON or malformed JSON. "
            f"Content-Type={resp.headers.get('Content-Type')}, "
            f"body preview={snippet!r}"
        ) from e


def _esearch_count(term: str, mindate: dt.date, maxdate: dt.date) -> int:
    params = {
        "db": "pubmed",
        "term": term,
        "retmode": "json",
        "retmax": 0,
        "datetype": "pdat",
        "mindate": mindate.strftime("%Y/%m/%d"),
        "maxdate": maxdate.strftime("%Y/%m/%d"),
        # strongly recommended by NCBI:
        # "tool": "scichat_pubmed_fetcher",
        # "email": "you@example.com",
    }
    data = _esearch_json(params)["esearchresult"]
    return int(data.get("count", 0))


def _fetch_range_ids(
        term: str,
        mindate: dt.date,
        maxdate: dt.date,
        max_results: int,
) -> List[str]:
    """
    Recursively fetch PubMed IDs for term between mindate and maxdate
    while respecting the 9,999 ESearch cap.
    """
    if max_results <= 0:
        return []

    count = _esearch_count(term, mindate, maxdate)
    if count == 0:
        return []

    # If count fits under 9,999, we can page normally.
    if count <= 9999:
        ids: List[str] = []
        retmax = 1000  # page size inside 9,999 limit
        retstart = 0

        while retstart < count and len(ids) < max_results:
            params = {
                "db": "pubmed",
                "term": term,
                "retmode": "json",
                "retstart": retstart,
                "retmax": min(retmax, max_results - len(ids)),
                "datetype": "pdat",
                "mindate": mindate.strftime("%Y/%m/%d"),
                "maxdate": maxdate.strftime("%Y/%m/%d"),
            }
            data = _esearch_json(params)["esearchresult"]
            batch = data.get("idlist", [])
            if not batch:
                break
            ids.extend(batch)
            retstart += len(batch)

        return ids[:max_results]

    # Otherwise, split the date range and recurse.
    # (binary split on the midpoint date)
    mid = mindate + (maxdate - mindate) / 2
    mid = dt.date(mid.year, mid.month, mid.day)

    if mid <= mindate:
        # Degenerate range (e.g. one day with >9999 hits) – very unlikely
        # for most biomedical queries, but we guard anyway.
        # Here we'd need a different partitioning (e.g. by journal),
        # but for now just cap at 9,999.
        return _fetch_range_ids(term, mindate, maxdate, min(max_results, 9999))

    left_ids = _fetch_range_ids(term, mindate, mid, max_results)
    remaining = max_results - len(left_ids)
    if remaining <= 0:
        return left_ids

    right_start = mid + dt.timedelta(days=1)
    right_ids = _fetch_range_ids(term, right_start, maxdate, remaining)

    return left_ids + right_ids


def esearch_ids(term: str, max_results: int) -> List[str]:
    """
    Get up to max_results PubMed IDs for a query, possibly > 9,999,
    by splitting the query over publication date ranges.
    """
    # You can tune the global date range if you want to restrict it.
    mindate = dt.date(1900, 1, 1)
    maxdate = dt.date.today()

    return _fetch_range_ids(term, mindate, maxdate, max_results)



def chunked(seq: List[str], size: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def parse_article(pubmed_article: ET.Element) -> Dict[str, object]:
    pmid = pubmed_article.findtext(".//MedlineCitation/PMID")
    title = pubmed_article.findtext(".//Article/ArticleTitle")
    #print(title)

    abstract_parts = [t.text or "" for t in pubmed_article.findall(".//Abstract/AbstractText")]
    abstract = " ".join([p.strip() for p in abstract_parts if p.strip()]) or None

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


def efetch_details(ids: List[str]) -> List[Dict[str, object]]:
    params = {
        "db": "pubmed",
        "id": ",".join(ids),
        "retmode": "xml",
    }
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


def run(query, max_results):
    print(f"Searching PubMed for: {query}")
    ids = esearch_ids(query, max_results)
    print(f"Found {len(ids)} PubMed IDs")
    if not ids:
        return

    all_docs: List[Dict[str, object]] = []
    for batch in chunked(ids, 300):
        print(f"Fetching details for {len(batch)} IDs")
        docs = efetch_details(batch)
        all_docs.extend(docs)

    print(f"Parsed {len(all_docs)} documents")

    with db_connect() as conn:
        upsert_documents(conn, all_docs)
    print(f"Upserted {len(all_docs)} documents into scichat_papers")
    return 0

#run("antibody drug conjugate", 30000)
run("antibody drug conjugates", 30000)

