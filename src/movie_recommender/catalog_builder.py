"""Catalog expansion and TF-IDF similarity artifact builder for Hollywood, Bollywood & Punjabi films."""

from __future__ import annotations

import json
import pickle
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import clean_data, load_raw_data

HEADERS = {"User-Agent": "MatineeFilmCatalog/1.0 (https://localhost; local-dev)"}

BOLLYWOOD_CLASSICS_AND_HITS = [
    "3 Idiots",
    "Zindagi Na Milegi Dobara",
    "Andhadhun",
    "Dangal (2016 film)",
    "Sholay",
    "Dilwale Dulhania Le Jayenge",
    "Lagaan",
    "Taare Zameen Par",
    "Queen (2013 film)",
    "Gangs of Wasseypur",
    "Swades",
    "Chak De! India",
    "PK (film)",
    "Bajrangi Bhaijaan",
    "Drishyam (2015 film)",
    "Tumbbad",
    "12th Fail",
    "Pathaan (film)",
    "Jawan (film)",
    "Animal (2023 Indian film)",
    "Stree (2018 film)",
    "Masaan",
    "Barfi!",
    "Rockstar (2011 film)",
    "Rang De Basanti",
    "Dil Chahta Hai",
    "Kahaani",
    "Article 15 (film)",
    "Uri: The Surgical Strike",
    "Gully Boy",
    "Sardar Udham",
    "Munna Bhai M.B.B.S.",
    "Lage Raho Munna Bhai",
    "Hera Pheri (2000 film)",
    "Phir Hera Pheri",
    "Welcome (2007 film)",
    "Bhool Bhulaiyaa",
    "Kabir Singh",
    "Yeh Jawaani Hai Deewani",
    "Jab We Met",
    "Tamasha (2015 film)",
    "Haider (film)",
    "Omkara (2006 film)",
    "Maqbool",
    "Deewaar (1975 film)",
    "Anand (1971 film)",
    "Mughal-e-Azam",
    "Mother India",
    "Pyaasa",
    "Guide (1965 film)",
    "Amar Akbar Anthony",
    "Don (1978 film)",
    "Don (2006 Hindi film)",
    "Hum Aapke Hain Koun..!",
    "Kuch Kuch Hota Hai",
    "Kabhi Khushi Kabhie Gham",
    "Kal Ho Naa Ho",
    "Veer-Zaara",
    "Devdas (2002 Hindi film)",
    "Om Shanti Om",
    "My Name Is Khan",
    "Wake Up Sid",
    "Bhaag Milkha Bhaag",
    "Vicky Donor",
    "Piku",
    "Pink (2016 film)",
    "Raazi",
    "Badhaai Ho",
    "Super 30 (film)",
    "Chhichhore",
    "Shershaah",
    "Laapataa Ladies",
    "Kill (2023 film)",
    "A Wednesday!",
    "Special 26",
    "Baby (2015 Hindi film)",
    "Talvar (film)",
    "Udaan (2010 film)",
    "The Lunchbox",
    "Black (2005 film)",
    "Sarkar (2005 film)",
    "Company (film)",
    "Satya (1998 film)",
    "Sarfarosh",
    "Dil Se..",
    "Bombay (1995 film)",
    "Roja (film)",
    "Andaz Apna Apna",
    "Jo Jeeta Wohi Sikandar",
    "Baazigar",
    "Darr",
    "Kaho Naa... Pyaar Hai",
    "Koi... Mil Gaya",
    "Krrish",
    "Dhoom",
    "Dhoom 2",
    "Golmaal: Fun Unlimited",
    "Dhamaal",
    "Hungama (2003 film)",
    "Hulchul (2004 film)",
    "Chupke Chupke (1975 film)",
    "Gol Maal",
    "Jaane Bhi Do Yaaro",
    "Padosan",
    "Rock On!!",
    "Kai Po Che!",
    "Lootera",
    "Highway (2014 Hindi film)",
    "Udta Punjab",
    "Neerja",
    "Sanju",
    "Padmaavat",
    "Bajirao Mastani",
    "Goliyon Ki Raasleela Ram-Leela",
    "Tanu Weds Manu",
    "Tanu Weds Manu: Returns",
    "Raanjhanaa",
    "Aashiqui 2",
    "Ek Tha Tiger",
    "Tiger Zinda Hai",
    "Sultan (2016 film)",
    "War (2019 film)",
    "Kantara",
    "Drishyam 2 (2022 film)",
    "Bhediya",
    "Bhool Bhulaiyaa 2",
    "Gangubai Kathiawadi",
    "Rocky Aur Rani Kii Prem Kahaani",
    "Dunki (film)",
    "OMG: Oh My God!",
    "OMG 2",
    "Jolly LLB",
    "Jolly LLB 2",
    "Hindi Medium",
    "Bareilly Ki Barfi",
    "Stree 2",
    "Munjya (film)",
    "Bhagam Bhag",
    "Garam Masala (2005 film)",
    "Partner (2007 film)",
    "Singh Is Kinng",
    "Namastey London",
    "Hum Tum",
    "Salaam Namaste",
    "Bunty Aur Babli",
    "Chalte Chalte (2003 film)",
    "Main Hoon Na",
    "Rab Ne Bana Di Jodi",
    "Band Baaja Baaraat",
    "2 States (2014 film)",
    "Kapoor & Sons",
    "Dil Dhadakne Do",
    "Gully Boy",
    "Dear Zindagi",
    "Ae Dil Hai Mushkil",
    "Yeh Hai Bakrapur",
    "Newton (film)",
    "Aligarh (film)",
    "Shahid (film)",
    "Bala (2019 film)",
    "Dream Girl (2019 film)",
    "Chhalaang",
    "Ludo (film)",
    "Monica, O My Darling",
    "bulbbul",
    "Qala (film)",
]

PUNJABI_CLASSICS_AND_HITS = [
    "Carry On Jatta",
    "Carry On Jatta 2",
    "Carry On Jatta 3",
    "Angrej",
    "Qismat",
    "Qismat 2",
    "Chal Mera Putt",
    "Chal Mera Putt 2",
    "Chal Mera Putt 3",
    "Jatt & Juliet",
    "Jatt & Juliet 2",
    "Jatt & Juliet 3",
    "Ardaas (film)",
    "Ardaas Karaan (film)",
    "Punjab 1984",
    "Bambukat",
    "Sufna",
    "Nikka Zaildar",
    "Nikka Zaildar 2",
    "Nikka Zaildar 3",
    "Manje Bistre",
    "Manje Bistre 2",
    "Rabb Da Radio",
    "Rabb Da Radio 2",
    "Sardar Ji",
    "Sardar Ji 2",
    "Goreyan Nu Daffa Karo",
    "Love Punjab",
    "Channa Mereya (film)",
    "Shadaa",
    "Honsla Rakh",
    "Mastaney",
    "Kali Jotta",
    "Warning (2021 film)",
    "Warning 2 (2024 film)",
    "Jatt James Bond",
    "Sajjan Singh Rangroot",
    "Lahoriye",
    "Vekh Baraatan Challiyan",
    "Golak Bugni Bank Te Batua",
    "Muklawa",
    "Guddiyan Patole",
    "Daaka (2019 film)",
    "Saunkan Saunkne",
    "Babe Bhangra Paunde Ne",
    "Chhalle Mundiyan",
    "Godday Godday Chaa",
    "Jee Ve Sohneya Jee",
    "Jatt Nuu Chudail Takri",
    "Shayar (film)",
    "Chann Pardesi",
    "Marhi Da Deeva (film)",
    "Shaheed-e-Mohabbat Boota Singh",
    "Jee Aayan Nu",
    "Asa Nu Maan Watna Da",
    "Hashar (2008 film)",
    "Mel Karade Rabba",
    "Jihne Mera Dil Luteya",
    "Taur Mittran Di",
    "Disco Singh",
    "Shareek",
    "Shareek 2",
    "Dakuaan Da Munda",
    "Dakuaan Da Munda 2",
    "Harjeeta",
    "Subedar Joginder Singh (film)",
    "Aaja Mexico Challiye",
    "Maurh",
    "Oye Makhna",
    "Honeymoon (2022 film)",
    "Puaada",
    "Lekh (film)",
    "Galwakdi",
    "Afsar (2018 film)",
    "Mar Gaye Oye Loko",
    "Mr & Mrs 420",
    "Mr & Mrs 420 Returns",
    "Laung Laachi",
    "Laung Laachi 2",
    "Surkhi Bindi",
    "Kala Shah Kala",
    "Jinde Meriye",
    "Ik Sandhu Hunda Si",
    "Jhalle",
    "Punj Khaab",
    "Teeja Punjab",
    "Moosa Jatt",
    "Yaar Anmulle",
    "Yaar Anmulle Returns",
    "Yaar Mera Titliaan Warga",
    "Chhalla Mud Ke Nahi Aaya",
    "Kokka (film)",
    "Mitran Da Naa Chalda",
    "Annhi Dea Mazaak Ae",
    "Nigah Marda Ayi Ve",
    "Es Jahano Door Kitte Chal Jindiye",
    "Tufang",
    "Gaddi Jaandi Ae Chhalaangaan Maardi",
    "Jodi (2023 film)",
    "Parahuna",
    "Ashke",
    "Bhajjo Veero Ve",
    "Kaka Ji",
    "High End Yaariyaan",
    "Uda Aida",
    "Chaar Sahibzaade",
    "Chaar Sahibzaade: Rise of Banda Singh Bahadur",
    "Nanak Shah Fakir",
    "Naughty Jatts",
    "Jatt Boys Putt Jattan De",
    "Romeo Ranjha",
    "Singh vs Kaur",
    "Tu Mera 22 Main Tera 22",
    "Lucky Di Unlucky Story",
    "Daddy Cool Munde Fool",
    "Best of Luck (2013 film)",
    "Mundeyan Ton Bachke Rahin",
    "Oh Yaara Ainvayi Ainvayi Lut Gaya",
    "Hero Naam Yaad Rakhi",
    "Sadda Haq (film)",
    "Channo Kamli Yaar Di",
    "Arsho",
    "Ambarsariya",
    "Kaptaan (film)",
    "Super Singh",
    "Thug Life (2017 film)",
    "Saab Bahadar",
    "Vadhayiyaan Ji Vadhayiyaan",
    "Qissa Panjab",
    "Chauthi Koot",
    "Anhe Ghore Da Daan",
    "Nabar",
    "Eh Janam Tumhare Lekhe",
    "Rupinder Gandhi the Gangster..?",
    "Rupinder Gandhi 2: The Robinhood",
    "Needhi Singh",
    "Toofan Singh",
    "Kirdar-E-Sardar",
    "Sargi",
    "Laavan Phere",
    "Subedar Joginder Singh",
    "Daana Paani",
    "Aate Di Chidi",
    "Marriage Palace",
    "Yaar Belly",
    "Banjara (2018 film)",
    "Rangeelay",
    "Jatt Airways",
    "Pinky Moge Wali",
    "Pure Punjabi",
    "Mirza: The Untold Story",
    "Dharti (2011 film)",
    "Jihne Mera Dil Luteya",
    "Munde U.K. De",
    "Tera Mera Ki Rishta",
    "Dil Apna Punjabi",
    "Mannat (2006 film)",
    "Waris Shah: Ishq Daa Waaris",
    "Des Hoyaa Pardes",
]

CANONICAL_GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def _fetch_json(url: str, timeout: int = 15) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _clean_wikitext(raw: str) -> str:
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", raw, flags=re.S | re.I)
    text = re.sub(r"<ref[^>]*/>", "", text, flags=re.I)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    text = re.sub(
        r"\{\{(?:Plainlist|Unbulleted list|ubl|hlist|flatlist|Film date|Start date)\s*\|?",
        "",
        text,
        flags=re.I,
    )
    text = text.replace("{{", "").replace("}}", "").replace("*", ", ")
    text = re.sub(r"\s+", " ", text).strip(" ,|;")
    return text


def parse_display_title(raw_title: str) -> tuple[str, int | None]:
    """Convert 'Shawshank Redemption, The (1994)' -> ('The Shawshank Redemption', 1994)."""
    match = re.match(r"^(.*)\s+\((\d{4})\)\s*$", raw_title.strip())
    title = match.group(1).strip() if match else raw_title.strip()
    year = int(match.group(2)) if match else None
    for suffix in (", The", ", A", ", An"):
        if title.endswith(suffix):
            title = f"{suffix[2:]} {title[:-len(suffix)]}".strip()
            break
    return title, year


def _strip_wiki_disambiguation(wiki_title: str) -> str:
    return re.sub(
        r"\s*\((?:\d{4}\s+)?(?:Indian\s+|Hindi\s+|Punjabi\s+)?film\)\s*$",
        "",
        wiki_title,
        flags=re.I,
    ).strip()


def _extract_year(wikitext: str, extract: str, wiki_title: str) -> int | None:
    for source in (wiki_title, wikitext[:1500], extract[:300]):
        m = re.search(r"\b(19[4-9]\d|20[0-2]\d)\b", source)
        if m:
            return int(m.group(1))
    return None


def _extract_genres(categories: list[str], extract: str) -> list[str]:
    blob = (" ".join(categories) + " " + extract[:400]).lower()
    matched: list[str] = []
    aliases = {
        "Action": ["action", "martial arts", "masala"],
        "Adventure": ["adventure"],
        "Animation": ["animated", "animation"],
        "Children": ["children", "family"],
        "Comedy": ["comedy", "comic", "satire", "rom-com"],
        "Crime": ["crime", "gangster", "heist", "noir"],
        "Documentary": ["documentary"],
        "Drama": ["drama", "biographical", "biopic", "social"],
        "Fantasy": ["fantasy", "supernatural"],
        "Horror": ["horror", "ghost"],
        "Musical": ["musical"],
        "Mystery": ["mystery", "detective", "whodunit"],
        "Romance": ["romance", "romantic"],
        "Sci-Fi": ["science fiction", "sci-fi"],
        "Thriller": ["thriller", "suspense"],
        "War": ["war film", "military"],
        "Western": ["western"],
    }
    for genre, words in aliases.items():
        if any(w in blob for w in words):
            matched.append(genre)
    if not matched:
        matched = ["Drama"]
    return matched[:4]


def _extract_infobox_field(wikitext: str, field: str) -> str:
    block = re.search(
        rf"\|\s*{field}\s*=\s*(.*?)(?=\n\s*\||\n\}})",
        wikitext,
        re.S | re.I,
    )
    if not block:
        return ""
    lines = [_clean_wikitext(line) for line in block.group(1).splitlines()]
    items = [x for x in lines if x and not x.startswith("<!--")]
    if field == "starring":
        joined = ", ".join(items[:5])
    else:
        joined = " ".join(items[:2])
    return re.sub(r"\s*,\s*,+", ", ", joined).strip(" ,")[:180]


def _extract_film_list_titles(list_pages: list[str]) -> list[str]:
    films: list[str] = []
    for i in range(0, len(list_pages), 25):
        batch = list_pages[i : i + 25]
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=revisions"
            "&rvprop=content&format=json&titles=" + urllib.parse.quote("|".join(batch))
        )
        try:
            data = _fetch_json(url)
        except Exception:
            continue
        for page in data.get("query", {}).get("pages", {}).values():
            wt = page.get("revisions", [{}])[0].get("*", "")
            matches = re.findall(r"''\[\[([^|\]]+)(?:\|[^\]]+)?\]\]''", wt)
            for m in matches:
                clean_m = m.strip()
                if not clean_m.startswith(("Category:", "File:", "List of ", "Template:")):
                    films.append(clean_m)
        time.sleep(0.25)
    return list(dict.fromkeys(films))


def _batch_fetch_wikipedia_films(
    candidate_titles: list[str],
    language: str,
    industry: str,
    target_count: int,
    require_poster: bool = True,
) -> list[dict[str, Any]]:
    """Fetch verified film metadata in batches of 20 titles per Wikipedia request."""
    collected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    for i in range(0, len(candidate_titles), 20):
        if len(collected) >= target_count:
            break
        batch = candidate_titles[i : i + 20]
        url = (
            "https://en.wikipedia.org/w/api.php?action=query"
            "&prop=extracts|pageimages|categories|revisions"
            "&exintro=1&explaintext=1&exlimit=20&cllimit=max"
            "&rvprop=content&rvsection=0&pilicense=any&pithumbsize=500&redirects=1"
            "&format=json&titles=" + urllib.parse.quote("|".join(batch))
        )
        try:
            data = _fetch_json(url, timeout=18)
        except Exception:
            time.sleep(1.0)
            continue

        pages = data.get("query", {}).get("pages", {})
        # Preserve input order via normalized/redirect maps where possible
        for page in pages.values():
            if "missing" in page:
                continue
            wiki_title = str(page.get("title", "")).strip()
            extract = str(page.get("extract", "")).strip()
            poster_url = page.get("thumbnail", {}).get("source")
            categories = [c.get("title", "") for c in page.get("categories", [])]
            wikitext = page.get("revisions", [{}])[0].get("*", "")

            if require_poster and not poster_url:
                continue
            if len(extract) < 60:
                continue

            cat_blob = " ".join(categories).lower()
            is_film = (
                "infobox film" in wikitext.lower()
                or "films" in cat_blob
                or " film" in extract[:200].lower()
            )
            if not is_film:
                continue

            # Ensure language alignment when harvesting generic annual lists
            if language == "pa" and "punjabi" not in (cat_blob + " " + extract[:250]).lower():
                continue
            if language == "hi" and "hindi" not in (cat_blob + " " + extract[:250]).lower():
                continue

            display_title = _strip_wiki_disambiguation(wiki_title)
            year = _extract_year(wikitext, extract, wiki_title)
            if year is None:
                continue

            dedup_key = (display_title.lower(), year)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            genres = _extract_genres(categories, extract)
            director = _extract_infobox_field(wikitext, "director")
            cast = _extract_infobox_field(wikitext, "starring")
            runtime = _extract_infobox_field(wikitext, "runtime")

            collected.append(
                {
                    "display_title": display_title,
                    "title": f"{display_title} ({year})",
                    "year": year,
                    "genres": "|".join(genres),
                    "language": language,
                    "industry": industry,
                    "overview": extract[:650],
                    "director": director,
                    "cast": cast,
                    "runtime": runtime,
                    "rating": np.nan,
                    "rating_count": 0,
                    "poster_url": poster_url,
                }
            )
            if len(collected) >= target_count:
                break

        time.sleep(0.25)

    return collected


def _enrich_existing_hollywood(
    movies_df: pd.DataFrame,
    ratings_df: pd.DataFrame,
    max_enrich: int = 240,
) -> pd.DataFrame:
    """Enrich top existing Hollywood movies with Wikipedia posters, synopses, and credits."""
    stats = (
        ratings_df.groupby("movieId")["rating"]
        .agg(rating="mean", rating_count="count")
        .reset_index()
    )
    merged = movies_df.merge(stats, on="movieId", how="left")
    merged["rating"] = merged["rating"].round(1)
    merged["rating_count"] = merged["rating_count"].fillna(0).astype(int)

    parsed = merged["title"].apply(parse_display_title)
    merged["display_title"] = [p[0] for p in parsed]
    merged["year"] = [p[1] if p[1] is not None else 2000 for p in parsed]
    merged["language"] = "und"
    merged["industry"] = "Global"
    merged["overview"] = ""
    merged["director"] = ""
    merged["cast"] = ""
    merged["runtime"] = ""
    merged["poster_url"] = ""

    # Enrich the top max_enrich most-rated existing films
    top_indices = (
        merged.sort_values(["rating_count", "rating"], ascending=[False, False])
        .head(max_enrich)
        .index.tolist()
    )
    top_titles = merged.loc[top_indices, "display_title"].tolist()

    # Batch-fetch by title
    title_to_meta: dict[str, dict[str, str]] = {}
    for i in range(0, len(top_titles), 20):
        batch = top_titles[i : i + 20]
        url = (
            "https://en.wikipedia.org/w/api.php?action=query"
            "&prop=extracts|pageimages|revisions"
            "&exintro=1&explaintext=1&exlimit=20"
            "&rvprop=content&rvsection=0&pilicense=any&pithumbsize=500&redirects=1"
            "&format=json&titles=" + urllib.parse.quote("|".join(batch))
        )
        try:
            data = _fetch_json(url, timeout=18)
        except Exception:
            time.sleep(0.8)
            continue

        redirects = {
            r["from"]: r["to"] for r in data.get("query", {}).get("redirects", [])
        }
        normalized = {
            n["from"]: n["to"] for n in data.get("query", {}).get("normalized", [])
        }
        pages_by_title = {
            p.get("title", ""): p
            for p in data.get("query", {}).get("pages", {}).values()
            if "missing" not in p
        }

        for orig in batch:
            t1 = normalized.get(orig, orig)
            t2 = redirects.get(t1, t1)
            page = pages_by_title.get(t2)
            if not page:
                continue
            extract = str(page.get("extract", "")).strip()
            thumb = page.get("thumbnail", {}).get("source", "")
            wikitext = page.get("revisions", [{}])[0].get("*", "")
            if not thumb or ("film" not in extract[:200].lower() and "infobox film" not in wikitext.lower()):
                continue
            title_to_meta[orig] = {
                "overview": extract[:650],
                "poster_url": thumb,
                "director": _extract_infobox_field(wikitext, "director"),
                "cast": _extract_infobox_field(wikitext, "starring"),
                "runtime": _extract_infobox_field(wikitext, "runtime"),
            }
        time.sleep(0.25)

    for idx in top_indices:
        dt = merged.at[idx, "display_title"]
        meta = title_to_meta.get(dt)
        if meta:
            for col, val in meta.items():
                merged.at[idx, col] = val
        if not merged.at[idx, "overview"]:
            g_str = str(merged.at[idx, "genres"]).replace("|", ", ")
            merged.at[idx, "overview"] = (
                f"{dt} ({merged.at[idx, 'year']}) is a {g_str} film."
            )

    return merged


def build_feature_tags(df: pd.DataFrame) -> pd.Series:
    """Create rich content-tag strings combining overview, genres, cast, director, and language/industry."""
    lang_label = df["language"].map(
        {
            "hi": "Hindi Bollywood Indian Cinema",
            "pa": "Punjabi Pollywood Cinema",
            "en": "English Hollywood Cinema",
        }
    ).fillna("Cinema")

    genres_clean = df["genres"].fillna("").str.replace("|", " ", regex=False)
    overview_clean = df["overview"].fillna("")
    cast_clean = df["cast"].fillna("")
    director_clean = df["director"].fillna("")
    industry_clean = df["industry"].fillna("")

    # Emphasize language/industry & genres alongside overview, cast, and director
    # so Bollywood and Punjabi queries strongly favor culturally aligned films.
    return (
        overview_clean
        + " "
        + genres_clean
        + " "
        + genres_clean
        + " "
        + cast_clean
        + " "
        + director_clean
        + (" " + lang_label) * 2
        + (" " + industry_clean) * 3
    ).str.strip()


def _save_discovery_artifacts(full_catalog: pd.DataFrame, data_path: Path) -> Path:
    """Build and persist sparse TF-IDF artifacts for the complete discovery catalog."""
    # Audience scores must come from recorded interactions, never synthetic metadata.
    ratings = pd.read_csv(data_path / "ratings.csv")
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    full_catalog["rating"] = full_catalog["movieId"].map(stats["mean"]).round(1)
    full_catalog["rating_count"] = full_catalog["movieId"].map(stats["count"]).fillna(0).astype(int)
    full_catalog["tags"] = build_feature_tags(full_catalog)
    full_catalog.to_csv(data_path / "movies_catalog.csv", index=False)

    discovery_df = full_catalog.copy().reset_index(drop=True)
    discovery_df["tags"] = build_feature_tags(discovery_df)

    vectorizer = TfidfVectorizer(
        max_features=8000,
        stop_words="english",
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(discovery_df["tags"])

    artifacts_path = data_path / "similarity_artifacts.pkl"
    with artifacts_path.open("wb") as f:
        pickle.dump(
            {
                "movie_ids": discovery_df["movieId"].to_numpy(dtype=int),
                "vectorizer": vectorizer,
                "tfidf_matrix": tfidf_matrix,
            },
            f,
        )
    return artifacts_path


def expand_and_build_artifacts(
    data_dir: Path | str,
    target_bollywood: int = 280,
    target_punjabi: int = 175,
) -> tuple[pd.DataFrame, Path]:
    """Expand movies.csv with Bollywood & Punjabi films and regenerate TF-IDF similarity artifacts."""
    data_path = Path(data_dir)
    catalog_csv_path = data_path / "movies_catalog.csv"

    if catalog_csv_path.exists():
        existing_cat = pd.read_csv(catalog_csv_path)
        has_hi = (existing_cat["industry"] == "Bollywood").sum() >= target_bollywood
        has_pa = (existing_cat["industry"] == "Punjabi").sum() >= target_punjabi
        if has_hi and has_pa:
            # Enrich any popular Hollywood movies that don't yet have poster URLs
            raw_movies, raw_ratings = load_raw_data(data_path)
            movies_clean, ratings_clean = clean_data(raw_movies, raw_ratings)
            hollywood_missing = existing_cat[
                (existing_cat["industry"].isin(["Hollywood", "Global"]))
                & (existing_cat["poster_url"].fillna("") == "")
                & (existing_cat["rating_count"] > 50)
            ]
            if not hollywood_missing.empty:
                enriched_subset = _enrich_existing_hollywood(
                    movies_clean[movies_clean["movieId"].isin(hollywood_missing["movieId"])],
                    ratings_clean,
                    max_enrich=len(hollywood_missing),
                ).set_index("movieId")
                for col in ("overview", "director", "cast", "runtime", "poster_url"):
                    mask = existing_cat["movieId"].isin(enriched_subset.index)
                    existing_cat.loc[mask, col] = (
                        existing_cat.loc[mask, "movieId"]
                        .map(enriched_subset[col])
                        .fillna(existing_cat.loc[mask, col])
                    )
            artifacts_path = _save_discovery_artifacts(existing_cat, data_path)
            return existing_cat, artifacts_path

    raw_movies, raw_ratings = load_raw_data(data_path)
    movies_clean, ratings_clean = clean_data(raw_movies, raw_ratings)

    base_enriched = _enrich_existing_hollywood(movies_clean, ratings_clean, max_enrich=450)
    existing_keys = {
        (str(r.display_title).lower(), int(r.year))
        for r in base_enriched.itertuples(index=False)
    }

    # 1. Harvest Bollywood (hi)
    print("Harvesting Bollywood (hi) candidates from Wikipedia...")
    hi_list_titles = _extract_film_list_titles(
        [f"List of Hindi films of {y}" for y in range(2000, 2026)]
    )
    hi_candidates = list(dict.fromkeys([*BOLLYWOOD_CLASSICS_AND_HITS, *hi_list_titles]))
    hi_films = _batch_fetch_wikipedia_films(
        hi_candidates,
        language="hi",
        industry="Bollywood",
        target_count=target_bollywood + 30,
        require_poster=True,
    )

    # 2. Harvest Punjabi (pa)
    print("Harvesting Punjabi (pa) candidates from Wikipedia...")
    pa_list_titles = _extract_film_list_titles(
        [f"List of Punjabi films of {y}" for y in range(2008, 2026)]
    )
    pa_candidates = list(dict.fromkeys([*PUNJABI_CLASSICS_AND_HITS, *pa_list_titles]))
    pa_films = _batch_fetch_wikipedia_films(
        pa_candidates,
        language="pa",
        industry="Punjabi",
        target_count=target_punjabi + 30,
        require_poster=True,
    )

    # Deduplicate against existing movies and assign sequential movieId
    next_id = int(base_enriched["movieId"].max()) + 1
    new_rows: list[dict[str, Any]] = []
    for film in [*hi_films[:target_bollywood], *pa_films[:target_punjabi]]:
        key = (film["display_title"].lower(), int(film["year"]))
        if key in existing_keys:
            mask = (base_enriched["display_title"].str.lower() == key[0]) & (
                base_enriched["year"] == key[1]
            )
            if mask.any():
                idx = base_enriched[mask].index[0]
                for col in ("language", "industry", "overview", "director", "cast", "runtime", "poster_url"):
                    if film.get(col):
                        base_enriched.at[idx, col] = film[col]
            continue

        existing_keys.add(key)
        film_copy = dict(film)
        film_copy["movieId"] = next_id
        next_id += 1
        new_rows.append(film_copy)

    new_df = pd.DataFrame(new_rows)
    if not new_df.empty:
        merged_movies_csv = pd.concat(
            [
                movies_clean[["movieId", "title", "genres"]],
                new_df[["movieId", "title", "genres"]],
            ],
            ignore_index=True,
        ).drop_duplicates(subset=["movieId"])
        merged_movies_csv.to_csv(data_path / "movies.csv", index=False)

    full_catalog = pd.concat([base_enriched, new_df], ignore_index=True)
    artifacts_path = _save_discovery_artifacts(full_catalog, data_path)

    print(
        f"Catalog ready -> Hollywood={len(full_catalog[full_catalog['industry']=='Hollywood'])}, "
        f"Bollywood={len(full_catalog[full_catalog['industry']=='Bollywood'])}, "
        f"Punjabi={len(full_catalog[full_catalog['industry']=='Punjabi'])}"
    )
    return full_catalog, artifacts_path
