"""
Reads your Seek job-alert emails from Gmail, compares each job to your cover
letters using a local Ollama model, and writes a ranked list of suitable jobs.

Setup:
    pip install pypdf ollama python-docx beautifulsoup4
    ollama pull qwen2.5:7b
    ollama pull nomic-embed-text
    mkdir cover_letters          # put your .pdf / .docx / .txt / .md letters here

Gmail access (IMAP, read-only, nothing is marked as read or changed):
    1. Turn on 2-Step Verification for your Google account.
    2. Create an app password at https://myaccount.google.com/apppasswords
    3. export GMAIL_ADDRESS=you@gmail.com
       export GMAIL_APP_PASSWORD="abcd abcd abcd abcd"

Run:
    python seek_email_agent.py                 # last 14 days, new jobs only
    python seek_email_agent.py --days 30 --all
    python seek_email_agent.py --folder "[Gmail]/All Mail"
    python seek_email_agent.py --dump-email    # saves one email as debug_email.html

Outputs: jobs_report.md and jobs.csv. Edit profile.json to steer the matching.
"""
import argparse
import csv
import email
import hashlib
import imaplib
import json
import math
import os
import re
import sys
from datetime import date, timedelta
from email import policy
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import unquote

import ollama
from bs4 import BeautifulSoup
from pypdf import PdfReader

LETTERS_DIR = Path("cover_letters")
PROFILE_FILE = Path("profile.json")
SEEN_FILE = Path("seek_seen.json")
REPORT_MD = Path("jobs_report.md")
REPORT_CSV = Path("jobs.csv")

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
SHORTLIST = 30  # jobs sent to the LLM for detailed scoring

JOB_ID_RE = re.compile(r"seek\.com\.au/job/(\d+)")
GENERIC_LINK_TEXT = {
    "view job", "view", "apply", "apply now", "see job", "more details",
    "view all jobs", "see more", "view more jobs",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ---------- Cover letters and profile ----------
def read_letters() -> list[str]:
    texts = []
    for path in sorted(LETTERS_DIR.rglob("*")):
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
            elif suffix in {".txt", ".md"}:
                text = path.read_text(errors="ignore")
            elif suffix == ".docx":
                from docx import Document
                text = "\n".join(p.text for p in Document(path).paragraphs)
            else:
                continue
        except Exception as e:
            print(f"skip {path.name}: {e}")
            continue
        if text.strip():
            texts.append(text.strip())
    return texts


def chat_json(prompt: str) -> dict:
    try:
        r = ollama.chat(
            model=LLM_MODEL,
            format="json",
            options={"temperature": 0.1, "num_ctx": 8192},
            messages=[{"role": "user", "content": prompt}],
        )
        return json.loads(r["message"]["content"])
    except Exception as e:
        print(f"  (model error: {e})")
        return {}


def build_profile() -> dict:
    letters = read_letters()
    if not letters:
        sys.exit(f"No cover letters found in ./{LETTERS_DIR}/ (pdf, docx, txt or md).")
    print(f"Read {len(letters)} cover letter(s). Building profile...")

    joined = "\n\n---\n\n".join(t[:2500] for t in letters[:6])
    prompt = f"""Below are cover letters written by one job seeker. Build a profile of
this person using ONLY what the letters say. Do not invent qualifications.

{joined}

Respond with JSON only, in this shape:
{{
  "job_titles": ["up to 6 realistic job titles they would apply for, most relevant first"],
  "skills": ["up to 15 key skills, tools and domains"],
  "seniority": "e.g. graduate, mid-level, senior, lead",
  "industries": ["industries they have worked in or target"],
  "summary": "three sentences describing who they are and what they want"
}}"""
    profile = chat_json(prompt)
    if not profile.get("job_titles"):
        sys.exit("Couldn't build a profile. Try a larger model, or write profile.json by hand.")
    profile["letters_excerpt"] = "\n".join(t[:1200] for t in letters[:3])
    PROFILE_FILE.write_text(json.dumps(profile, indent=2))
    print(f"Saved {PROFILE_FILE} (edit it to refine the matching).")
    return profile


def load_profile(rebuild: bool) -> dict:
    if PROFILE_FILE.exists() and not rebuild:
        return json.loads(PROFILE_FILE.read_text())
    return build_profile()


# ---------- Gmail (IMAP, read-only) ----------
def imap_date(d: date) -> str:
    return f"{d.day:02d}-{MONTHS[d.month - 1]}-{d.year}"


def fetch_emails(days: int, folder: str, sender: str) -> list[dict]:
    user, password = os.getenv("GMAIL_ADDRESS"), os.getenv("GMAIL_APP_PASSWORD")
    if not user or not password:
        sys.exit("Set GMAIL_ADDRESS and GMAIL_APP_PASSWORD (see the instructions at the top of this file).")

    imap = imaplib.IMAP4_SSL("imap.gmail.com")
    try:
        imap.login(user, password.replace(" ", ""))
    except imaplib.IMAP4.error as e:
        sys.exit(f"Gmail login failed: {e}\nCheck the app password and that 2-Step Verification is on.")

    status, _ = imap.select(f'"{folder}"', readonly=True)
    if status != "OK":
        sys.exit(f"Couldn't open folder '{folder}'.")

    since = imap_date(date.today() - timedelta(days=days))
    status, data = imap.search(None, "SINCE", since, "FROM", f'"{sender}"')
    ids = data[0].split() if status == "OK" and data and data[0] else []
    print(f"Found {len(ids)} email(s) from '{sender}' in the last {days} days.")

    emails = []
    for num in ids:
        status, msg_data = imap.fetch(num, "(BODY.PEEK[])")  # PEEK: doesn't mark as read
        if status != "OK" or not msg_data or not msg_data[0]:
            continue
        msg = email.message_from_bytes(msg_data[0][1], policy=policy.default)
        body = msg.get_body(preferencelist=("html",))
        if body is None:
            continue
        try:
            received = parsedate_to_datetime(msg["Date"]).date().isoformat()
        except Exception:
            received = ""
        emails.append({
            "subject": str(msg["Subject"] or ""),
            "received": received,
            "html": body.get_content(),
        })
    imap.logout()
    return emails


# ---------- Parsing jobs out of the emails ----------
def real_job_id(href: str) -> str | None:
    """Find a Seek job id in a link, including inside tracking-redirect URLs."""
    u = href
    for _ in range(3):
        m = JOB_ID_RE.search(u)
        if m:
            return m.group(1)
        u = unquote(u)
    return None


def pick_title(links) -> str:
    texts = [a.get_text(" ", strip=True) for a in links]
    good = [t for t in texts if 4 <= len(t) <= 100 and t.lower() not in GENERIC_LINK_TEXT]
    if good:
        return max(good, key=len)
    longest = max(texts, key=len, default="")
    return longest[:100] or "Untitled job"


def parse_jobs_by_link(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    by_id: dict[str, list] = {}
    for a in soup.find_all("a", href=True):
        jid = real_job_id(a["href"])
        if jid:
            by_id.setdefault(jid, []).append(a)

    jobs = []
    for jid, links in by_id.items():
        # climb to the smallest container that holds this job's links but no other job's
        block = node = links[0]
        while node.parent is not None and node.parent.name not in ("body", "html", "[document]"):
            parent = node.parent
            ids = {real_job_id(a["href"]) for a in parent.find_all("a", href=True)} - {None}
            if ids - {jid}:
                break
            block = node = parent
        jobs.append({
            "id": jid,
            "title": pick_title(links),
            "details": block.get_text(" | ", strip=True)[:800],
            "url": f"https://www.seek.com.au/job/{jid}",
        })
    return jobs


def parse_jobs_with_llm(html: str) -> list[dict]:
    """Fallback for emails whose links are opaque tracking URLs."""
    soup = BeautifulSoup(html, "html.parser")
    hrefs = []
    for a in soup.find_all("a", href=True):
        text = a.get_text(" ", strip=True)
        if len(text) >= 4 and a["href"].startswith("http"):
            hrefs.append(a["href"])
            a.replace_with(f" [[{len(hrefs) - 1}]] {text} ")
    text = soup.get_text("\n", strip=True)[:6000]

    r = chat_json(f"""This is a job-alert email. List every job it advertises. Ignore anything else
(ads, footers, unsubscribe links). Each job title is preceded by a marker like [[3]].

{text}

Respond with JSON only:
{{"jobs": [{{"title": "", "company": "", "location": "", "salary": "", "summary": "", "link": <the number from the marker>}}]}}""")

    jobs = []
    for j in r.get("jobs", []):
        title = str(j.get("title", "")).strip()
        if not title:
            continue
        try:
            url = hrefs[int(j.get("link"))]
        except (TypeError, ValueError, IndexError):
            url = ""
        details = " | ".join(
            str(j.get(k, "")) for k in ("company", "location", "salary", "summary") if j.get(k)
        )
        jid = hashlib.sha1(f"{title}|{j.get('company', '')}".lower().encode()).hexdigest()[:12]
        jobs.append({"id": jid, "title": title, "details": details, "url": url})
    return jobs


def extract_jobs(emails: list[dict]) -> list[dict]:
    jobs: dict[str, dict] = {}

    def add(found: list[dict], em: dict):
        for j in found:
            if j["id"] not in jobs:
                jobs[j["id"]] = {**j, "alert": em["subject"], "received": em["received"]}

    for em in emails:
        add(parse_jobs_by_link(em["html"]), em)

    if not jobs and emails:
        print("No Seek job links recognised; falling back to LLM extraction (slower, less exact)...")
        for em in emails:
            add(parse_jobs_with_llm(em["html"]), em)
    return list(jobs.values())


# ---------- Ranking ----------
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def embed(texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 32):
        out += ollama.embed(model=EMBED_MODEL, input=texts[i:i + 32])["embeddings"]
    return out


def shortlist(profile: dict, jobs: list[dict]) -> list[dict]:
    if len(jobs) <= SHORTLIST:
        return jobs
    profile_text = (
        f"{profile.get('summary', '')} Titles: {', '.join(profile['job_titles'])}. "
        f"Skills: {', '.join(profile.get('skills', []))}. {profile.get('letters_excerpt', '')}"
    )
    vecs = embed([profile_text] + [f"{j['title']}. {j['details']}" for j in jobs])
    for j, v in zip(jobs, vecs[1:]):
        j["_sim"] = cosine(vecs[0], v)
    return sorted(jobs, key=lambda j: j["_sim"], reverse=True)[:SHORTLIST]


def score_job(profile: dict, j: dict) -> dict:
    prompt = f"""You are screening jobs for a candidate. Use only the information given.

CANDIDATE
Summary: {profile.get('summary', '')}
Target titles: {', '.join(profile['job_titles'])}
Skills: {', '.join(profile.get('skills', []))}
Seniority: {profile.get('seniority', '')}

JOB (text taken from a job-alert email, so details may be brief)
Title: {j['title']}
Details: {j['details']}

Rate how well this job fits the candidate from 0 to 100:
90-100 near-perfect match on role, skills and seniority
70-89 strong match with minor gaps
50-69 partial match
below 50 poor match

Respond with JSON only: {{"score": <integer>, "reason": "<one sentence>", "gaps": "<main missing requirement, or empty>"}}"""
    r = chat_json(prompt)
    try:
        score = max(0, min(100, int(float(r.get("score", 0)))))
    except (TypeError, ValueError):
        score = 0
    return {"score": score, "reason": r.get("reason", ""), "gaps": r.get("gaps", "")}


# ---------- Output ----------
def write_reports(rows: list[dict]):
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"# Seek job matches - {date.today().isoformat()}", ""]
    for r in rows:
        lines += [f"## {r['score']}/100 - {r['title']}", ""]
        lines.append(r["reason"])
        if r["gaps"]:
            lines.append(f"\n*Possible gap:* {r['gaps']}")
        lines.append(f"\n> {r['details'][:300]}")
        lines.append(f"\nFrom alert: {r['alert']} ({r['received']})")
        if r["url"]:
            lines.append(f"\n[View listing]({r['url']})")
        lines.append("")
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14, help="how far back to read emails")
    ap.add_argument("--folder", default="INBOX", help='e.g. "[Gmail]/All Mail" or a label name')
    ap.add_argument("--sender", default="seek.com.au", help="sender text to match")
    ap.add_argument("--all", action="store_true", help="include jobs seen in earlier runs")
    ap.add_argument("--rebuild-profile", action="store_true")
    ap.add_argument("--dump-email", action="store_true", help="save the first email as debug_email.html")
    args = ap.parse_args()

    profile = load_profile(args.rebuild_profile)

    emails = fetch_emails(args.days, args.folder, args.sender)
    if not emails:
        sys.exit("No matching emails. Check --sender, --folder (try \"[Gmail]/All Mail\") and --days.")
    if args.dump_email:
        Path("debug_email.html").write_text(emails[0]["html"], encoding="utf-8")
        print("Saved debug_email.html")

    jobs = extract_jobs(emails)
    print(f"Extracted {len(jobs)} unique job(s) from {len(emails)} email(s).")

    seen = set(json.loads(SEEN_FILE.read_text())) if SEEN_FILE.exists() else set()
    if not args.all:
        jobs = [j for j in jobs if j["id"] not in seen]
    if not jobs:
        sys.exit("No new jobs. Use --all to include ones you've already seen.")

    top = shortlist(profile, jobs)
    rows = []
    for n, j in enumerate(top, start=1):
        print(f"  scoring {n}/{len(top)}: {j['title'][:60]}")
        s = score_job(profile, j)
        rows.append({
            "score": s["score"],
            "title": j["title"],
            "details": j["details"],
            "url": j["url"],
            "alert": j["alert"],
            "received": j["received"],
            "reason": s["reason"],
            "gaps": s["gaps"],
        })
    rows.sort(key=lambda r: r["score"], reverse=True)

    write_reports(rows)
    SEEN_FILE.write_text(json.dumps(sorted(seen | {j["id"] for j in top})))

    print("\nTop matches:")
    for r in rows[:10]:
        print(f"  {r['score']:>3}  {r['title']}")
    print(f"\nFull results: {REPORT_MD} and {REPORT_CSV}")


if __name__ == "__main__":
    main()