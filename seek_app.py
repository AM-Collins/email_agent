"""
Streamlit front end for seek_email_agent.py.

Run (from the same folder as seek_email_agent.py):
    python -m pip install -U streamlit
    streamlit run seek_app.py
"""
import csv
import io
import json
import os
from datetime import date
from pathlib import Path

import ollama
import streamlit as st

import seek_email_agent as agent

RESULTS_FILE = Path("last_results.json")

st.set_page_config(page_title="Seek Job Matches", page_icon="💼", layout="wide")
st.title("💼 Seek job matches")


# ---------- helpers ----------
def installed_models() -> list[str]:
    try:
        return [m.model for m in ollama.list().models]
    except Exception:
        return []


def load_rows() -> list[dict]:
    if RESULTS_FILE.exists():
        try:
            return json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_rows(rows: list[dict]):
    RESULTS_FILE.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def load_profile() -> dict | None:
    if agent.PROFILE_FILE.exists():
        try:
            return json.loads(agent.PROFILE_FILE.read_text())
        except Exception:
            return None
    return None


def badge(score: int) -> str:
    return "🟢" if score >= 75 else "🟡" if score >= 50 else "🔴"


def rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    fields = ["score", "title", "url", "reason", "gaps", "details", "alert", "received", "found"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


if "rows" not in st.session_state:
    st.session_state.rows = load_rows()

# ---------- sidebar ----------
with st.sidebar:
    st.header("Gmail")
    gmail = st.text_input("Gmail address", value=os.getenv("GMAIL_ADDRESS", ""))
    gmail_pw = st.text_input(
        "App password", value=os.getenv("GMAIL_APP_PASSWORD", ""), type="password",
        help="Create one at myaccount.google.com/apppasswords. Kept in memory only, never saved.",
    )
    days = st.slider("Days of emails to read", 1, 60, 14)
    folder = st.text_input("Gmail folder", "INBOX", help='e.g. "[Gmail]/All Mail" or a label name')
    sender = st.text_input("Sender contains", "seek.com.au")
    include_seen = st.checkbox("Re-score jobs I've already seen", value=False)

    st.header("Model")
    models = [m for m in installed_models() if "embed" not in m]
    if models:
        default = next((i for i, m in enumerate(models) if m.startswith(agent.LLM_MODEL.split(":")[0])), 0)
        model = st.selectbox("Ollama model", models, index=default)
    else:
        model = st.text_input("Ollama model", agent.LLM_MODEL)
        st.warning("Couldn't list Ollama models. Is Ollama running?")
    shortlist_n = st.slider("Max jobs to score", 5, 60, 30, help="More jobs = slower run")

agent.LLM_MODEL = model
agent.SHORTLIST = shortlist_n

tab_matches, tab_profile = st.tabs(["Matches", "Profile & cover letters"])

# ---------- profile tab ----------
with tab_profile:
    st.subheader("Cover letters")
    agent.LETTERS_DIR.mkdir(exist_ok=True)
    uploads = st.file_uploader(
        "Add cover letters", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True
    )
    if uploads and st.button("Save uploaded letters"):
        for f in uploads:
            (agent.LETTERS_DIR / Path(f.name).name).write_bytes(f.getvalue())
        st.success(f"Saved {len(uploads)} file(s) to ./{agent.LETTERS_DIR}/")

    existing = [p.name for p in agent.LETTERS_DIR.iterdir() if p.is_file()]
    st.caption(f"{len(existing)} file(s) in ./{agent.LETTERS_DIR}/" + (": " + ", ".join(existing) if existing else ""))

    if st.button("Build profile from cover letters", disabled=not existing):
        with st.spinner("Reading letters and building profile..."):
            try:
                agent.build_profile()
                st.success("Profile built.")
            except SystemExit as e:
                st.error(str(e.code))
            except Exception as e:
                st.error(f"Failed: {e}")

    profile = load_profile()
    st.subheader("Your profile")
    if not profile:
        st.info("No profile yet. Upload cover letters and click **Build profile**.")
    else:
        titles = st.text_area("Target job titles (one per line)", "\n".join(profile.get("job_titles", [])))
        skills = st.text_area("Skills (comma separated)", ", ".join(profile.get("skills", [])))
        seniority = st.text_input("Seniority", profile.get("seniority", ""))
        summary = st.text_area("Summary", profile.get("summary", ""))
        if st.button("Save profile changes"):
            profile["job_titles"] = [t.strip() for t in titles.splitlines() if t.strip()]
            profile["skills"] = [s.strip() for s in skills.split(",") if s.strip()]
            profile["seniority"] = seniority
            profile["summary"] = summary
            agent.PROFILE_FILE.write_text(json.dumps(profile, indent=2))
            st.success("Saved.")


# ---------- pipeline ----------
def run_pipeline(profile: dict):
    os.environ["GMAIL_ADDRESS"] = gmail
    os.environ["GMAIL_APP_PASSWORD"] = gmail_pw

    with st.status("Finding matches...", expanded=True) as status:
        st.write("Reading Seek emails from Gmail...")
        emails = agent.fetch_emails(days, folder, sender)
        if not emails:
            status.update(label="No matching emails found", state="error")
            st.warning("No emails matched. Check the sender, folder and days in the sidebar.")
            return

        st.write(f"Found {len(emails)} email(s). Extracting jobs...")
        jobs = agent.extract_jobs(emails)
        st.write(f"Extracted {len(jobs)} unique job(s).")

        seen = set(json.loads(agent.SEEN_FILE.read_text())) if agent.SEEN_FILE.exists() else set()
        if not include_seen:
            jobs = [j for j in jobs if j["id"] not in seen]
        if not jobs:
            status.update(label="No new jobs", state="complete")
            st.info("No new jobs since your last run. Tick 'Re-score jobs I've already seen' to include them.")
            return

        st.write("Shortlisting by similarity to your profile...")
        top = agent.shortlist(profile, jobs)

        st.write(f"Scoring {len(top)} job(s) with {model}...")
        bar = st.progress(0.0)
        new_rows = []
        for n, j in enumerate(top, start=1):
            s = agent.score_job(profile, j)
            new_rows.append({
                "id": j["id"],
                "score": s["score"],
                "title": j["title"],
                "details": j["details"],
                "url": j["url"],
                "alert": j["alert"],
                "received": j["received"],
                "reason": s["reason"],
                "gaps": s["gaps"],
                "found": date.today().isoformat(),
                "hidden": False,
            })
            bar.progress(n / len(top), text=f"{n}/{len(top)}: {j['title'][:50]}")

        # merge with earlier results (new scores replace old ones for the same job)
        merged = {r["id"]: r for r in st.session_state.rows if "id" in r}
        for r in new_rows:
            old = merged.get(r["id"])
            if old:
                r["hidden"] = old.get("hidden", False)
                r["found"] = old.get("found", r["found"])
            merged[r["id"]] = r
        rows = sorted(merged.values(), key=lambda r: r["score"], reverse=True)

        save_rows(rows)
        agent.write_reports(sorted(new_rows, key=lambda r: r["score"], reverse=True))
        agent.SEEN_FILE.write_text(json.dumps(sorted(seen | {j["id"] for j in top})))
        st.session_state.rows = rows
        status.update(label=f"Done: scored {len(new_rows)} job(s)", state="complete", expanded=False)


# ---------- matches tab ----------
with tab_matches:
    profile = load_profile()
    c_run, c_clear = st.columns([3, 1])
    run = c_run.button("🔎 Fetch emails & find matches", type="primary", use_container_width=True)
    if c_clear.button("Clear saved results", use_container_width=True):
        st.session_state.rows = []
        RESULTS_FILE.unlink(missing_ok=True)
        agent.SEEN_FILE.unlink(missing_ok=True)
        st.rerun()

    if run:
        if not profile:
            st.error("Build your profile first (Profile & cover letters tab).")
        elif not gmail or not gmail_pw:
            st.error("Enter your Gmail address and app password in the sidebar.")
        else:
            try:
                run_pipeline(profile)
            except SystemExit as e:
                st.error(str(e.code))
            except Exception as e:
                st.error(f"Something went wrong: {e}")

    rows = st.session_state.rows
    if not rows:
        st.info("No results yet. Click **Fetch emails & find matches**.")
    else:
        f1, f2, f3, f4 = st.columns([2, 3, 2, 2])
        min_score = f1.slider("Minimum score", 0, 100, 50)
        keyword = f2.text_input("Filter by keyword", placeholder="e.g. python, remote, Richmond")
        sort_by = f3.selectbox("Sort by", ["Score", "Newest email"])
        show_hidden = f4.checkbox("Show hidden jobs", value=False)

        shown = [
            r for r in rows
            if r["score"] >= min_score
            and (show_hidden or not r.get("hidden"))
            and (not keyword or keyword.lower() in (r["title"] + " " + r["details"]).lower())
        ]
        if sort_by == "Newest email":
            shown.sort(key=lambda r: (r.get("received", ""), r["score"]), reverse=True)
        else:
            shown.sort(key=lambda r: r["score"], reverse=True)

        h1, h2 = st.columns([4, 1])
        h1.caption(f"Showing {len(shown)} of {len(rows)} job(s)")
        h2.download_button("Download CSV", rows_to_csv(shown), "jobs.csv", "text/csv", use_container_width=True)

        for r in shown:
            with st.container(border=True):
                left, right = st.columns([5, 1])
                left.markdown(f"### {badge(r['score'])} {r['score']}/100 · {r['title']}")
                if r.get("reason"):
                    left.write(r["reason"])
                if r.get("gaps"):
                    left.caption(f"Possible gap: {r['gaps']}")
                if r.get("url"):
                    right.link_button("Open on Seek", r["url"], use_container_width=True)
                hide_label = "Unhide" if r.get("hidden") else "Hide"
                if right.button(hide_label, key=f"hide_{r['id']}", use_container_width=True):
                    r["hidden"] = not r.get("hidden", False)
                    save_rows(rows)
                    st.rerun()
                with st.expander("Details from the email"):
                    st.write(r["details"])
                    st.caption(f"Alert: {r.get('alert', '')} · received {r.get('received', '')}")