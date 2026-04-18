#!/usr/bin/env python3
"""
YouTube Sentiment Snapshot
==========================
Prompts for a Google API key + a video URL/ID, fetches all comments,
runs VADER sentiment + thematic analysis, and renders a single
high-resolution dark-mode dashboard (SVG + PDF vector output).

Data and figures are written to ./data and ./output, named by
video ID + timestamp so re-runs don't overwrite each other.
"""

from __future__ import annotations

# ── 0. Bootstrap: auto-install missing dependencies ─────────────────────────
import importlib
import subprocess
import sys

REQUIRED = {
    # import name        : pip package name
    "googleapiclient":     "google-api-python-client",
    "pandas":              "pandas",
    "numpy":               "numpy",
    "vaderSentiment":      "vaderSentiment",
    "matplotlib":          "matplotlib",
    "seaborn":             "seaborn",
    "wordcloud":           "wordcloud",
    "tqdm":                "tqdm",
    "PIL":                 "pillow",
    "emoji":               "emoji",
}


def _ensure_deps() -> None:
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing]
        )


_ensure_deps()


# ── 1. Imports & config ─────────────────────────────────────────────────────
import getpass
import re
import time
import unicodedata
import urllib.request
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.image import imread
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
from tqdm import tqdm
import emoji as emoji_lib

warnings.filterwarnings("ignore", message=".*match groups.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*missing from font.*")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
EMOJI_CACHE = Path.home() / ".cache" / "yt_emoji"
for d in (DATA_DIR, OUTPUT_DIR, EMOJI_CACHE):
    d.mkdir(parents=True, exist_ok=True)


# ── 2. Dark theme ───────────────────────────────────────────────────────────
BG        = "#0d1117"   # page / figure background
PANEL     = "#161b22"   # inner panel background
GRID      = "#30363d"
FG        = "#e6edf3"   # primary text
FG_DIM    = "#8b949e"   # secondary text
POSITIVE  = "#3fb950"
NEUTRAL   = "#8b949e"
NEGATIVE  = "#f85149"
ACCENT    = "#a371f7"   # purple
ACCENT2   = "#2ea6ff"   # cyan
ACCENT3   = "#ffa657"   # amber

PALETTE = {
    "positive": POSITIVE,
    "neutral":  NEUTRAL,
    "negative": NEGATIVE,
    "accent":   ACCENT,
    "accent2":  ACCENT2,
    "accent3":  ACCENT3,
}


def apply_dark_theme() -> None:
    mpl.rcParams.update({
        "figure.facecolor":    BG,
        "axes.facecolor":      PANEL,
        "savefig.facecolor":   BG,
        "axes.edgecolor":      GRID,
        "axes.labelcolor":     FG,
        "axes.titlecolor":     FG,
        "axes.titlesize":      13,
        "axes.titleweight":    "600",
        "axes.labelsize":      10,
        "axes.grid":           True,
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "grid.color":          GRID,
        "grid.alpha":          0.35,
        "grid.linestyle":      "-",
        "grid.linewidth":      0.5,
        "xtick.color":         FG_DIM,
        "ytick.color":         FG_DIM,
        "xtick.labelsize":     9,
        "ytick.labelsize":     9,
        "text.color":          FG,
        "legend.facecolor":    PANEL,
        "legend.edgecolor":    GRID,
        "legend.labelcolor":   FG,
        "font.family":         "sans-serif",
        "font.size":           10,
    })


# ── 3. IO helpers ───────────────────────────────────────────────────────────
def extract_video_id(url_or_id: str) -> str:
    """Accept a full URL, a youtu.be short URL, or a bare 11-char ID."""
    s = url_or_id.strip()
    if "v=" in s:
        return parse_qs(urlparse(s).query)["v"][0]
    if "youtu.be/" in s:
        return s.split("youtu.be/")[-1].split("?")[0].split("&")[0]
    if "/shorts/" in s:
        return s.split("/shorts/")[-1].split("?")[0].split("&")[0]
    return s


def prompt_inputs() -> tuple[str, str]:
    print("\n" + "=" * 60)
    print(" YouTube Sentiment Snapshot")
    print("=" * 60)
    api_key = getpass.getpass(" Google API key (hidden input): ").strip()
    if not api_key:
        sys.exit("No API key provided — aborting.")
    url = input(" YouTube URL or video ID: ").strip()
    vid = extract_video_id(url)
    if not vid:
        sys.exit("Could not parse a video ID — aborting.")
    return api_key, vid


# ── 4. Fetch comments ───────────────────────────────────────────────────────
def fetch_video_title(youtube, video_id: str) -> str | None:
    try:
        resp = youtube.videos().list(part="snippet", id=video_id).execute()
        items = resp.get("items", [])
        if items:
            return items[0]["snippet"].get("title")
    except HttpError as e:
        print(f"  (could not fetch video title: {e})")
    return None


def fetch_comments(video_id: str, api_key: str) -> tuple[pd.DataFrame, str | None]:
    youtube = build("youtube", "v3", developerKey=api_key)
    title = fetch_video_title(youtube, video_id)
    if title:
        print(f"  video: {title}")

    rows: list[dict] = []
    page_token = None
    bar = tqdm(desc="Fetching comment pages", unit="page", colour="cyan")

    while True:
        try:
            resp = youtube.commentThreads().list(
                part="snippet,replies",
                videoId=video_id,
                textFormat="plainText",
                maxResults=100,
                pageToken=page_token,
            ).execute()
        except HttpError as e:
            bar.close()
            print(f"\nAPI error: {e}")
            break

        items = resp.get("items", [])
        for item in items:
            top = item["snippet"]["topLevelComment"]
            top_id = top["id"]
            ts = top["snippet"]
            rows.append({
                "comment_id": top_id,
                "is_reply": False,
                "parent_id": None,
                "author": ts.get("authorDisplayName", ""),
                "text": ts.get("textDisplay", ""),
                "likes": ts.get("likeCount", 0),
                "published_at": ts.get("publishedAt", ""),
                "reply_count": item["snippet"].get("totalReplyCount", 0),
            })
            for reply in item.get("replies", {}).get("comments", []):
                rs = reply["snippet"]
                rows.append({
                    "comment_id": reply["id"],
                    "is_reply": True,
                    "parent_id": top_id,
                    "author": rs.get("authorDisplayName", ""),
                    "text": rs.get("textDisplay", ""),
                    "likes": rs.get("likeCount", 0),
                    "published_at": rs.get("publishedAt", ""),
                    "reply_count": 0,
                })

        bar.update(1)
        bar.set_postfix(comments=len(rows))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
        time.sleep(0.25)

    bar.close()
    df = pd.DataFrame(rows)
    if df.empty:
        return df, title
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df = df.sort_values("published_at").reset_index(drop=True)
    return df, title


# ── 5. Enrich ───────────────────────────────────────────────────────────────
THEMES = {
    "Praise":        r"\b(?:amazing|beautiful|masterpiece|perfect|genius|incredible|stunning|brilliant|love|best|awesome|great)\b",
    "Emotion":       r"\b(?:cry|crying|tears|sob|weep|emotional|goosebumps|chills|moved|touched)\b",
    "Nostalgia":     r"\b(?:nostalgi|childhood|memor|remember|past|used to|growing up|years ago|reminds me)\b",
    "Gratitude":     r"\b(?:thank|thanks|grateful|appreciate|blessed)\b",
    "Hope / future": r"\b(?:hope|hoping|future|optimis|chance|healing|heal)\b",
    "Loss / grief":  r"\b(?:died|dead|death|gone|passed|lost|loss|miss|rip)\b",
    "Request / ask": r"\b(?:please|can you|could you|wish|should|make a|do a)\b",
    "Disagreement":  r"\b(?:wrong|disagree|actually|not true|incorrect|misleading|no,)\b",
    "Humor":         r"\b(?:lol|lmao|lmfao|haha|hilarious|funny|joke|ironic)\b",
    "Critical":      r"\b(?:disappoint|boring|trash|mid|overrated|meh|terrible|awful|sucks|waste|garbage)\b",
    "Question":      r"\?",
}

ARCHETYPES = {
    "Pure praise":    r"\b(?:masterpiece|perfect|genius|beautiful|amazing|incredible|stunning)\b",
    "Communal":       r"\b(?:we|us|together|everyone|all of us|community)\b",
    "Life-framing":   r"\b(?:life|living|alive|saved|got me through|meant to|changed my)\b",
    "Disbelief":      r"\b(?:can't believe|is this real|pinch me|not a drill|dreaming)\b",
    "Reverent":       r"\b(?:speechless|no words|goosebumps|chills|breathless)\b",
    "Humor / irony":  r"\b(?:lol|lmao|haha|finally|took them|only took)\b",
}

STOPWORDS = set((
    "the a an and or but is are was were be been being have has had do does did will "
    "would could should may might can to of in on at for with by from as it its this "
    "that these those i you he she we they them my your his her our their me him us "
    "not no yes so if then than what when where why how who which all some any one "
    "two three about just too very really still also only much more most same other "
    "each every like now here there im dont cant youre ive thats whats theyre were "
    "youll youve hes shes weve theyve isnt wasnt arent hasnt hadnt doesnt didnt wouldnt"
).split())


def extract_emojis(text: str) -> list[str]:
    """Return whole emoji sequences (ZWJ joins, skin tones, flags) as single tokens."""
    return [m["emoji"] for m in emoji_lib.emoji_list(text)]


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sia = SentimentIntensityAnalyzer()

    tqdm.pandas(desc="Scoring sentiment", colour="cyan")
    scores = df["text"].fillna("").progress_apply(sia.polarity_scores)
    df["sent_compound"] = scores.apply(lambda s: s["compound"])
    df["sent_pos"] = scores.apply(lambda s: s["pos"])
    df["sent_neg"] = scores.apply(lambda s: s["neg"])

    def bucket(c):
        if c >= 0.3:  return "positive"
        if c <= -0.3: return "negative"
        return "neutral"
    df["sentiment"] = df["sent_compound"].apply(bucket)

    df["char_len"] = df["text"].str.len()
    df["word_count"] = df["text"].fillna("").str.split().str.len()
    df["emojis"] = df["text"].fillna("").apply(extract_emojis)
    df["emoji_count"] = df["emojis"].str.len()

    for theme, pattern in THEMES.items():
        df[f"theme: {theme}"] = df["text"].str.contains(pattern, case=False, regex=True, na=False)
    for arch, pattern in ARCHETYPES.items():
        df[f"arch: {arch}"] = df["text"].str.contains(pattern, case=False, regex=True, na=False)

    return df


# ── 6. Emoji image fetcher (Twemoji) ────────────────────────────────────────
def _emoji_filename(emoji: str) -> str | None:
    codes = [f"{ord(c):x}" for c in emoji if c != "\ufe0f"]
    return "-".join(codes) if codes else None


TWEMOJI_CDN_URLS = [
    # jdecked maintains the actively-updated fork (current Unicode support).
    "https://cdn.jsdelivr.net/gh/jdecked/twemoji@latest/assets/72x72/{name}.png",
    # Fallbacks for rarer / older sequences.
    "https://cdn.jsdelivr.net/gh/twitter/twemoji@latest/assets/72x72/{name}.png",
    "https://raw.githubusercontent.com/jdecked/twemoji/main/assets/72x72/{name}.png",
]


def get_emoji_image(emoji: str):
    """Try several CDNs, strip the FE0F variation selector if the first attempt fails."""
    name = _emoji_filename(emoji)
    if not name:
        return None

    candidates = [name]
    # Some CDNs store the sequence with FE0F variation selectors included — try both.
    with_vs = "-".join(f"{ord(c):x}" for c in emoji)
    if with_vs not in candidates:
        candidates.append(with_vs)

    for candidate in candidates:
        cache_path = EMOJI_CACHE / f"{candidate}.png"
        if cache_path.exists() and cache_path.stat().st_size > 0:
            try:
                return imread(str(cache_path))
            except Exception:
                cache_path.unlink(missing_ok=True)

        for template in TWEMOJI_CDN_URLS:
            url = template.format(name=candidate)
            try:
                urllib.request.urlretrieve(url, cache_path)
                if cache_path.stat().st_size > 0:
                    return imread(str(cache_path))
            except Exception:
                cache_path.unlink(missing_ok=True)
                continue
    return None


# ── 7. Dashboard panels ─────────────────────────────────────────────────────
def _style_panel(ax):
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def panel_summary(ax, df: pd.DataFrame, vid: str, stamp: str, title: str | None = None):
    ax.axis("off")
    ax.set_facecolor(BG)

    span = df["published_at"].max() - df["published_at"].min()
    hours = span.total_seconds() / 3600
    span_str = f"{hours:.1f}h" if hours < 48 else f"{hours / 24:.1f}d"

    # Truncate very long titles so the header stays on one line.
    display_title = title if title else "Unknown title"
    if len(display_title) > 80:
        display_title = display_title[:77] + "…"
    header = f"YouTube Sentiment Snapshot — {display_title}"

    ax.text(0.0, 0.85, header,
            fontsize=24, fontweight="700", color=FG, transform=ax.transAxes)
    ax.text(0.0, 0.55, f"Video  {vid}   ·   Generated  {stamp}",
            fontsize=11, color=FG_DIM, transform=ax.transAxes)

    metrics = [
        ("Comments",       f"{len(df):,}",                          ACCENT),
        ("Top-level",      f"{(~df['is_reply']).sum():,}",          ACCENT2),
        ("Replies",        f"{df['is_reply'].sum():,}",             ACCENT2),
        ("Total likes",    f"{df['likes'].sum():,}",                ACCENT3),
        ("Mean sentiment", f"{df['sent_compound'].mean():+.2f}",    POSITIVE if df['sent_compound'].mean() >= 0 else NEGATIVE),
        ("Time window",    span_str,                                FG),
    ]
    n = len(metrics)
    for i, (label, value, color) in enumerate(metrics):
        x = i / n + 1 / (2 * n)
        ax.text(x, 0.18, label, fontsize=10, color=FG_DIM, ha="center", transform=ax.transAxes)
        ax.text(x, -0.18, value, fontsize=22, fontweight="600", color=color,
                ha="center", transform=ax.transAxes)


def panel_sentiment_pie(ax, df):
    _style_panel(ax)
    counts = df["sentiment"].value_counts().reindex(["positive", "neutral", "negative"]).fillna(0)
    colors = [PALETTE[k] for k in counts.index]
    wedges, labels, autotexts = ax.pie(
        counts, labels=counts.index, colors=colors, autopct="%1.0f%%",
        wedgeprops=dict(width=0.4, edgecolor=BG, linewidth=2),
        textprops=dict(fontsize=11),
    )
    # Outer category labels — white, clearly legible on dark panel.
    for t in labels:
        t.set_color(FG)
        t.set_fontweight("500")
    # Inner percentages — also white, sit on top of coloured wedges.
    for t in autotexts:
        t.set_color(FG)
        t.set_fontweight("700")
    ax.set_title("Sentiment distribution")


def panel_sentiment_hist(ax, df):
    _style_panel(ax)
    ax.hist(df["sent_compound"], bins=40, color=ACCENT,
            edgecolor=BG, linewidth=0.5, alpha=0.95)
    ax.axvline(0.3, color=POSITIVE, linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(-0.3, color=NEGATIVE, linestyle="--", linewidth=0.8, alpha=0.7)
    mean = df["sent_compound"].mean()
    ax.axvline(mean, color=FG, linestyle="-", linewidth=1.2,
               label=f"mean = {mean:+.2f}")
    ax.set_xlabel("VADER compound score")
    ax.set_ylabel("Comments")
    ax.set_title("Sentiment intensity")
    ax.legend(frameon=False)


def panel_sentiment_trend(ax, df, window=50):
    _style_panel(ax)
    ordered = df.sort_values("published_at").reset_index(drop=True)
    rolling = ordered["sent_compound"].rolling(window, min_periods=10).mean()
    ax.plot(ordered.index, rolling, color=ACCENT, linewidth=1.6)
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.fill_between(ordered.index, 0, rolling, where=rolling >= 0,
                    color=POSITIVE, alpha=0.25, interpolate=True)
    ax.fill_between(ordered.index, 0, rolling, where=rolling < 0,
                    color=NEGATIVE, alpha=0.25, interpolate=True)
    ax.set_title(f"Rolling sentiment (window = {window})")
    ax.set_xlabel("Comment order")
    ax.set_ylabel("Mean compound")


def panel_timeseries(ax, df):
    _style_panel(ax)
    span = (df["published_at"].max() - df["published_at"].min()).total_seconds()
    if span < 3600 * 6:     freq, freq_sec = "5min", 300
    elif span < 3600 * 48:  freq, freq_sec = "30min", 1800
    elif span < 86400 * 14: freq, freq_sec = "1h", 3600
    elif span < 86400 * 90: freq, freq_sec = "1D", 86400
    else:                   freq, freq_sec = "1W", 86400 * 7

    binned = (df.set_index("published_at")
                .groupby([pd.Grouper(freq=freq), "sentiment"])
                .size().unstack(fill_value=0)
                .reindex(columns=["positive", "neutral", "negative"], fill_value=0))

    # bar width in matplotlib date units (days), 90% of the bin to keep gaps visible
    width = (freq_sec / 86400) * 0.9
    bottom = np.zeros(len(binned))
    for sent in binned.columns:
        ax.bar(binned.index, binned[sent].values, bottom=bottom,
               width=width, color=PALETTE[sent], label=sent,
               edgecolor=BG, linewidth=0.3, align="edge")
        bottom += binned[sent].values

    ax.set_title(f"Comment volume over time (stacked bars, bins of {freq})")
    ax.set_ylabel("Comments per bin")
    ax.legend(loc="upper right", frameon=False)
    ax.margins(x=0.01)
    for label in ax.get_xticklabels():
        label.set_rotation(20)
        label.set_ha("right")


def _barh_labels(ax, values, color=FG_DIM):
    for i, v in enumerate(values):
        ax.text(v, i, f"  {int(v)}", va="center", fontsize=8, color=color)


def panel_themes(ax, df):
    _style_panel(ax)
    cols = [c for c in df.columns if c.startswith("theme: ")]
    s = df[cols].sum().sort_values(ascending=True)
    s.index = [c.replace("theme: ", "") for c in s.index]
    ax.barh(s.index, s.values, color=ACCENT, edgecolor=BG, linewidth=0.4)
    ax.set_title("Surface themes")
    ax.set_xlabel("Comments")
    if len(s):
        ax.set_xlim(0, s.max() * 1.25)
    _barh_labels(ax, s.values)


def panel_archetypes(ax, df):
    _style_panel(ax)
    cols = [c for c in df.columns if c.startswith("arch: ")]
    s = df[cols].sum().sort_values(ascending=True)
    s.index = [c.replace("arch: ", "") for c in s.index]
    ax.barh(s.index, s.values, color=ACCENT2, edgecolor=BG, linewidth=0.4)
    ax.set_title("Emotional archetypes")
    ax.set_xlabel("Comments")
    if len(s):
        ax.set_xlim(0, s.max() * 1.25)
    _barh_labels(ax, s.values)


def panel_emojis(ax, df, top_n=20):
    _style_panel(ax)
    counter = Counter(e for row in df["emojis"] for e in row)
    if not counter:
        ax.text(0.5, 0.5, "No emojis in this corpus",
                ha="center", va="center", color=FG_DIM, transform=ax.transAxes)
        ax.set_title("Top emojis")
        ax.set_xticks([]); ax.set_yticks([])
        return

    items = counter.most_common(top_n)
    emojis, counts = zip(*items)
    max_count = max(counts)

    bars = ax.bar(range(len(emojis)), counts, color=ACCENT3,
                  edgecolor=BG, linewidth=0.5)
    ax.set_xticks(range(len(emojis)))
    ax.set_xticklabels([""] * len(emojis))
    ax.set_xlim(-0.6, len(emojis) - 0.4)

    y_img = -max_count * 0.08
    for i, emoji in enumerate(emojis):
        img = get_emoji_image(emoji)
        if img is not None:
            im = OffsetImage(img, zoom=0.5)
            ab = AnnotationBbox(im, (i, y_img), frameon=False, pad=0)
            ax.add_artist(ab)
        else:
            # Draw the actual unicode character — at least shows *something*
            # recognisable when Twemoji doesn't cover the sequence.
            ax.text(i, y_img, emoji, ha="center", va="center",
                    fontsize=18, color=FG)

    ax.set_ylim(y_img * 1.9, max_count * 1.18)
    ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
    ax.set_ylabel("Uses")
    ax.set_title(f"Top {len(emojis)} emojis — {sum(counter.values())} uses, "
                 f"{len(counter)} unique")

    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c, str(c),
                ha="center", va="bottom", fontsize=8, color=FG_DIM)


def panel_likes_by_sentiment(ax, df):
    _style_panel(ax)
    order = ["negative", "neutral", "positive"]
    means = [df.loc[df["sentiment"] == s, "likes"].mean() for s in order]
    medians = [df.loc[df["sentiment"] == s, "likes"].median() for s in order]
    x = np.arange(len(order))
    w = 0.35
    ax.bar(x - w / 2, means, w, label="Mean",
           color=[PALETTE[s] for s in order], edgecolor=BG, linewidth=0.4)
    ax.bar(x + w / 2, medians, w, label="Median",
           color=[PALETTE[s] for s in order], alpha=0.5, hatch="//", edgecolor=BG)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Likes")
    ax.set_title("Likes by sentiment")
    ax.legend(frameon=False, loc="upper left")
    for xi, m in zip(x - w / 2, means):
        ax.text(xi, m, f" {m:.1f}", ha="center", va="bottom", fontsize=8, color=FG_DIM)


def panel_engagement_scatter(ax, df):
    _style_panel(ax)
    plot_df = df[df["likes"] > 0]
    if plot_df.empty:
        ax.text(0.5, 0.5, "No liked comments", ha="center", va="center",
                color=FG_DIM, transform=ax.transAxes)
        ax.set_title("Engagement vs sentiment")
        return
    ax.scatter(plot_df["sent_compound"], plot_df["likes"],
               c=plot_df["sentiment"].map(PALETTE),
               alpha=0.5, s=16, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xlabel("VADER compound score")
    ax.set_ylabel("Likes (log)")
    ax.set_title(f"Engagement vs sentiment ({len(plot_df):,} liked)")
    ax.axvline(0, color=GRID, linewidth=0.8)


def panel_word_bars(ax, df, top_n=25):
    _style_panel(ax)
    words = []
    for text in df["text"].fillna(""):
        words.extend(w for w in re.findall(r"[a-zA-Z']+", text.lower())
                     if len(w) > 2 and w not in STOPWORDS)
    if not words:
        ax.text(0.5, 0.5, "No words", ha="center", va="center",
                color=FG_DIM, transform=ax.transAxes)
        return
    top = Counter(words).most_common(top_n)
    labels, values = zip(*top)
    ax.barh(labels[::-1], values[::-1], color=ACCENT, edgecolor=BG, linewidth=0.4)
    ax.set_title(f"Top {top_n} words")
    ax.set_xlabel("Frequency")
    ax.set_xlim(0, max(values) * 1.1)
    for i, v in enumerate(values[::-1]):
        ax.text(v, i, f"  {v}", va="center", fontsize=8, color=FG_DIM)


def panel_wordcloud(ax, df, max_words=120, min_count=2):
    ax.set_facecolor(PANEL)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)

    words = []
    for text in df["text"].fillna(""):
        words.extend(w for w in re.findall(r"[a-zA-Z']+", text.lower())
                     if len(w) > 2 and w not in STOPWORDS)
    freqs = {w: c for w, c in Counter(words).items() if c >= min_count}
    if not freqs:
        ax.text(0.5, 0.5, "Not enough words", ha="center", va="center",
                color=FG_DIM, transform=ax.transAxes)
        ax.set_title("Word cloud")
        return

    max_freq = max(freqs.values())

    def color_func(word, font_size, position, orientation, random_state=None, **kwargs):
        intensity = freqs.get(word, 1) / max_freq
        # ramp from dim lavender to bright accent purple
        r = int(120 + intensity * 80)
        g = int(100 + intensity * 40)
        b = int(200 + intensity * 40)
        return f"rgb({r}, {g}, {b})"

    wc = WordCloud(
        width=1600, height=800,
        background_color=PANEL,
        max_words=max_words,
        color_func=color_func,
        prefer_horizontal=0.9,
        relative_scaling=0.5,
        min_font_size=10,
        collocations=False,
    ).generate_from_frequencies(freqs)

    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(f"Word cloud — {len(freqs)} words (≥{min_count} uses)")


def panel_top_comments(ax, df, n=8):
    ax.axis("off")
    ax.set_facecolor(PANEL)
    top = df.nlargest(n, "likes")
    lines = [f"Top {n} comments by likes", ""]
    for _, r in top.iterrows():
        author = str(r["author"])[:28]
        text = str(r["text"]).replace("\n", " ")[:180]
        color_key = r["sentiment"]
        lines.append(f"[{int(r['likes']):>5} ♥  {color_key:>8}]  {author}")
        lines.append(f"    {text}")
        lines.append("")

    ax.text(0.01, 0.98, lines[0], fontsize=13, fontweight="600",
            color=FG, transform=ax.transAxes, va="top")

    y = 0.90
    for line in lines[2:]:
        if line.startswith("["):
            # header line — look up sentiment color
            color = FG
            for key in ("positive", "neutral", "negative"):
                if key in line:
                    color = PALETTE[key]; break
            ax.text(0.01, y, line, fontsize=9, color=color, fontweight="600",
                    transform=ax.transAxes, va="top", family="monospace")
        else:
            ax.text(0.01, y, line, fontsize=9, color=FG_DIM,
                    transform=ax.transAxes, va="top", family="monospace")
        y -= 0.055
        if y < 0.02:
            break


# ── 8. Compose the dashboard ────────────────────────────────────────────────
def render_dashboard(df: pd.DataFrame, vid: str, stamp: str,
                     title: str | None = None) -> plt.Figure:
    apply_dark_theme()

    # Big canvas. Aspect chosen so SVG export stays crisp at any zoom.
    fig = plt.figure(figsize=(22, 32), facecolor=BG)
    gs = GridSpec(
        nrows=7, ncols=6, figure=fig,
        height_ratios=[0.9, 2.6, 2.6, 2.6, 3.0, 3.2, 3.0],
        hspace=0.55, wspace=0.40,
        left=0.05, right=0.97, top=0.97, bottom=0.03,
    )

    # Row 0 — header / summary metrics (full width)
    panel_summary(fig.add_subplot(gs[0, :]), df, vid, stamp, title=title)

    # Row 1 — sentiment triad: pie | histogram | rolling trend
    panel_sentiment_pie(fig.add_subplot(gs[1, 0:2]), df)
    panel_sentiment_hist(fig.add_subplot(gs[1, 2:4]), df)
    panel_sentiment_trend(fig.add_subplot(gs[1, 4:6]), df)

    # Row 2 — timeseries (full width)
    panel_timeseries(fig.add_subplot(gs[2, :]), df)

    # Row 3 — themes | archetypes
    panel_themes(fig.add_subplot(gs[3, 0:3]), df)
    panel_archetypes(fig.add_subplot(gs[3, 3:6]), df)

    # Row 4 — emojis (full width)
    panel_emojis(fig.add_subplot(gs[4, :]), df)

    # Row 5 — word bars | word cloud
    panel_word_bars(fig.add_subplot(gs[5, 0:2]), df)
    panel_wordcloud(fig.add_subplot(gs[5, 2:6]), df)

    # Row 6 — likes by sentiment | engagement scatter | top comments
    panel_likes_by_sentiment(fig.add_subplot(gs[6, 0:2]), df)
    panel_engagement_scatter(fig.add_subplot(gs[6, 2:4]), df)
    panel_top_comments(fig.add_subplot(gs[6, 4:6]), df)

    return fig


# ── 9. Entrypoint ───────────────────────────────────────────────────────────
def main() -> None:
    api_key, vid = prompt_inputs()

    print(f"\nFetching comments for video '{vid}'...")
    df_raw, video_title = fetch_comments(vid, api_key)
    if df_raw.empty:
        sys.exit("No comments fetched — is the video ID correct and comments enabled?")

    print(f"Fetched {len(df_raw):,} rows. Enriching with VADER + themes...")
    df = enrich(df_raw)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"yt_{vid}_{stamp}"
    csv_path = DATA_DIR / f"{base}.csv"
    pkl_path = DATA_DIR / f"{base}.pkl"
    svg_path = OUTPUT_DIR / f"{base}.svg"
    pdf_path = OUTPUT_DIR / f"{base}.pdf"
    png_path = OUTPUT_DIR / f"{base}.png"

    df.to_csv(csv_path, index=False)
    df.to_pickle(pkl_path)
    print(f"Data written to {csv_path.relative_to(ROOT)} / .pkl")

    print("Rendering dashboard...")
    fig = render_dashboard(df, vid, stamp, title=video_title)

    # Vector-first exports. PNG kept as a high-DPI raster preview.
    fig.savefig(svg_path, format="svg", facecolor=BG)
    fig.savefig(pdf_path, format="pdf", facecolor=BG)
    fig.savefig(png_path, format="png", dpi=220, facecolor=BG)
    plt.close(fig)

    print(f"\n✔ Snapshot saved:")
    print(f"   {svg_path.relative_to(ROOT)}   (vector)")
    print(f"   {pdf_path.relative_to(ROOT)}   (vector)")
    print(f"   {png_path.relative_to(ROOT)}   (raster preview)")


if __name__ == "__main__":
    main()
