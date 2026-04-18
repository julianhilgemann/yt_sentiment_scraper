# YouTube Sentiment Snapshot

A one-shot Python tool that reads every comment from a YouTube video and
produces a single **dark-mode dashboard** summarising the bias, topics and
emoji mood of the audience — so you can eyeball the vibe under a video in
seconds instead of scrolling the comment section.

![sample dashboard](docs/sample.png)

## What it's for

The comment section of any remotely popular video has thousands of reactions.
Reading them one-by-one gives you anecdote, not signal. This script answers:

- What is the **overall sentiment** — is the audience praising, tearing apart,
  or just confused?
- **What topics** keep coming up? (praise, grief, humour, gratitude,
  disagreement, requests, critique…)
- **What emotional archetypes** dominate (pure praise, reverent, communal,
  life-framing, disbelief, ironic…)?
- **Which emojis** are people actually using — are we in ❤️‍🩹 territory or 💀 territory?
- **How does engagement (likes) correlate** with sentiment? Do controversial
  comments get pinned to the top or do the praise-storms win?
- **How has the mood shifted** over time since the video was published?

The output is a single ~22×32 inch vector dashboard (SVG + PDF + PNG preview)
plus the raw enriched data (CSV + pickle) — a portable *sentiment snapshot*
you can drop into a deck or analyse further.

## Quick start

```bash
git clone https://github.com/julianhilgemann/yt_sentiment_scraper.git
cd yt_sentiment_scraper

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python analyze.py
```

You'll get two prompts:

```
 Google API key (hidden input): ••••••••••••
 YouTube URL or video ID:       https://www.youtube.com/watch?v=6bghDcbzfEU
```

Then a progress bar while comments are fetched and scored. When it finishes:

```
output/yt_<videoId>_<timestamp>.svg   ← vector dashboard
output/yt_<videoId>_<timestamp>.pdf   ← vector (for printing)
output/yt_<videoId>_<timestamp>.png   ← 220 DPI raster preview
data/yt_<videoId>_<timestamp>.csv     ← enriched comments
data/yt_<videoId>_<timestamp>.pkl     ← same, pickled (preserves types)
```

Re-runs never overwrite older snapshots — the timestamp ensures unique
filenames.

### Getting a Google API key

1. Open [Google Cloud Console](https://console.cloud.google.com/) → create or
   pick a project.
2. *APIs & Services → Library* → enable **YouTube Data API v3**.
3. *APIs & Services → Credentials* → *Create credentials* → *API key*.
4. Paste it when prompted. The free tier's 10,000 daily units is enough for
   many thousands of comments.

The key is read via `getpass` (hidden input) and **never written to disk**.

## What each panel shows

| Panel | What it tells you |
|---|---|
| **Header metrics** | Total comments, top-level vs replies, total likes, mean VADER compound score, time window spanned. |
| **Sentiment distribution** | Donut chart — positive / neutral / negative share. |
| **Sentiment intensity** | Histogram of VADER compound scores; dashed lines mark the ±0.3 cutoffs for the buckets. |
| **Rolling sentiment** | Mean compound score over arrival order — shows mood shift as the discussion evolves. |
| **Comment volume over time** | Stacked bar chart by sentiment per time bin (auto-sized to the video age). |
| **Surface themes** | Count of comments matching each theme regex (praise, grief, humour, …). |
| **Emotional archetypes** | Higher-level patterns (reverent, communal, disbelief, ironic, …). |
| **Top emojis** | Bar chart with actual Twemoji glyphs on the x-axis — handles ZWJ sequences, skin tones, flags. |
| **Top words / word cloud** | Most-frequent non-stopword terms, both as exact counts and as a visual cloud. |
| **Likes by sentiment** | Mean and median likes bucketed by sentiment — is the angry crowd or the praise crowd winning upvotes? |
| **Engagement vs sentiment** | Scatter (log-scaled likes) — each comment with ≥1 like. |
| **Top comments** | The 8 most-liked comments with their sentiment tag. |

## Customising

All tunables live at the top of `analyze.py`:

- `THEMES` / `ARCHETYPES` — regex dictionaries. Add a new pattern, re-run on
  an existing pickle to re-code without re-fetching.
- `PALETTE`, `BG`, `FG`, `ACCENT*` — colour constants for the dark theme.
- Figure size / grid layout in `render_dashboard()`.

## Folder layout

```
yt_sentiment_scraper/
├── analyze.py          # single entrypoint — everything lives here
├── requirements.txt    # pinned minimums
├── docs/sample.png     # screenshot shown above
├── data/               # fetched CSV + pickle (gitignored)
├── output/             # dashboards SVG / PDF / PNG (gitignored)
└── venv/               # virtual env (gitignored)
```

## Dependencies

Small, all from PyPI:

- `google-api-python-client` — YouTube Data API v3
- `vaderSentiment` — lexicon sentiment (good for short, emoji-heavy text)
- `pandas` / `numpy` — data
- `matplotlib` / `seaborn` / `wordcloud` — plotting
- `emoji` — ZWJ-aware emoji sequence extraction
- `tqdm` — progress bars
- `pillow` — PNG handling

`analyze.py` has a self-heal step: any missing package is `pip install`ed on
first run, so even a bare venv works with just `python analyze.py`.

## Design notes

- **Why VADER?** — It's lexicon-based and robust on the short, casual,
  emoji-heavy text that dominates comment sections. Transformer models are
  more accurate but add ~300 MB of deps and 100× the runtime; VADER is
  good-enough signal for a *snapshot*, not a formal study.
- **Why one big figure?** — It forces the panels to be read together.
  Seven separate PNGs don't tell you whether the sentiment spike at hour 3
  lines up with the gratitude spike.
- **Why vector output?** — So you can zoom in indefinitely without jaggies
  when presenting, and re-style the SVG after the fact if you want.
- **Emoji rendering** uses the [Twemoji](https://github.com/jdecked/twemoji)
  CDN (jdecked fork — actively maintained). PNGs are cached in
  `~/.cache/yt_emoji/` so re-runs are offline-fast.

## Known limits

- YouTube API caps at ~100 replies per top-level comment — very deeply
  threaded discussions get truncated.
- VADER is English-centric. Non-English comments are still scored but less
  reliably.
- This isn't a peer-reviewed sentiment study — it's a vibes-check.

## License

MIT. No warranty; don't use this to make life-altering decisions.
