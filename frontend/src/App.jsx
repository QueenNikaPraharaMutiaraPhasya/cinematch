import { Fragment, useEffect, useRef, useState } from 'react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'
const MAX_QUERY = 1000
const DEFAULT_K = 90
const DEFAULT_N = 10
const CONTEXT_PREVIEW = 160
const SHORT_QUERY_WORDS = 3
const MAX_EXCLUDED_IDS = 200 // batas backend; lebih dari ini ditolak HTTP 422
const SLOW_HINT_MS = 2500
const EXAMPLES = [
  'I want a psychological thriller with a plot twist',
  'something like Inception',
  'a feel-good romantic comedy for a rainy evening',
  'I want something funny like Anchorman',
]
// Contoh K30: film yang ditolak disembunyikan selama sesi (dari demo backend).
const DISLIKE_EXAMPLES = [
  'I hated Get Out but I loved The Sixth Sense, give me something scary',
  'I hate Scarface. I want a good crime movie',
  'I really didn\'t like Wonder Woman, give me a different superhero movie',
  'I loved Pulp Fiction but hated Misery',
]

function validateInt(text, min, max) {
  if (!/^\d+$/.test(text.trim())) return 'Isi dengan bilangan bulat.'
  const value = Number.parseInt(text, 10)
  if (value < min || value > max) return `Harus antara ${min} dan ${max}.`
  return ''
}

function formatDetail(detail) {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((d) => `${(d.loc ?? []).slice(1).join('.')}: ${d.msg}`).join('; ')
  return ''
}

const PREFERENCE_KEY = 'cinematch.preferences.v1'

function capPreferenceGroups(groups) {
  const kept = []
  let total = 0

  for (const group of groups) {
    const ids = [...new Set(group.movie_ids)]
    const remaining = MAX_EXCLUDED_IDS - total

    if (remaining <= 0) break

    const selected = ids.slice(0, remaining)
    if (selected.length === 0) continue

    kept.push({ title: group.title, movie_ids: selected })
    total += selected.length
  }

  return kept
}

function capAutomatic(groups) {
  return capPreferenceGroups(groups).map((group) => ({
    ...group,
    sentiment: 'NEGATIVE',
  }))
}

function loadPreferences() {
  try {
    const parsed = JSON.parse(
      window.sessionStorage.getItem(PREFERENCE_KEY) ?? '{}'
    )

    if (!parsed || typeof parsed !== 'object') {
      return { disliked: [], liked: [], automatic: [] }
    }

    const valid = (items) => {
      if (!Array.isArray(items)) return []
      return items.filter(
        (item) =>
          item &&
          typeof item.title === 'string' &&
          Array.isArray(item.movie_ids) &&
          item.movie_ids.every((id) => typeof id === 'string')
      )
    }

    return {
      disliked: capPreferenceGroups(valid(parsed.disliked)),
      liked: capPreferenceGroups(valid(parsed.liked)),
      automatic: capAutomatic(valid(parsed.automatic)),
    }
  } catch {
    return { disliked: [], liked: [], automatic: [] }
  }
}

function savePreferences(preferences) {
  try {
    window.sessionStorage.setItem(
      PREFERENCE_KEY,
      JSON.stringify({
        disliked: capPreferenceGroups(preferences.disliked),
        liked: capPreferenceGroups(preferences.liked),
        automatic: capAutomatic(preferences.automatic),
      })
    )
  } catch {
    // State tetap berjalan meskipun sessionStorage tidak tersedia.
  }
}

function getPreferenceIds(groups) {
  return [
    ...new Set(groups.flatMap((group) => group.movie_ids)),
  ].slice(0, MAX_EXCLUDED_IDS)
}

function updatePreferenceGroups(groups, movie, add) {
  const rawIds = Array.isArray(movie.movie_ids) ? movie.movie_ids : [movie.movie_id]
  const ids = new Set(rawIds.filter((id) => id != null).map(String))
  if (ids.size === 0 || !movie.title) return groups

  const remaining = groups
    .map((group) => ({
      ...group,
      movie_ids: group.movie_ids.filter((id) => !ids.has(id)),
    }))
    .filter((group) => group.movie_ids.length > 0)

  if (!add) return remaining

  return capPreferenceGroups([
    ...remaining,
    {
      title: movie.title,
      movie_ids: [...ids],
    },
  ])
}



async function requestRecommendations(
  { query, k, n, excludedIds, likedIds, automatic },
  signal
) {
  let response

  try {
    response = await fetch(`${API_URL}/recommend`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        k,
        n,
        show_neighbors: 10,
        excluded_movie_ids: excludedIds,
        liked_movie_ids: likedIds,
        automatic_preferences: automatic,
      }),
      signal,
    })
  } catch (err) {
    if (err.name === 'AbortError') throw err

    throw new Error(
      `Tidak dapat terhubung ke backend (${API_URL}). Pastikan server FastAPI sedang berjalan.`
    )
  }

  if (!response.ok) {
    let detail = ''

    try {
      detail = formatDetail((await response.json()).detail)
    } catch {
      // Non-JSON response.
    }

    throw new Error(
      `Server menolak permintaan (HTTP ${response.status})${
        detail ? `: ${detail}` : ''
      }`
    )
  }

  return response.json()
}

async function requestSentiment(text, signal) {
  const response = await fetch(`${API_URL}/sentiment`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  })
  if (!response.ok) throw new Error(`HTTP ${response.status}`)
  return response.json()
}

const plainTitle = (title) => title.replace(/\s*\(\d{4}\)\s*$/, '')

const hiddenGroups = (prefs) => [...prefs.disliked, ...prefs.automatic]

const overlaps = (movie, groups) => {
  const ids = new Set(groups.flatMap((group) => group.movie_ids))
  return movie.movie_ids.some((id) => ids.has(id))
}

function mentions(text, title) {
  const name = plainTitle(title)
  if (name.length < 3) return false
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return new RegExp(`(?<!\\w)${escaped}(?!\\w)`, name.length >= 5 ? 'i' : '').test(text)
}

// Apa yang berubah pada daftar film tersembunyi, dan apa yang perlu ditawarkan.
function buildNotice(before, after, data, text, isNewQuery, pending) {
  const old = hiddenGroups(before)
  const now = hiddenGroups(after)
  const shown = old
    .filter((movie) => !overlaps(movie, now))
    .map((movie) => ({
      ...movie,
      rank: data.recommendations.find(
        (r) => movie.movie_ids.includes(r.movie_id) || plainTitle(r.title) === plainTitle(movie.title)
      )?.rank,
    }))
  const hidden = now.filter((movie) => !overlaps(movie, old))
  const offers = now.filter(
    (movie) =>
      overlaps(movie, pending) ||
      (isNewQuery &&
        mentions(text, movie.title) &&
        !overlaps(movie, data.detected_disliked_movies ?? []))
  )
  return shown.length || hidden.length || offers.length ? { shown, hidden, offers } : null
}

function PreferenceNotice({ notice, onShow, onKeep }) {
  if (!notice || !(notice.shown.length || notice.hidden.length || notice.offers.length)) return null
  return (
    <section className="hidden-panel" role="status" aria-label="Perubahan preferensi">
      <span className="eyebrow">// PREFERENCE UPDATE</span>
      {notice.shown.map((movie) => (
        <p key={`shown-${movie.title}`} className="meta">
          <strong>{plainTitle(movie.title)}</strong> tidak disembunyikan lagi.{' '}
          {movie.rank
            ? `Ada di rekomendasi peringkat ${movie.rank}.`
            : 'Belum masuk daftar teratas untuk query ini, karena peringkat ditentukan oleh suara percakapan serupa.'}
        </p>
      ))}
      {notice.hidden.map((movie) => (
        <p key={`hidden-${movie.title}`} className="meta">
          <strong>{plainTitle(movie.title)}</strong> sekarang disembunyikan selama sesi ini.
        </p>
      ))}
      {notice.offers.length > 0 && (
        <ul className="hidden-list">
          {notice.offers.map((movie) => (
            <li key={`offer-${movie.title}`}>
              <span className="hidden-title">
                Kamu menyebut {plainTitle(movie.title)}, yang masih disembunyikan. Tampilkan lagi?
              </span>
              <button type="button" className="hidden-remove" onClick={() => onShow(movie)}>YA, TAMPILKAN</button>
              <button type="button" className="hidden-remove" onClick={() => onKeep(movie)}>TIDAK</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function HowItWorks() {
  return (
    <section className="howto section-block" id="how-it-works" aria-label="Cara kerja">
      <div className="section-heading">
        <span className="eyebrow">// SYSTEM PROCESS</span>
        <h2>How CineMatch works<span className="accent">.</span></h2>
        <p>Three steps to discover your next favorite movie.</p>
      </div>
      <div className="steps-grid">
        <article className="step-card"><span className="step-number">01</span><div className="step-icon">⌨</div><h3>DESCRIBE YOUR MOOD</h3><p>Tulis preferensi film dalam bahasa Inggris. Ceritakan genre, suasana, atau film yang kamu sukai.</p></article>
        <article className="step-card"><span className="step-number">02</span><div className="step-icon">⌕</div><h3>FIND SIMILAR CHATS</h3><p>Sistem mencari percakapan terdekat dari dataset ReDial menggunakan kemiripan teks.</p></article>
        <article className="step-card"><span className="step-number">03</span><div className="step-icon">▤</div><h3>GET YOUR MATCH</h3><p>Film yang paling sering direkomendasikan pada percakapan tetangga akan masuk daftar hasil.</p></article>
      </div>
      <p className="hint"><span className="status-dot" /> SYSTEM READY — Belum ada pencarian. Masukkan preferensi untuk memulai.</p>
    </section>
  )
}

function NeighborContext({ text }) {
  const [expanded, setExpanded] = useState(false)
  const long = text.length > CONTEXT_PREVIEW
  const shown = long && !expanded ? `${text.slice(0, CONTEXT_PREVIEW).trimEnd()}…` : text
  return <p className="nb-context">“{shown}”{long && <> <button type="button" className="link-button" onClick={() => setExpanded(!expanded)}>{expanded ? 'ringkas' : 'selengkapnya'}</button></>}</p>
}
const SENTIMENT_INFO = {
  POSITIVE: { icon: '😊', text: 'POSITIF', cls: 'positive' },
  NEUTRAL: { icon: '😐', text: 'NETRAL', cls: 'neutral' },
  NEGATIVE: { icon: '😞', text: 'NEGATIF', cls: 'negative' },
}

function SentimentBadge({ sentiment }) {
  if (!sentiment) return null
  const info = SENTIMENT_INFO[sentiment.label] ?? SENTIMENT_INFO.NEUTRAL
  return (
    <div className={`sentiment-badge ${info.cls}`}>
      <span className="eyebrow">// SENTIMENT ANALYSIS</span>
      <span>
        {info.icon} Sentimen keseluruhan query: <strong>{info.text}</strong> (skor model {sentiment.score.toFixed(2)}). Hanya informasi; film disembunyikan berdasarkan penilaian per klausa.
      </span>
    </div>
  )
}


function PreferencePanel({
  disliked,
  liked,
  detected,
  onReset,
  onLikeDetected,
}) {
  if (
    disliked.length === 0 &&
    liked.length === 0 &&
    detected.length === 0
  ) {
    return null
  }

  return (
    <section className="hidden-panel" aria-label="Preferensi film">
      <span className="eyebrow">// SESSION PREFERENCES</span>

      {disliked.length > 0 && (
        <>
          <h3>Don't Like ({disliked.length})</h3>
          <p className="meta">
            Film ini dikecualikan berdasarkan pilihan manualmu.
          </p>
          <ul className="hidden-list">
            {disliked.map((movie) => (
              <li key={movie.title}>
                <span className="hidden-title">{movie.title}</span>
                <button
                  type="button"
                  className="hidden-remove"
                  onClick={() => onReset(movie)}
                >
                  RESET
                </button>
              </li>
            ))}
          </ul>
        </>
      )}

      {liked.length > 0 && (
        <>
          <h3>Like ({liked.length})</h3>
          <p className="meta">
            Film ini mendapat prioritas Like manual.
          </p>
          <ul className="hidden-list">
            {liked.map((movie) => (
              <li key={movie.title}>
                <span className="hidden-title">{movie.title}</span>
                <button
                  type="button"
                  className="hidden-remove"
                  onClick={() => onReset(movie)}
                >
                  RESET
                </button>
              </li>
            ))}
          </ul>
        </>
      )}

      {detected.length > 0 && (
        <>
          <h3>Deteksi negatif otomatis ({detected.length})</h3>
          <p className="meta">
            Terdeteksi tidak disukai dari tulisanmu dan diingat selama sesi ini.
            Jika deteksi keliru, pilih Like untuk mengizinkan film ini kembali.
          </p>
          <ul className="hidden-list">
            {detected.map((movie) => (
              <li key={movie.title}>
                <span className="hidden-title">{movie.title}</span>
                <button
                  type="button"
                  className="hidden-remove"
                  onClick={() => onLikeDetected(movie)}
                >
                  LIKE
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}


function Results({ result, sentiment, preferences, onPreferenceChange }) {
  const { recommendations, neighbors, k, top_similarity: topSimilarity } = result
  const maxVotes = recommendations.length
    ? Math.max(...recommendations.map((r) => r.votes))
    : 1
  const topTitles = new Set(recommendations.map((r) => r.title))
  return (
    <div className="results" id="results">
      <section className="recommendation-section" aria-label="Rekomendasi film">
        <div className="section-heading compact"><span className="eyebrow">// OUTPUT GENERATED</span><h2>Your movie matches<span className="accent">.</span></h2><p>Top-{recommendations.length} rekomendasi berdasarkan percakapan serupa.</p></div>
        <p className="meta">Query: “{result.query}”. Dihitung dari {k} percakapan terdekat.{topSimilarity != null && <> Kemiripan teks tetangga terdekat: <strong>{topSimilarity.toFixed(3)}</strong> (bukan ukuran keyakinan sistem).</>}</p>
        <SentimentBadge sentiment={sentiment} />
        {recommendations.length === 0 ? (
          <p className="status">Belum ada film yang memperoleh suara untuk ditampilkan. Percakapan serupa tetap ditampilkan di bawah agar proses retrieval dapat diperiksa.</p>
        ) : (
        <ol className="cards">
          {recommendations.map((r) => (
            <li key={r.movie_id} className="movie-card">
              <div className="rank">{String(r.rank).padStart(2, '0')}</div>
              <div className="card-body">
              <div className="card-head">
                    <h3>{r.title}</h3>
                    <span className="votes-badge">{r.votes} VOTES</span>
                  </div>

                  <div className="movie-preferences">
                    <button
                      type="button"
                      className={`preference-button ${
                        preferences.liked.includes(r.movie_id) ? 'selected' : ''
                      }`}
                      onClick={() => onPreferenceChange(r, 'like')}
                    >
                      👍 LIKE
                    </button>

                    <button
                      type="button"
                      className={`preference-button ${
                        preferences.disliked.includes(r.movie_id) ? 'selected' : ''
                      }`}
                      onClick={() => onPreferenceChange(r, 'dislike')}
                    >
                      👎 DON'T LIKE
                    </button>

                    {(preferences.liked.includes(r.movie_id) ||
                      preferences.disliked.includes(r.movie_id)) && (
                      <button
                        type="button"
                        className="preference-button"
                        onClick={() => onPreferenceChange(r, 'reset')}
                      >
                        ↺ RESET
                      </button>
                    )}
                  </div>
                <div className="bar" aria-hidden="true"><span style={{ width: `${(r.votes / maxVotes) * 100}%` }} /></div>
                <p className="explanation">{r.explanation}</p>
                <details><summary>VIEW SUPPORTING CONVERSATIONS (MAX. 5)</summary><ul>{r.supporters.map((s) => <li key={s.conversation_id}>Percakapan {s.conversation_id} · similarity {s.similarity.toFixed(3)}</li>)}</ul></details>
              </div>
            </li>
          ))}
        </ol>
        )}
      </section>
      <details className="neighbors" open>
        <summary><span className="eyebrow">// NEIGHBORHOOD DATA</span><h2>Similar conversations</h2></summary>
        <p className="meta">{neighbors.length} percakapan teratas dari {k} tetangga yang dipakai untuk voting. Judul tebal masuk Top-{recommendations.length}.</p>
        <ol className="neighbor-list">{neighbors.map((nb) => <li key={nb.conversation_id}><div className="nb-head">#{nb.rank} · similarity {nb.similarity.toFixed(3)} · conversation {nb.conversation_id}</div><NeighborContext text={nb.context} /><p className="nb-items">Film yang disarankan: {nb.items.map((title, i) => <Fragment key={`${title}-${i}`}>{i > 0 && ', '}{topTitles.has(title) ? <strong className="nb-hit">{title}</strong> : title}</Fragment>)}</p></li>)}</ol>
      </details>
    </div>
  )
}

export default function App() {
  const [query, setQuery] = useState('')
  const [kText, setKText] = useState(String(DEFAULT_K))
  const [nText, setNText] = useState(String(DEFAULT_N))
  const [phase, setPhase] = useState('idle')
  const [result, setResult] = useState(null)
  const [sentiment, setSentiment] = useState(null)
  const [error, setError] = useState('')
  const [preferences, setPreferences] = useState(loadPreferences)
  const [slow, setSlow] = useState(false)
  const [notice, setNotice] = useState(null)
  const controllerRef = useRef(null)
  const kError = validateInt(kText, 1, 200)
  const nError = validateInt(nText, 1, 50)
  const hasSettingsError = Boolean(kError || nError)
  const isDefaultSettings = kText === String(DEFAULT_K) && nText === String(DEFAULT_N)
  const wordCount = query.trim() === '' ? 0 : query.trim().split(/\s+/).length
  const isShortQuery = wordCount > 0 && wordCount < SHORT_QUERY_WORDS
  const loading = phase === 'loading'

  useEffect(() => {
  savePreferences(preferences)
}, [preferences])

  
async function submit(text, preferenceOverride = null) {
  if (!text.trim() || hasSettingsError) return

  const activePreferences = preferenceOverride ?? preferences
  // true = pengguna mengirim query sendiri (bukan hitung ulang dari tombol).
  const isNewQuery = preferenceOverride === null

  controllerRef.current?.abort()

  const controller = new AbortController()
  controllerRef.current = controller

  setPhase('loading')
  setError('')
  setSentiment(null)
  setSlow(false)
  setNotice(null)

  const slowTimer = window.setTimeout(
    () => setSlow(true),
    SLOW_HINT_MS
  )

  const sentimentPromise = requestSentiment(
    text,
    controller.signal
  ).catch(() => null)

  try {
    const send = (prefs) =>
      requestRecommendations(
        {
          query: text,
          k: Number.parseInt(kText, 10),
          n: Number.parseInt(nText, 10),
          excludedIds: getPreferenceIds(prefs.disliked),
          likedIds: getPreferenceIds(prefs.liked),
          automatic: prefs.automatic,
        },
        controller.signal
      )

    let used = activePreferences
    let data = await send(used)

    if (isNewQuery) {
      // Penolakan terbaru mengalahkan tombol Like yang lama.
      const liked = (data.detected_disliked_movies ?? []).reduce(
        (rest, movie) => updatePreferenceGroups(rest, movie, false),
        used.liked
      )

      if (getPreferenceIds(liked).length !== getPreferenceIds(used.liked).length) {
        used = { ...used, liked }
        data = await send(used)
      }
    }

    // Kalimat positif tidak membuka film tersembunyi secara diam-diam:
    // film tetap disembunyikan sampai pengguna menjawab tawaran.
    const praised = data.detected_liked_movies ?? []
    const pending = hiddenGroups(used).filter((movie) => overlaps(movie, praised))
    let heldAutomatic = []

    if (pending.length > 0) {
      heldAutomatic = used.automatic.filter((movie) => overlaps(movie, praised))
      data = await send({ ...used, disliked: [...used.disliked, ...pending] })
    }

    const sentimentResult = await sentimentPromise

    if (controller.signal.aborted) return

    const kept = (data.automatic_preferences ?? used.automatic).filter(
      (movie) => !overlaps(movie, heldAutomatic)
    )
    const after = { ...used, automatic: [...kept, ...heldAutomatic] }
    setPreferences(after)
    // `preferences` masih berisi keadaan sebelum permintaan ini.
    setNotice(buildNotice(preferences, after, data, text, isNewQuery, pending))
    setResult(data)
    setSentiment(sentimentResult)
    setPhase('done')

    window.setTimeout(() => {
      document
        .getElementById('results')
        ?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }, 80)
  } catch (err) {
    if (err.name === 'AbortError') return

    setError(err.message)
    setPhase('error')
  } finally {
    window.clearTimeout(slowTimer)

    if (controllerRef.current === controller) {
      setSlow(false)
    }
  }
}

function changePreference(movie, choice) {
  const next = {
    disliked: preferences.disliked,
    liked: preferences.liked,
    // Tombol selalu menggantikan penilaian otomatis untuk film itu.
    automatic: updatePreferenceGroups(preferences.automatic, movie, false),
  }

  if (choice === 'like') {
    next.disliked = updatePreferenceGroups(
      next.disliked,
      movie,
      false
    )
    next.liked = updatePreferenceGroups(
      next.liked,
      movie,
      true
    )
  } else if (choice === 'dislike') {
    next.liked = updatePreferenceGroups(
      next.liked,
      movie,
      false
    )
    next.disliked = updatePreferenceGroups(
      next.disliked,
      movie,
      true
    )
  } else if (choice === 'reset') {
    next.liked = updatePreferenceGroups(
      next.liked,
      movie,
      false
    )
    next.disliked = updatePreferenceGroups(
      next.disliked,
      movie,
      false
    )
  }

  setPreferences(next)
  setNotice(null)

  // Langsung hitung ulang menggunakan query yang sama.
  if (query.trim()) {
    submit(query, next)
  }
}

function resetPreference(movie) {
  changePreference(movie, 'reset')
}

function likeDetectedMovie(movie) {
  changePreference(movie, 'like')
}

  function newSession() {
  controllerRef.current?.abort()
  controllerRef.current = null

  setPreferences({ disliked: [], liked: [], automatic: [] })
  setQuery('')
  setResult(null)
  setSentiment(null)
  setError('')
  setSlow(false)
  setNotice(null)
  setPhase('idle')
}
  function handleSubmit(event) { event.preventDefault(); submit(query) }
  function handleExample(text) { setQuery(text); submit(text) }
  function resetSettings() { setKText(String(DEFAULT_K)); setNText(String(DEFAULT_N)) }

  return (
    <div className="site-shell" id="home">
      <div className="scanlines" aria-hidden="true" />
      <header className="topbar">
        <a className="brand" href="#home"><span className="brand-mark">C</span><span>CINE<span className="accent">MATCH</span><small>MOVIE DISCOVERY SYSTEM</small></span></a>
        <nav className="main-nav" aria-label="Navigasi utama"><a href="#home">HOME</a><a href="#how-it-works">HOW IT WORKS</a><a href="#discover">DISCOVER</a></nav>
        <span className="online-label"><i /> SYSTEM ONLINE</span>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy"><span className="eyebrow">[ CONVERSATIONAL MOVIE RECOMMENDER ]</span><h1>FIND YOUR NEXT<br /><span className="hero-highlight">MOVIE MATCH</span><span className="cursor">_</span></h1><p>Not sure what to watch? Describe the movie experience you want. Our neighborhood-based recommendation system will find your match.</p><a className="hero-cta" href="#discover">START DISCOVERING <span>↘</span></a></div>
          <div className="hero-art" aria-label="Ilustrasi layar bioskop retro"><div className="orbit orbit-one"/><div className="orbit orbit-two"/><div className="film-frame"><div className="film-screen"><span className="screen-star">✦</span><span className="screen-play">▶</span><span className="screen-caption">YOUR NEXT<br />FAVORITE FILM</span></div><div className="film-holes"><i/><i/><i/><i/><i/><i/></div></div><span className="art-tag tag-top">FIG. 01 / CINEMATCH</span><span className="art-tag tag-bottom">RECOMMENDATION ENGINE</span></div>
          <div className="hero-index">01 <span>/ 03</span></div>
        </section>

        <section className="stats-strip" aria-label="Informasi sistem"><div><strong>9,566</strong><span>TRAIN CONVERSATIONS</span></div><div><strong>90</strong><span>DEFAULT NEIGHBORS (K)</span></div><div><strong>10</strong><span>DEFAULT MOVIE RESULTS (N)</span></div><div><strong>NB<span className="accent">CRS</span></strong><span>RECOMMENDATION METHOD</span></div></section>

        <section className="discover-section section-block" id="discover">
          <div className="section-heading"><span className="eyebrow">// INTERACTIVE TERMINAL — 001</span><h2>Let's find your <span className="accent">match.</span></h2><p>Describe your ideal movie in English. Be as specific as you like.</p></div>
          <form className="terminal-panel" onSubmit={handleSubmit}>
            <div className="terminal-top"><div className="terminal-lights"><i/><i/><i/></div><span>CINEMATCH_TERMINAL.EXE</span><span className="terminal-version">V 1.0.0</span></div>
            <div className="terminal-content">
              <label htmlFor="query" className="field-label"><span className="prompt-symbol">&gt;_</span> MOVIE PREFERENCE INPUT <span className="lang-badge">ENGLISH ONLY</span></label>
              <textarea id="query" rows={4} maxLength={MAX_QUERY} value={query} onChange={(e) => setQuery(e.target.value)} placeholder="e.g. I'm looking for a thriller with a plot twist..." aria-describedby={isShortQuery ? 'short-query-hint' : undefined} />
              {isShortQuery && <p id="short-query-hint" className="field-hint">Query terlalu pendek (kurang dari {SHORT_QUERY_WORDS} kata). Tambahkan genre, suasana, atau film acuan.</p>}
              <div className="input-bottom"><span className="counter">{String(query.length).padStart(4, '0')} / {MAX_QUERY} CHARACTERS</span><button type="submit" className="primary" disabled={loading || hasSettingsError || !query.trim()}>{loading ? 'SEARCHING...' : 'RUN RECOMMENDATION'} <span>→</span></button></div>
              <div className="examples"><span className="examples-label">QUICK PROMPTS //</span>{EXAMPLES.map((text) => <button key={text} type="button" className="chip" disabled={loading || hasSettingsError} onClick={() => handleExample(text)}>{text}</button>)}</div>
              <div className="examples"><span className="examples-label">COBA SEMBUNYIKAN FILM //</span>{DISLIKE_EXAMPLES.map((text) => <button key={text} type="button" className="chip" disabled={loading || hasSettingsError} onClick={() => handleExample(text)}>{text}</button>)}</div>
              <div className="session-actions">
                <button
                  type="button"
                  className="link-button reset new-session-button"
                  onClick={newSession}
                  disabled={loading || (!query && !result && preferences.disliked.length === 0 && preferences.liked.length === 0 && preferences.automatic.length === 0)}
                >
                  ↺ MULAI SESI BARU
                </button>
              </div>
              <p className="field-hint help-text">Tulis dalam bahasa Inggris. Jika tidak menyukai sebuah film, sebutkan judulnya satu per satu (misalnya “I hated Get Out”); film itu disembunyikan selama sesi ini. Ketidaksukaan genre (“I hate horror”) belum ditangani.</p>
              <details className="advanced"><summary>ADVANCED CONFIGURATION <span>＋</span></summary><div className="advanced-fields"><label>k: NEIGHBOR COUNT (1–200)<input type="number" min="1" max="200" value={kText} onChange={(e) => setKText(e.target.value)} aria-invalid={kError ? 'true' : undefined}/>{kError && <span className="field-error">{kError}</span>}</label><label>N: MOVIE RESULTS (1–50)<input type="number" min="1" max="50" value={nText} onChange={(e) => setNText(e.target.value)} aria-invalid={nError ? 'true' : undefined}/>{nError && <span className="field-error">{nError}</span>}</label><button type="button" className="link-button reset" onClick={resetSettings} disabled={isDefaultSettings}>RESET DEFAULTS (K=90, N=10)</button></div></details>
            </div>
            <div className="terminal-bottom"><span><i/> READY TO PROCESS</span><span>POWERED BY NBCRS</span></div>
          </form>
          <div aria-live="polite" className="live-output">
            {phase === 'idle' && <HowItWorks/>}
            <PreferenceNotice
              notice={notice}
              onShow={resetPreference}
              onKeep={(movie) =>
                setNotice((current) => ({
                  ...current,
                  offers: current.offers.filter((offer) => offer.title !== movie.title),
                }))
              }
            />
            <PreferencePanel
              disliked={preferences.disliked}
              liked={preferences.liked}
              detected={preferences.automatic}
              onReset={resetPreference}
              onLikeDetected={likeDetectedMovie}
            />
            {loading && <p className="status"><span className="spinner"/> SCANNING NEIGHBORHOOD DATABASE...{slow && <span className="slow-hint"> Permintaan pertama yang memuat judul film bisa lebih lama karena model dimuat.</span>}</p>}
            {phase === 'error' && <div className="alert" role="alert"><strong>! SYSTEM ERROR</strong><br/>{error}</div>}
            {phase === 'done' && result.status !== 'ok' && <p className="status">{result.message}</p>}
            {phase === 'done' && result.status === 'ok' && (
              <Results
                result={result}
                sentiment={sentiment}
                preferences={{
                  liked: getPreferenceIds(preferences.liked),
                  disliked: getPreferenceIds(preferences.disliked),
                }}
                onPreferenceChange={changePreference}
              />
            )}
          </div>
        </section>

        <section className="method-section section-block"><div className="section-heading"><span className="eyebrow">// UNDER THE HOOD</span><h2>Powered by <span className="accent">NBCRS.</span></h2><p>A lightweight conversational recommendation prototype.</p></div><div className="method-grid"><article><span>01 / RETRIEVAL</span><h3>Semantic similarity</h3><p>Query direpresentasikan sebagai sentence embedding, lalu dibandingkan dengan konteks percakapan ReDial.</p></article><article><span>02 / NEIGHBORHOOD</span><h3>Top-K neighbors</h3><p>Sistem mengambil sejumlah percakapan dengan kemiripan tertinggi sebagai tetangga terdekat.</p></article><article><span>03 / VOTING</span><h3>Community picks</h3><p>Film diberi skor berdasarkan jumlah kemunculannya dalam percakapan tetangga, lalu diurutkan menjadi Top-N.</p></article></div></section>
      </main>

      <footer className="app-footer"><a className="footer-brand" href="#home">CINE<span className="accent">MATCH</span></a><p>CONVERSATIONAL MOVIE RECOMMENDATION SYSTEM · NBCRS PROTOTYPE</p><details><summary>ABOUT & LIMITATIONS</summary><p>Prototype ini hanya menerima query bahasa Inggris. Sistem mencocokkan kemiripan teks lalu menghitung suara, sehingga belum memahami konteks negasi secara penuh. Film yang kamu tulis tidak disukai disembunyikan hanya selama sesi ini (tidak memengaruhi pengguna lain); deteksinya memakai model sentimen yang dilatih dari tweet, jadi sarkasme, negasi, dan daftar film berkoma bisa terlewat atau keliru, judul sangat pendek (misalnya “It”) tidak dikenali, dan ketidaksukaan genre tidak ditangani. Fitur ini dinilai secara kualitatif dan tidak diklaim meningkatkan akurasi. Hasil bukan jaminan kecocokan film.</p></details><span className="copyright">© 2026 CINEMATCH / GROUP 8</span></footer>
    </div>
  )
}