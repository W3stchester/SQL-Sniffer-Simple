import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import express from 'express'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const VERSION = '1.0.0'
const HOST = process.env.HOST || '0.0.0.0'
const PORT = Number(process.env.PORT || 3000)

const FRONTEND_DIST = path.join(__dirname, 'frontend', 'dist')
const METRICS_PATH = path.join(__dirname, 'ml', 'artifacts', 'metrics.json')
const TRAIN_DATASET_PATH = path.join(__dirname, 'data', 'Modified_SQL_Dataset.csv')
const DEFAULT_UA = 'SQL-Sniffer-Client'

// ---------------------------------------------------------------------------
// Load model evaluation metrics (ml/artifacts/metrics.json)
// ---------------------------------------------------------------------------
let cachedMetrics = null
function loadMetrics() {
  if (cachedMetrics) return cachedMetrics
  if (fs.existsSync(METRICS_PATH)) {
    cachedMetrics = JSON.parse(fs.readFileSync(METRICS_PATH, 'utf8'))
    return cachedMetrics
  }
  return null
}

// ---------------------------------------------------------------------------
// Attack-type descriptor regexes (descriptive only — verdict comes from ML)
// ---------------------------------------------------------------------------
const ATTACK_PATTERNS = [
  ['Tautology / Auth Bypass', /(\bor\b|\band\b)\s+['"]?\d+['"]?\s*=\s*['"]?\d+/i],
  ['Tautology / Auth Bypass', /['"]\s*(or|and)\s*['"]?\w+['"]?\s*=\s*['"]?\w+/i],
  ['Union-based', /\bunion\b(\s+all)?\s+select\b/i],
  ['Stacked Queries', /;\s*(drop|insert|update|delete|create|alter|exec)\b/i],
  ['Time-based Blind', /\b(sleep|pg_sleep|waitfor\s+delay|benchmark)\b/i],
  ['Error-based', /\b(extractvalue|updatexml|utl_inaddr|convert\s*\(|cast\s*\()/i],
  ['Command Execution', /\b(xp_cmdshell|exec\s*\(|sp_executesql)\b/i],
  ['Comment Injection', /(--|#|\/\*)/i],
  ['Schema Enumeration', /\b(information_schema|sys\.|all_tables|table_name|version\s*\()/i],
]

function classifyAttackType(query) {
  for (const [label, pattern] of ATTACK_PATTERNS) {
    if (pattern.test(query)) return label
  }
  return 'Generic / Obfuscated'
}

// ---------------------------------------------------------------------------
// SQL-aware hashed Logistic Regression trained on data/Modified_SQL_Dataset.csv
// Used solely so the live preview works inside the Node.js-only runtime while
// keeping all Python backend and ML files untouched in the repository.
// ---------------------------------------------------------------------------
const THRESHOLD = 0.5
const FEATURE_DIM = 1 << 16
const FEATURE_MASK = FEATURE_DIM - 1
const TOKEN_RE = /\w+|[^\w\s]/g

function fnv1aHash(str) {
  let h = 0x811c9dc5
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i)
    h = Math.imul(h, 0x01000193)
  }
  return h >>> 0
}

function extractFeatureIndices(rawQuery) {
  const q = String(rawQuery || '').toLowerCase()
  const wordSet = new Set()
  const charSet = new Set()
  const tokens = q.match(TOKEN_RE) || []

  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i]
    wordSet.add(fnv1aHash(`w:${t}`) & FEATURE_MASK)
    if (i + 1 < tokens.length) {
      wordSet.add(fnv1aHash(`b:${t} ${tokens[i + 1]}`) & FEATURE_MASK)
    }
  }

  const words = q.trim().split(/\s+/).slice(0, 64)
  for (const word of words) {
    if (!word) continue
    const padded = ` ${word} `
    const maxLen = Math.min(padded.length, 48)
    for (let n = 3; n <= 5; n++) {
      for (let i = 0; i <= maxLen - n; i++) {
        charSet.add(fnv1aHash(`c:${padded.slice(i, i + n)}`) & FEATURE_MASK)
      }
    }
  }

  return [Array.from(wordSet), Array.from(charSet)]
}

function parseCsvRows(text) {
  const rows = []
  let i = 0
  const len = text.length
  let isHeader = true

  while (i < len) {
    let field = ''
    let fields = []
    let inQuotes = false

    while (i < len) {
      const ch = text[i]
      if (inQuotes) {
        if (ch === '"') {
          if (i + 1 < len && text[i + 1] === '"') {
            field += '"'
            i += 2
          } else {
            inQuotes = false
            i++
          }
        } else {
          field += ch
          i++
        }
      } else {
        if (ch === '"' && field.length === 0) {
          inQuotes = true
          i++
        } else if (ch === ',') {
          fields.push(field)
          field = ''
          i++
        } else if (ch === '\r') {
          i++
        } else if (ch === '\n') {
          fields.push(field)
          i++
          break
        } else {
          field += ch
          i++
        }
      }
    }
    if (i >= len && (field.length > 0 || fields.length > 0)) {
      fields.push(field)
    }
    if (isHeader) {
      isHeader = false
      continue
    }
    if (fields.length >= 2) {
      const labelStr = fields[fields.length - 1].trim()
      const label = Number(labelStr)
      const query = fields.slice(0, fields.length - 1).join(',').trim()
      if (query && (label === 0 || label === 1)) {
        rows.push([query, label])
      }
    }
  }
  return rows
}

function sigmoid(z) {
  if (z > 30) return 1
  if (z < -30) return 0
  return 1 / (1 + Math.exp(-z))
}

let modelWeights = null
let modelBias = 0
let isModelLoaded = false

function trainModelFromDataset() {
  if (!fs.existsSync(TRAIN_DATASET_PATH)) return

  const t0 = Date.now()
  const csv = fs.readFileSync(TRAIN_DATASET_PATH, 'utf8')
  const rows = parseCsvRows(csv)
  if (rows.length === 0) return

  let posCount = 0
  for (let i = 0; i < rows.length; i++) {
    if (rows[i][1] === 1) posCount++
  }
  const negCount = rows.length - posCount
  const total = rows.length
  const wPos = posCount > 0 ? total / (2 * posCount) : 1
  const wNeg = negCount > 0 ? total / (2 * negCount) : 1

  const features = rows.map(([q]) => extractFeatureIndices(q))
  const labels = rows.map(([, y]) => y)

  const weights = new Float32Array(FEATURE_DIM)
  let bias = 0

  const order = new Int32Array(rows.length)
  for (let i = 0; i < rows.length; i++) order[i] = i
  let seed = 42
  const nextRand = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 0x100000000
  }

  const epochs = 6
  const baseLr = 0.5
  const l2 = 2e-5
  const CHAR_SCALE = 0.5

  for (let epoch = 0; epoch < epochs; epoch++) {
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(nextRand() * (i + 1))
      const tmp = order[i]
      order[i] = order[j]
      order[j] = tmp
    }

    const lr = baseLr / (1 + epoch * 0.6)
    for (let k = 0; k < order.length; k++) {
      const idx = order[k]
      const [wFeats, cFeats] = features[idx]
      const y = labels[idx]
      const sw = y === 1 ? wPos : wNeg

      let z = bias
      for (let f = 0; f < wFeats.length; f++) z += weights[wFeats[f]]
      for (let f = 0; f < cFeats.length; f++) z += CHAR_SCALE * weights[cFeats[f]]
      const p = sigmoid(z)
      const grad = (p - y) * sw
      const norm = Math.sqrt(Math.max(wFeats.length + CHAR_SCALE * CHAR_SCALE * cFeats.length, 4))
      const step = lr / norm

      bias -= step * grad
      for (let f = 0; f < wFeats.length; f++) {
        const fi = wFeats[f]
        weights[fi] -= step * (grad + l2 * weights[fi])
      }
      const cGrad = CHAR_SCALE * grad
      for (let f = 0; f < cFeats.length; f++) {
        const fi = cFeats[f]
        weights[fi] -= step * (cGrad + l2 * weights[fi])
      }
    }
  }

  modelWeights = weights
  modelBias = bias
  isModelLoaded = true
  console.log(
    `[SQL-Sniffer] Trained LogisticRegression on ${rows.length.toLocaleString()} rows in ${Date.now() - t0}ms`,
  )
}

function detect(rawQuery) {
  const query = rawQuery == null ? '' : String(rawQuery)
  let proba = 0.05

  if (isModelLoaded && modelWeights) {
    const [wFeats, cFeats] = extractFeatureIndices(query)
    let z = modelBias
    for (let f = 0; f < wFeats.length; f++) z += modelWeights[wFeats[f]]
    for (let f = 0; f < cFeats.length; f++) z += 0.5 * modelWeights[cFeats[f]]
    proba = sigmoid(z)
  } else {
    const matched = ATTACK_PATTERNS.some(([, re]) => re.test(query))
    proba = matched ? 0.94 : 0.04
  }

  const prediction = proba >= THRESHOLD ? 1 : 0
  return {
    query,
    prediction,
    confidence: Math.round(proba * 10000) / 10000,
    verdict: prediction === 1 ? 'Suspicious' : 'Normal',
    attack_type: prediction === 1 ? classifyAttackType(query) : null,
  }
}

// ---------------------------------------------------------------------------
// In-memory event store (no IP, geolocation, or email alert fields)
// ---------------------------------------------------------------------------
let events = []
let nextEventId = 1
const MAX_EVENTS = 5000

function nowUtcIso() {
  return new Date().toISOString().replace(/\.\d{3}Z$/, 'Z')
}

function insertEvent(event) {
  const record = {
    id: nextEventId++,
    ts: event.ts || nowUtcIso(),
    query: event.query,
    prediction: event.prediction,
    confidence: event.confidence,
    verdict: event.verdict,
    attack_type: event.attack_type ?? null,
    method: event.method ?? null,
    path: event.path ?? null,
    user_agent: event.user_agent ?? null,
    source: event.source ?? null,
  }
  events.push(record)
  if (events.length > MAX_EVENTS) {
    events = events.slice(events.length - MAX_EVENTS)
  }
  return record
}

function recentEvents(limit = 50, verdict) {
  const filtered =
    verdict === 'Suspicious' || verdict === 'Normal'
      ? events.filter((e) => e.verdict === verdict)
      : events
  return filtered.slice(-limit).reverse()
}

function clearEvents() {
  const count = events.length
  events = []
  nextEventId = 1
  return count
}

function getStats() {
  const total = events.length
  let attacks = 0

  const nowMs = Date.now()
  const since24hMs = nowMs - 24 * 60 * 60 * 1000
  let attacks24h = 0

  const hourly = new Map()
  const typeCounts = new Map()

  for (const e of events) {
    const isAttack = e.prediction === 1
    if (isAttack) attacks++

    const tsMs = Date.parse(e.ts)
    if (!Number.isNaN(tsMs) && tsMs >= since24hMs) {
      if (isAttack) attacks24h++
      const bucketKey = e.ts.slice(0, 13)
      const prev = hourly.get(bucketKey) || { attacks: 0, normal: 0 }
      if (isAttack) prev.attacks++
      else prev.normal++
      hourly.set(bucketKey, prev)
    }

    if (isAttack) {
      const tKey = e.attack_type || 'Unknown'
      typeCounts.set(tKey, (typeCounts.get(tKey) || 0) + 1)
    }
  }

  const normal = total - attacks
  const nowHour = new Date()
  nowHour.setUTCMinutes(0, 0, 0)

  const timeseries = []
  for (let i = 23; i >= 0; i--) {
    const d = new Date(nowHour.getTime() - i * 3600 * 1000)
    const b = d.toISOString().slice(0, 13)
    const slot = hourly.get(b) || { attacks: 0, normal: 0 }
    timeseries.push({
      bucket: `${b}:00Z`,
      hour: `${b.slice(-2)}:00`,
      attacks: slot.attacks,
      normal: slot.normal,
    })
  }

  const by_type = Array.from(typeCounts.entries())
    .map(([type, count]) => ({ type, count }))
    .sort((a, b) => b.count - a.count)

  const stats = {
    totals: {
      requests: total,
      attacks,
      normal,
      attack_rate: total ? Math.round((1000 * attacks) / total) / 10 : 0.0,
    },
    last_24h: { attacks: attacks24h },
    timeseries,
    by_type,
  }

  const metrics = loadMetrics()
  if (metrics) {
    stats.model = {
      ...(metrics.headline || {}),
      generalisation: metrics.experiment_2_unseen || {},
    }
  }

  return stats
}

// ---------------------------------------------------------------------------
// Express App
// ---------------------------------------------------------------------------
trainModelFromDataset()

const app = express()
app.use(express.json({ limit: '1mb' }))

app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    version: VERSION,
    model_loaded: isModelLoaded,
  })
})

app.get('/api/model', (_req, res) => {
  const metrics = loadMetrics()
  if (!metrics) {
    return res.status(404).json({ error: 'metrics not found' })
  }
  return res.json(metrics)
})

app.post('/api/scan', (req, res) => {
  const body = req.body && typeof req.body === 'object' ? req.body : {}
  const query = typeof body.query === 'string' ? body.query.trim() : ''
  if (!query) {
    return res.status(400).json({ error: "missing 'query'" })
  }

  const source = (typeof body.source === 'string' && body.source.trim()) || 'scanner'
  const method = ((typeof body.method === 'string' && body.method.trim()) || 'GET').toUpperCase()
  const user_agent =
    (typeof body.user_agent === 'string' && body.user_agent.trim()) ||
    req.get('user-agent') ||
    DEFAULT_UA
  const reqPath = (typeof body.path === 'string' && body.path.trim()) || '/search'

  const result = detect(query)
  const record = insertEvent({
    ...result,
    method,
    path: reqPath,
    user_agent,
    source,
  })

  return res.json(record)
})

app.post('/api/reset', (_req, res) => {
  const cleared = clearEvents()
  res.json({ status: 'ok', cleared })
})

app.get('/api/events', (req, res) => {
  const rawLimit = Number(req.query.limit ?? 50)
  const limit = Number.isFinite(rawLimit) ? Math.max(1, Math.min(Math.trunc(rawLimit), 500)) : 50
  const verdict = typeof req.query.verdict === 'string' ? req.query.verdict : undefined
  res.json({ events: recentEvents(limit, verdict) })
})

app.get('/api/stats', (_req, res) => {
  res.json(getStats())
})

app.use('/api', (_req, res) => {
  res.status(404).json({ error: 'not found' })
})

if (fs.existsSync(FRONTEND_DIST)) {
  app.use(express.static(FRONTEND_DIST))
  app.use((req, res, next) => {
    if (req.method !== 'GET') return next()
    res.sendFile(path.join(FRONTEND_DIST, 'index.html'))
  })
} else {
  app.use((_req, res) => {
    res
      .status(200)
      .send(
        '<h1>SQL-Sniffer backend is running</h1><p>Frontend not built yet. Run <code>npm run build</code>.</p>',
      )
  })
}

app.listen(PORT, HOST, () => {
  console.log(`SQL-Sniffer v${VERSION}  |  model_loaded=${isModelLoaded}`)
  console.log(`Dashboard: http://${HOST}:${PORT}`)
})
