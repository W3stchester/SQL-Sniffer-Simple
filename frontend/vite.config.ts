import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type Plugin } from 'vite'
import react from '@vitejs/plugin-react'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const METRICS_PATH = path.resolve(__dirname, '..', 'ml', 'artifacts', 'metrics.json')
const BACKEND_HOST = '127.0.0.1'
const BACKEND_PORT = 5000

function readMetrics(): Record<string, unknown> | null {
  try {
    if (fs.existsSync(METRICS_PATH)) {
      return JSON.parse(fs.readFileSync(METRICS_PATH, 'utf8')) as Record<string, unknown>
    }
  } catch {
    // ignore malformed metrics file
  }
  return null
}

function emptyTimeseries() {
  const now = new Date()
  now.setUTCMinutes(0, 0, 0)
  const out = []
  for (let i = 23; i >= 0; i--) {
    const d = new Date(now.getTime() - i * 3600 * 1000)
    const b = d.toISOString().slice(0, 13)
    out.push({
      bucket: `${b}:00Z`,
      hour: `${b.slice(-2)}:00`,
      attacks: 0,
      normal: 0,
    })
  }
  return out
}

function sendJson(res: http.ServerResponse, status: number, body: unknown) {
  if (res.headersSent || res.writableEnded) return
  res.statusCode = status
  res.setHeader('Content-Type', 'application/json')
  res.end(JSON.stringify(body))
}

function handleBackendOffline(
  method: string,
  pathname: string,
  res: http.ServerResponse,
) {
  if (method === 'GET' && pathname === '/api/health') {
    return sendJson(res, 200, {
      status: 'offline',
      version: '1.0.0',
      model_loaded: false,
    })
  }
  if (method === 'GET' && pathname === '/api/model') {
    const metrics = readMetrics()
    if (metrics) return sendJson(res, 200, metrics)
    return sendJson(res, 404, { error: 'metrics not found' })
  }
  if (method === 'GET' && pathname === '/api/stats') {
    const metrics = readMetrics()
    const headline = (metrics?.headline as Record<string, number> | undefined) ?? {
      accuracy: 0,
      precision: 0,
      recall: 0,
      f1: 0,
    }
    return sendJson(res, 200, {
      totals: { requests: 0, attacks: 0, normal: 0, attack_rate: 0 },
      last_24h: { attacks: 0 },
      timeseries: emptyTimeseries(),
      by_type: [],
      model: headline,
    })
  }
  if (method === 'GET' && pathname === '/api/events') {
    return sendJson(res, 200, { events: [] })
  }
  if (method === 'POST' && pathname === '/api/reset') {
    return sendJson(res, 200, { status: 'ok', cleared: 0 })
  }
  if (method === 'POST' && pathname === '/api/scan') {
    return sendJson(res, 503, {
      error:
        'Python backend is not running on http://127.0.0.1:5000. Run `python backend/app.py` to scan queries.',
    })
  }
  return sendJson(res, 503, { error: 'Python backend is offline' })
}

/**
 * Proxies /api/* requests to the Python Flask backend on 127.0.0.1:5000.
 * When the Python backend isn't running (e.g. in a Node-only preview), returns
 * quiet JSON offline responses instead of spamming ECONNREFUSED proxy errors.
 */
function pythonApiProxy(): Plugin {
  return {
    name: 'python-api-proxy',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = req.url ?? ''
        if (!url.startsWith('/api/')) return next()

        const pathname = url.split('?')[0]
        const method = (req.method ?? 'GET').toUpperCase()
        const proxyReq = http.request(
          {
            hostname: BACKEND_HOST,
            port: BACKEND_PORT,
            path: url,
            method,
            headers: {
              ...req.headers,
              host: `${BACKEND_HOST}:${BACKEND_PORT}`,
            },
          },
          (proxyRes) => {
            if (res.headersSent) return
            res.writeHead(proxyRes.statusCode ?? 200, proxyRes.headers)
            proxyRes.pipe(res)
          },
        )

        proxyReq.on('error', () => {
          handleBackendOffline(method, pathname, res)
        })

        req.pipe(proxyReq)
      })
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), pythonApiProxy()],
  // Relative base so Flask can serve the built assets from any mount point.
  base: './',
  server: {
    host: '0.0.0.0',
    port: 3000,
    allowedHosts: true,
  },
  build: {
    rollupOptions: {
      output: {
        // Split heavy vendors into their own chunks for better caching and
        // to keep the main bundle lean (charts/d3 are the bulk of the weight).
        manualChunks(id) {
          if (id.includes('node_modules')) {
            if (
              id.includes('recharts') ||
              id.includes('/d3-') ||
              id.includes('victory-vendor')
            ) {
              return 'charts'
            }
            return 'vendor'
          }
        },
      },
    },
  },
})
