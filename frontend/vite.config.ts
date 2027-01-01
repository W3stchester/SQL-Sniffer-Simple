import { fileURLToPath } from 'node:url'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => {
  const root = fileURLToPath(new URL('..', import.meta.url))
  const env = { ...loadEnv(mode, root, ''), ...process.env }
  const port = Number(env.PORT || 5000)
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('PORT must be an integer between 1 and 65535')
  }
  const proxy = {
    '/api': {
      target: env.SQL_SNIFFER_API_URL || `http://127.0.0.1:${port}`,
      timeout: 12000,
      proxyTimeout: 10000,
    },
  }
  return {
    plugins: [react()],
    base: './',
    server: { port: 3000, proxy },
    preview: { proxy },
  }
})
