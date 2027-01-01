import type { EventsResponse, HealthResponse, ModelResponse, ScanEvent, StatsResponse, Verdict } from '../types'

type RecordValue = Record<string, unknown>
type Validator<T> = (data: unknown) => data is T

function object(value: unknown): value is RecordValue {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function number(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function numbers(value: unknown, keys: string[]): boolean {
  return object(value) && keys.every((key) => number(value[key]))
}

export function validEvent(value: unknown): value is ScanEvent {
  return object(value) && number(value.id) && typeof value.query === 'string' && typeof value.ts === 'string'
    && (value.prediction === 0 || value.prediction === 1)
    && (value.verdict === 'Suspicious' || value.verdict === 'Normal')
    && number(value.confidence) && value.confidence >= 0 && value.confidence <= 1
    && ['attack_type', 'method', 'path'].every((key) => value[key] === null || typeof value[key] === 'string')
}

function validHealth(value: unknown): value is HealthResponse {
  return object(value) && ['ok', 'degraded'].includes(String(value.status)) && typeof value.model_loaded === 'boolean'
}

function validStats(value: unknown): value is StatsResponse {
  return object(value)
    && numbers(value.totals, ['requests', 'attacks', 'normal', 'attack_rate'])
    && numbers(value.last_24h, ['attacks', 'normal'])
    && Array.isArray(value.timeseries) && value.timeseries.every((row: unknown) =>
      object(row) && typeof row.bucket === 'string' && typeof row.hour === 'string'
      && numbers(row, ['attacks', 'normal']))
    && Array.isArray(value.by_type) && value.by_type.every((row: unknown) =>
      object(row) && typeof row.type === 'string' && number(row.count))
}

const metricKeys = ['accuracy', 'precision', 'recall', 'f1']

function validExperiment(data: unknown): boolean {
  return object(data) && (data.status === 'unavailable' || (
    numbers(data, [...metricKeys, 'samples']) && numbers(data.confusion_matrix, ['tn', 'fp', 'fn', 'tp'])
  ))
}

export function validModel(value: unknown): value is ModelResponse {
  return object(value) && typeof value.model === 'string' && numbers(value.features, ['n_features'])
    && (value.headline === null || numbers(value.headline, metricKeys))
    && validExperiment(value.experiment_1) && validExperiment(value.experiment_2_unseen)
    && (value.experiment_2_grouped === undefined || validExperiment(value.experiment_2_grouped))
}

async function json<T>(path: string, validate: Validator<T>, opts: RequestInit = {}, acceptDegraded = false) {
  const controller = new AbortController()
  const signal = opts.signal
  const cancel = () => controller.abort(signal?.reason)
  if (signal?.aborted) cancel()
  signal?.addEventListener('abort', cancel, { once: true })
  const timer = window.setTimeout(() => controller.abort(new Error('Request timed out')), 9000)
  try {
    const response = await fetch(`./api/${path}`, {
      ...opts,
      signal: controller.signal,
      headers: { ...opts.headers, Accept: 'application/json' },
    })
    const payload: unknown = response.headers.get('content-type')?.includes('application/json')
      ? await response.json() : null
    if (!response.ok && !(acceptDegraded && response.status === 503 && validate(payload))) {
      throw new Error(object(payload) && typeof payload.error === 'string' ? payload.error
        : `Backend request failed (${response.status})`)
    }
    if (!validate(payload)) throw new Error('Backend returned an unexpected response')
    return payload
  } finally {
    window.clearTimeout(timer)
    signal?.removeEventListener('abort', cancel)
  }
}

export const getHealth = (signal?: AbortSignal) => json('health', validHealth, { signal }, true)
export const getModel = (signal?: AbortSignal) => json('model', validModel, { signal })
export const getStats = (signal?: AbortSignal) => json('stats', validStats, { signal })

export function getEvents(verdict: Verdict | null, signal?: AbortSignal) {
  const params = new URLSearchParams({ limit: '50' })
  if (verdict) params.set('verdict', verdict)
  return json(`events?${params}`, (data): data is EventsResponse =>
    object(data) && Array.isArray(data.events) && data.events.every(validEvent), { signal })
}

export const postReset = () => json('reset', (data): data is { cleared: number } =>
  object(data) && data.status === 'ok' && number(data.cleared), { method: 'POST' })

export const postScan = (query: string, signal: AbortSignal) => json('scan', validEvent, {
  method: 'POST', signal, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query }),
})
