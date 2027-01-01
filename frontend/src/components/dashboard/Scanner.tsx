import { useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  Loader2,
  Search,
  ShieldCheck,
  Target,
} from 'lucide-react'
import { postScan } from '../../lib/api'
import type { ModelResponse, ScanEvent } from '../../types'
import { absoluteTime, clamp, thousands } from '../../lib/format'
import { VerdictBadge } from '../ui'

const EXAMPLES: { label: string; payload: string; malicious: boolean }[] = [
  { label: "admin' OR '1'='1", payload: "admin' OR '1'='1", malicious: true },
  {
    label: 'UNION SELECT credentials',
    payload: 'UNION SELECT username,password FROM users--',
    malicious: true,
  },
  { label: "pg_sleep(10) blind", payload: "' OR pg_sleep(10)--", malicious: true },
  {
    label: '1; DROP TABLE users--',
    payload: '1; DROP TABLE users--',
    malicious: true,
  },
  { label: 'blue running shoes', payload: 'blue running shoes', malicious: false },
  {
    label: 'wireless headphones',
    payload: 'best wireless headphones under 100',
    malicious: false,
  },
]

export default function Scanner({
  model,
  onScanned,
  disabled,
}: {
  model: ModelResponse | null
  onScanned?: () => void
  disabled: boolean
}) {
  const [query, setQuery] = useState('')
  const [result, setResult] = useState<ScanEvent | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const request = useRef<AbortController | null>(null)
  useEffect(() => () => request.current?.abort(), [])

  const trainRows = model?.datasets?.train?.rows
  const evalRows = model?.datasets?.eval?.rows
  const sampleNote =
    trainRows && evalRows
      ? `trained on ${thousands(trainRows)} samples and evaluated on ${thousands(evalRows)} samples`
      : trainRows
        ? `trained on ${thousands(trainRows)} samples`
        : 'trained on labeled SQL queries'

  async function analyze(payload?: string) {
    const q = (payload ?? query).trim()
    if (!q || disabled || request.current) return
    const controller = new AbortController()
    request.current = controller
    if (payload) setQuery(payload)
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const event = await postScan(q, controller.signal)
      if (controller.signal.aborted) return
      setResult(event)
      onScanned?.()
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message || 'Scan failed')
    } finally {
      if (!controller.signal.aborted) setLoading(false)
      request.current = null
    }
  }

  return (
    <section id="scanner" className="space-y-4">
      <div>
        <h1 className="text-[22px] font-bold tracking-[-0.03em] text-[#f1f5f9] sm:text-[26px]">
          SQL Injection Detection
        </h1>
        <p className="mt-1 max-w-2xl text-[13.5px] leading-[1.5] text-[#8b95a7]">
          Inspect queries in real time with{' '}
          {model?.model ? `a ${model.model} classifier` : 'a classifier'}{' '}
          {sampleNote} to flag tautologies, UNION attacks, time-based blind
          probes, and more.
        </p>
      </div>

      <div className="panel p-4 sm:p-5">
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <div className="flex flex-1 items-center rounded-md border border-[rgba(148,163,184,0.24)] bg-[#0c1017] focus-within:border-[rgba(59,130,246,0.65)]">
            <Search className="ml-3 h-4 w-4 shrink-0 text-[#8b95a7]" />
            <input
              aria-label="SQL query or payload"
              value={query}
              disabled={loading}
              maxLength={8192}
              onChange={(e) => { setQuery(e.target.value); setResult(null); setError(null) }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void analyze()
              }}
              placeholder="Paste a SQL query or payload…"
              spellCheck={false}
              autoComplete="off"
              className="h-10 w-full bg-transparent px-3 font-mono text-[13px] text-[#f1f5f9] placeholder:text-[#647084] outline-none"
            />
          </div>
          <button
            type="button"
            onClick={() => void analyze()}
            disabled={disabled || loading || !query.trim()}
            className="inline-flex h-10 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-md border border-[rgba(147,197,253,0.25)] bg-[#3b82f6] px-5 text-[13px] font-semibold text-white transition hover:bg-[#2563eb] disabled:cursor-not-allowed disabled:opacity-45"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Target className="h-4 w-4" />
            )}
            <span>{loading ? 'Analyzing…' : 'Analyze'}</span>
          </button>
        </div>

        {/* Sample payload triggers */}
        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[11.5px] font-medium text-[#647084]">
            Samples:
          </span>
          {EXAMPLES.map((ex) => (
            <button
              type="button"
              key={ex.payload}
              onClick={() => void analyze(ex.payload)}
              disabled={disabled || loading}
              className={`whitespace-nowrap rounded border px-2.5 py-1 font-mono text-[11px] transition ${
                ex.malicious
                  ? 'border-[rgba(244,63,94,0.25)] bg-rose-500/[0.07] text-rose-300 hover:bg-rose-500/15'
                  : 'border-[rgba(16,185,129,0.25)] bg-emerald-500/[0.07] text-emerald-300 hover:bg-emerald-500/15'
              }`}
            >
              {ex.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-md border border-[rgba(244,63,94,0.32)] bg-rose-500/10 px-4 py-3 text-[13px] text-rose-300"
        >
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {result && <ResultCard event={result} />}
    </section>
  )
}

function ResultCard({ event }: { event: ScanEvent }) {
  const isThreat = event.verdict === 'Suspicious'
  const pct = clamp(event.confidence * 100)

  return (
    <div
      key={event.id}
      className={`panel p-5 ${
        isThreat
          ? 'border-[rgba(244,63,94,0.35)] bg-[#16141d]'
          : 'border-[rgba(16,185,129,0.32)] bg-[#11191a]'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex items-center gap-3">
          <span
            className={`grid h-10 w-10 shrink-0 place-items-center rounded-md ${
              isThreat
                ? 'bg-rose-500/15 text-rose-400'
                : 'bg-emerald-500/15 text-emerald-400'
            }`}
          >
            {isThreat ? (
              <AlertTriangle className="h-5 w-5" />
            ) : (
              <ShieldCheck className="h-5 w-5" />
            )}
          </span>
          <div>
            <VerdictBadge verdict={event.verdict} size="lg" />
            <div className="mt-1 text-[12.5px] text-[#8b95a7]">
              {isThreat
                ? event.attack_type ?? 'Potential injection'
                : 'No injection signature detected'}
            </div>
          </div>
        </div>

        <div className="text-right">
          <div className="font-mono text-2xl font-bold tabular-nums text-[#f1f5f9]">
            {pct.toFixed(pct < 1 ? 2 : 1)}
            <span className="ml-0.5 text-sm font-medium text-[#8b95a7]">%</span>
          </div>
          <div className="text-[11px] font-medium text-[#647084]">
            Attack score
          </div>
        </div>
      </div>

      {/* Confidence bar */}
      <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-slate-400/10">
        <div
          className={`h-full rounded-full transition-all duration-300 ${
            isThreat ? 'bg-[#f43f5e]' : 'bg-[#10b981]'
          }`}
          style={{ width: `${Math.max(pct, 2)}%` }}
        />
      </div>

      {/* Inspected payload */}
      <div className="mt-4 rounded-md border border-[rgba(148,163,184,0.13)] bg-[#0c1017] p-3">
        <div className="mb-1 text-[11px] font-medium text-[#647084]">
          Inspected payload
        </div>
        <code className="block break-all font-mono text-[12.5px] text-[#e2e8f0]">
          {event.query}
        </code>
      </div>

      {/* Metadata without IP / geo */}
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] text-[#8b95a7]">
        {event.method && event.path && (
          <span className="font-mono">
            {event.method} {event.path}
          </span>
        )}
        <span title={absoluteTime(event.ts)} className="ml-auto text-[#647084]">
          just now
        </span>
      </div>
    </div>
  )
}
