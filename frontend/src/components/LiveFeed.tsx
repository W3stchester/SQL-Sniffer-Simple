import { useMemo, useState } from 'react'
import { Inbox, Radio } from 'lucide-react'
import type { ScanEvent } from '../types'
import { absoluteTime, relativeTime, truncate } from '../lib/format'
import { Card, EmptyState, SectionHeader, Skeleton, VerdictBadge } from './ui'

type Filter = 'all' | 'Suspicious' | 'Normal'

export default function LiveFeed({
  events,
  ready,
  error,
}: {
  events: ScanEvent[] | null
  ready: boolean
  error: string | null
}) {
  const [filter, setFilter] = useState<Filter>('all')

  const filtered = useMemo(() => {
    if (!events) return []
    if (filter === 'all') return events
    return events.filter((e) => e.verdict === filter)
  }, [events, filter])

  return (
    <section id="feed">
      <Card className="p-5">
        <SectionHeader
          eyebrow="Real time"
          title="Live Detection Feed"
          subtitle="Auto-refreshing every 4 seconds - newest first."
          right={
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1.5 text-[12px] font-medium text-emerald-400">
                <Radio className="h-3.5 w-3.5" />
                Streaming
              </span>
              <div className="flex rounded-md border border-[rgba(148,163,184,0.18)] bg-[#0c1017] p-0.5 text-[12px]">
                {(['all', 'Suspicious', 'Normal'] as Filter[]).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setFilter(f)}
                    className={`rounded px-2.5 py-1 font-medium whitespace-nowrap transition ${
                      filter === f
                        ? 'bg-[#3b82f6] text-white'
                        : 'text-[#8b95a7] hover:text-[#f1f5f9]'
                    }`}
                  >
                    {f === 'all' ? 'All' : f}
                  </button>
                ))}
              </div>
            </div>
          }
        />

        {error && !ready && (
          <div className="mb-3 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[12px] text-amber-300">
            Connecting to backend…
          </div>
        )}

        {!ready && !events ? (
          <div className="space-y-2">
            {Array.from({ length: 6 }).map((_, i) => (
              <Skeleton key={i} className="h-16 w-full" />
            ))}
          </div>
        ) : filtered.length === 0 ? (
          <EmptyState
            icon={<Inbox className="h-7 w-7" />}
            title="No events to show"
            hint="Run a scan above to generate detections."
          />
        ) : (
          <div className="scroll-thin max-h-[30rem] space-y-2 overflow-y-auto pr-1">
            {filtered.map((e) => (
              <FeedRow key={e.id} event={e} />
            ))}
          </div>
        )}
      </Card>
    </section>
  )
}

function FeedRow({ event }: { event: ScanEvent }) {
  const isThreat = event.verdict === 'Suspicious'

  return (
    <div
      className={`rounded-md border p-3 transition-colors ${
        isThreat
          ? 'border-[rgba(244,63,94,0.25)] bg-rose-500/[0.04] hover:bg-rose-500/[0.08]'
          : 'border-[rgba(148,163,184,0.12)] bg-[#0c1017] hover:border-[rgba(148,163,184,0.24)]'
      }`}
    >
      <div className="flex flex-wrap items-center gap-2 text-[12px]">
        <VerdictBadge verdict={event.verdict} />
        {event.attack_type && (
          <span className="text-[#cbd5e1]">{event.attack_type}</span>
        )}
        <span
          className="ml-auto shrink-0 font-mono text-[11px] tabular-nums text-[#647084]"
          title={absoluteTime(event.ts)}
        >
          {relativeTime(event.ts)}
        </span>
      </div>

      <code className="mt-1.5 block break-all font-mono text-[12px] text-[#e2e8f0]">
        {truncate(event.query, 110)}
      </code>

      <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[11px] text-[#647084]">
        {event.method && event.path && (
          <span>
            {event.method} {event.path}
          </span>
        )}
        {event.method && event.path && <span aria-hidden="true">-</span>}
        <span className="tabular-nums">
          {(event.confidence * 100).toFixed(event.confidence < 0.01 ? 2 : 0)}%
          confidence
        </span>
      </div>
    </div>
  )
}
