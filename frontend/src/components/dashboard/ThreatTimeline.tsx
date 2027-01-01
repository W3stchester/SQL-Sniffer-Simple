import type { TimeseriesBucket } from '../../types'
import { Card, SectionHeader, Skeleton } from '../ui'

export default function ThreatTimeline({ timeseries }: { timeseries: TimeseriesBucket[] | null }) {
  const series = timeseries ?? []
  const max = Math.max(1, ...series.flatMap((point) => [point.attacks, point.normal]))
  const keys = [{ key: 'attacks', color: '#f43f5e' }, { key: 'normal', color: '#38bdf8' }] as const
  return (
    <section id="timeline" className="h-full">
      <Card className="h-full p-5">
        <SectionHeader eyebrow="Last 24 hours" title="Threat Timeline"
          subtitle="Hourly volume in UTC, including the partial hours at each end." />
        {!timeseries ? <Skeleton className="h-64 w-full" /> : (
          <>
            <div className="flex gap-4 text-xs text-slate-400">
              {keys.map(({ key, color }) => <span key={key} style={{ color }} className="capitalize">{key}</span>)}
            </div>
            <svg viewBox="0 0 400 100" preserveAspectRatio="none" className="mt-2 h-40 w-full" aria-hidden="true">
              {[20, 45, 70, 95].map((row) => (
                <line key={row} x1="2" x2="398" y1={row} y2={row} stroke="#374151" strokeWidth="0.5" />
              ))}
              {keys.map(({ key, color }) => {
                const points = series.map((point, index) =>
                  `${2 + (396 * index) / Math.max(1, series.length - 1)},${95 - (point[key] * 85) / max}`
                ).join(' ')
                return <polyline key={key} points={points} fill="none" stroke={color}
                  strokeWidth="2" vectorEffect="non-scaling-stroke" />
              })}
            </svg>
            <div className="mt-1 flex justify-between font-mono text-xs text-slate-400" aria-hidden="true">
              {series.filter((_, index) => index % 4 === 0).map((point) => <span key={point.bucket}>{point.hour}</span>)}
            </div>
            <details className="mt-3 text-xs text-slate-300">
              <summary>Hourly counts</summary>
              <table className="mt-2 w-full text-left tabular-nums">
                <thead><tr><th>UTC hour</th><th>Attacks</th><th>Normal</th></tr></thead>
                <tbody>
                  {series.map((point) => (
                    <tr key={point.bucket}><th scope="row">{point.bucket.slice(0, 10)} {point.hour}</th>
                      <td>{point.attacks}</td><td>{point.normal}</td></tr>
                  ))}
                </tbody>
              </table>
            </details>
          </>
        )}
      </Card>
    </section>
  )
}
