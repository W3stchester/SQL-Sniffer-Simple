import { ShieldAlert } from 'lucide-react'
import type { ByType } from '../../types'
import { Card, EmptyState, SectionHeader, Skeleton } from '../ui'

const palette = ['#38bdf8', '#818cf8', '#f59e0b', '#f43f5e', '#10b981', '#64748b', '#60a5fa', '#fb7185']

export default function AttackTypes({ data }: { data: ByType[] | null }) {
  const total = data?.reduce((sum, row) => sum + row.count, 0) ?? 0
  let offset = 0
  const slices = data?.map((row, index) => {
    const percent = total ? (row.count * 100) / total : 0
    const slice = { ...row, percent, offset, color: palette[index % palette.length] }
    offset += percent
    return slice
  })
  return (
    <section id="attacks" className="h-full">
      <Card className="h-full p-5">
        <SectionHeader eyebrow="Breakdown" title="Attack Types" subtitle="Category inferred from text patterns." />
        {!slices ? <Skeleton className="h-64 w-full" /> : !total ? (
          <EmptyState icon={<ShieldAlert className="h-7 w-7" />} title="No suspicious events yet" />
        ) : (
          <div className="flex flex-col items-center gap-4 sm:flex-row">
            <div className="relative h-36 w-36 shrink-0" aria-hidden="true">
              <svg viewBox="0 0 100 100" className="h-full w-full -rotate-90">
                {slices.map((slice) => (
                  <circle key={slice.type} cx="50" cy="50" r="39" pathLength="100" fill="none"
                    stroke={slice.color} strokeWidth="12" strokeDasharray={`${slice.percent} ${100 - slice.percent}`}
                    strokeDashoffset={-slice.offset}
                  />
                ))}
              </svg>
              <span className="absolute inset-0 grid place-items-center text-xl font-semibold">{total}</span>
            </div>
            <ul className="w-full min-w-0 space-y-2 text-xs">
              {slices.map((slice) => (
                <li key={slice.type} className="flex items-center gap-2">
                  <span className="h-2 w-2 shrink-0 rounded-sm" style={{ backgroundColor: slice.color }} aria-hidden="true" />
                  <span className="flex-1">{slice.type}</span>
                  <span className="font-mono text-slate-400">{slice.percent.toFixed(1)}%</span>
                  <span className="font-mono">{slice.count}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </Card>
    </section>
  )
}
