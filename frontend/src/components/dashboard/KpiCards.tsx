import { Activity, Crosshair, ScanLine, ShieldCheck } from 'lucide-react'
import type { ReactNode } from 'react'
import type { StatsResponse } from '../../types'
import { thousands } from '../../lib/format'
import { Card, Skeleton } from '../ui'

interface KpiProps {
  stats: StatsResponse | null
}

export default function KpiCards({ stats }: KpiProps) {
  if (!stats) {
    return (
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        {Array.from({ length: 4 }).map((_, i) => (
          <Card key={i} className="p-[18px]">
            <Skeleton className="h-4 w-24" />
            <Skeleton className="mt-3 h-8 w-20" />
            <Skeleton className="mt-4 h-9 w-full" />
          </Card>
        ))}
      </div>
    )
  }

  const spark = stats.timeseries.map((t) => ({
    a: t.attacks,
    n: t.normal,
    total: t.attacks + t.normal,
    rate: t.attacks + t.normal ? (100 * t.attacks) / (t.attacks + t.normal) : 0,
  }))

  return (
    <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
      <Kpi
        icon={<ScanLine className="h-4 w-4 text-[#38bdf8]" />}
        valueColor="text-[#7dd3fc]"
        label="Requests Scanned"
        value={thousands(stats.totals.requests)}
        sub={`${thousands(stats.totals.normal)} normal - ${thousands(stats.totals.attacks)} flagged`}
        spark={spark}
        sparkKey="total"
        sparkColor="#38bdf8"
      />
      <Kpi
        icon={<Crosshair className="h-4 w-4 text-[#f43f5e]" />}
        valueColor="text-[#fda4af]"
        label="Attacks Detected"
        value={thousands(stats.totals.attacks)}
        sub={`${thousands(stats.last_24h.attacks)} in last 24h`}
        spark={spark}
        sparkKey="a"
        sparkColor="#f43f5e"
      />
      <Kpi
        icon={<ShieldCheck className="h-4 w-4 text-[#10b981]" />}
        valueColor="text-[#6ee7b7]"
        label="Normal Requests"
        value={thousands(stats.totals.normal)}
        sub={`${thousands(stats.last_24h.normal)} in last 24h`}
        spark={spark}
        sparkKey="n"
        sparkColor="#10b981"
      />
      <Kpi
        icon={<Activity className="h-4 w-4 text-[#f59e0b]" />}
        valueColor="text-[#fcd34d]"
        label="Attack Rate"
        value={`${stats.totals.attack_rate.toFixed(1)}%`}
        sub="of all inspected traffic"
        spark={spark}
        sparkKey="rate"
        sparkColor="#f59e0b"
      />
    </div>
  )
}

function Kpi({
  icon,
  valueColor,
  label,
  value,
  sub,
  spark,
  sparkKey,
  sparkColor,
}: {
  icon: ReactNode
  valueColor: string
  label: string
  value: string
  sub: string
  spark: Array<Record<string, number>>
  sparkKey: string
  sparkColor: string
}) {
  const values = spark.map((point) => point[sparkKey])
  const scale = Math.max(1, ...values)
  const points = values.map((value, index) =>
    `${(index * 100) / Math.max(1, values.length - 1)},${32 - (value * 30) / scale}`
  ).join(' ')
  return (
    <Card hover className="p-[18px]">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[12px] font-medium text-[#8b95a7]">{label}</div>
          <div
            className={`mt-1.5 font-mono text-[26px] font-bold leading-none tabular-nums ${valueColor}`}
          >
            {value}
          </div>
        </div>
        <span className="grid h-8 w-8 shrink-0 place-items-center rounded-md border border-[rgba(148,163,184,0.13)] bg-[#0c1017]">
          {icon}
        </span>
      </div>

      <div className="mt-2 truncate font-mono text-[11.5px] text-[#647084]">
        {sub}
      </div>

      <svg viewBox="0 0 100 34" preserveAspectRatio="none" aria-hidden="true" className="mt-3 h-9 w-full">
        <polyline points={points} fill="none" stroke={sparkColor} strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
      </svg>
    </Card>
  )
}
