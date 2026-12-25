import { Activity, Crosshair, Gauge, ScanLine } from 'lucide-react'
import type { ReactNode } from 'react'
import { Area, AreaChart, ResponsiveContainer } from 'recharts'
import type { StatsResponse } from '../types'
import { thousands } from '../lib/format'
import { Card, Skeleton } from './ui'

interface KpiProps {
  stats: StatsResponse | null
  modelAccuracy: number | null
}

export default function KpiCards({ stats, modelAccuracy }: KpiProps) {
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
  }))

  return (
    <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
      <Kpi
        icon={<ScanLine className="h-4 w-4 text-[#38bdf8]" />}
        valueColor="text-[#7dd3fc]"
        label="Requests Scanned"
        value={thousands(stats.totals.requests)}
        sub={`${thousands(stats.totals.normal)} normal · ${thousands(stats.totals.attacks)} flagged`}
        spark={spark}
        sparkKey="total"
        sparkColor="#38bdf8"
        gradId="spark-analyzed"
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
        gradId="spark-attacks"
      />
      <Kpi
        icon={<Activity className="h-4 w-4 text-[#f59e0b]" />}
        valueColor="text-[#fcd34d]"
        label="Attack Rate"
        value={`${stats.totals.attack_rate.toFixed(1)}%`}
        sub="of all inspected traffic"
        spark={spark}
        sparkKey="a"
        sparkColor="#f59e0b"
        gradId="spark-rate"
      />
      <Kpi
        icon={<Gauge className="h-4 w-4 text-[#10b981]" />}
        valueColor="text-[#6ee7b7]"
        label="Accuracy on Unseen Data"
        value={`${(modelAccuracy ?? stats.model.accuracy).toFixed(2)}%`}
        sub={`F1 ${stats.model.f1.toFixed(1)} · P ${stats.model.precision.toFixed(1)}`}
        spark={spark}
        sparkKey="n"
        sparkColor="#10b981"
        gradId="spark-accuracy"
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
  gradId,
}: {
  icon: ReactNode
  valueColor: string
  label: string
  value: string
  sub: string
  spark: Array<Record<string, number>>
  sparkKey: string
  sparkColor: string
  gradId: string
}) {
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

      <div className="mt-3 h-9">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={spark} margin={{ top: 2, right: 0, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={sparkColor} stopOpacity={0.32} />
                <stop offset="100%" stopColor={sparkColor} stopOpacity={0} />
              </linearGradient>
            </defs>
            <Area
              type="monotone"
              dataKey={sparkKey}
              stroke={sparkColor}
              strokeWidth={1.75}
              fill={`url(#${gradId})`}
              isAnimationActive={false}
              dot={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}
