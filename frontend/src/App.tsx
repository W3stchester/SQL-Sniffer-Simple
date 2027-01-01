import { lazy, Suspense, useCallback, useState } from 'react'
import { getEvents, getHealth, getModel, getStats, postReset } from './lib/api'
import { usePolling } from './lib/usePolling'
import { Sidebar, Topbar, useNavState } from './components/layout/Navbar'
import Scanner from './components/dashboard/Scanner'
import LiveFeed from './components/dashboard/LiveFeed'
import ModelPerformance from './components/dashboard/ModelPerformance'
import Footer from './components/layout/Footer'
import type { Verdict } from './types'
import { Card, EmptyState, Skeleton } from './components/ui'

const KpiCards = lazy(() => import('./components/dashboard/KpiCards'))
const ThreatTimeline = lazy(() => import('./components/dashboard/ThreatTimeline'))
const AttackTypes = lazy(() => import('./components/dashboard/AttackTypes'))

export default function App() {
  const [filter, setFilter] = useState<Verdict | null>(null)
  const health = usePolling(getHealth, 10000)
  const stats = usePolling(getStats, 4000)
  const events = usePolling(
    useCallback((signal: AbortSignal) => getEvents(filter, signal), [filter]),
    4000,
  )
  const model = usePolling(getModel, 30000)
  const online = health.data?.status === 'ok' && !health.error
  const { activeId, setActiveId, menuOpen, setMenuOpen } = useNavState('app-scroll')

  const [resetCount, setResetCount] = useState(0)

  // Force-refresh stats + events immediately after a manual scan.
  const handleScanned = useCallback(() => {
    stats.refresh()
    events.refresh()
  }, [stats, events])

  // Clear all recorded detections, then reset UI state and data like a page reload.
  const handleReset = useCallback(async () => {
    await postReset()
    setResetCount((c) => c + 1)
    setFilter(null)
    stats.clear()
    events.clear()
    setActiveId('scanner')
    document.getElementById('app-scroll')?.scrollTo({ top: 0 })
    health.refresh()
    stats.refresh()
    events.refresh()
    model.refresh()
  }, [health, stats, events, model, setActiveId])

  return (
    <div className="app-bg flex h-dvh w-full flex-col overflow-hidden">
      <Topbar
        activeId={activeId}
        setActiveId={setActiveId}
        menuOpen={menuOpen}
        setMenuOpen={setMenuOpen}
        onReset={handleReset}
        resetDisabled={!stats.data || !!stats.error}
      />

      <div className="relative flex min-h-0 flex-1 overflow-hidden">
        <Sidebar
          health={health.data}
          healthError={health.error}
          activeId={activeId}
          setActiveId={setActiveId}
          menuOpen={menuOpen}
          setMenuOpen={setMenuOpen}
        />

        <div
          id="app-scroll"
          className="min-w-0 flex-1 overflow-y-auto scroll-smooth scroll-thin overscroll-y-contain"
        >
          <main
            id="top"
            className="mx-auto flex w-full max-w-[1440px] flex-col gap-5 px-4 py-6 sm:px-6 lg:px-8"
          >
            <Scanner
              key={`scanner-${resetCount}`}
              model={model.data}
              onScanned={handleScanned}
              disabled={!online}
            />

            {!stats.data && stats.error ? (
              <section id="overview"><Card><EmptyState title="Traffic statistics unavailable" hint={stats.error} /></Card></section>
            ) : (
              <Suspense fallback={<Skeleton className="h-48" />}>
                <section id="overview">
                  {stats.error && <p role="status">Showing the last available traffic statistics.</p>}
                  <KpiCards stats={stats.data} />
                </section>
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
                  <div className="lg:col-span-3">
                    <ThreatTimeline timeseries={stats.data?.timeseries ?? null} />
                  </div>
                  <div className="lg:col-span-2">
                    <AttackTypes data={stats.data?.by_type ?? null} />
                  </div>
                </div>
              </Suspense>
            )}

            <LiveFeed
              key={`feed-${resetCount}`}
              events={events.data?.events ?? null}
              error={events.error}
              filter={filter}
              onFilter={(next) => { events.clear(); setFilter(next); events.refresh() }}
            />

            <ModelPerformance model={model.data} error={model.error} />
          </main>
        </div>
      </div>

      <Footer model={model.data} />
    </div>
  )
}
