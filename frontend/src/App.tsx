import { useCallback, useState } from 'react'
import { getEvents, getHealth, getModel, getStats, postReset } from './lib/api'
import { usePolling } from './lib/usePolling'
import { Sidebar, Topbar, useNavState } from './components/Navbar'
import Scanner from './components/Scanner'
import KpiCards from './components/KpiCards'
import ThreatTimeline from './components/ThreatTimeline'
import AttackTypes from './components/AttackTypes'
import LiveFeed from './components/LiveFeed'
import ModelPerformance from './components/ModelPerformance'
import Footer from './components/Footer'

export default function App() {
  // Live polling: stats + events every 4s, health every 10s. Model loads once + on reset.
  const health = usePolling(getHealth, 10000)
  const stats = usePolling(getStats, 4000)
  const events = usePolling(
    useCallback((signal: AbortSignal) => getEvents(50, undefined, signal), []),
    4000,
  )
  const model = usePolling(getModel, 0)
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
            />

            <section id="overview">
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

            <LiveFeed
              key={`feed-${resetCount}`}
              events={events.data?.events ?? null}
              ready={events.ready}
              error={events.error}
            />

            <ModelPerformance model={model.data} />
          </main>
        </div>
      </div>

      <Footer health={health.data} model={model.data} />
    </div>
  )
}
