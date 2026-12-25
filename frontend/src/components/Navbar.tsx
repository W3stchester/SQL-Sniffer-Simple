import { useState } from 'react'
import {
  Activity,
  BrainCircuit,
  LayoutDashboard,
  List,
  Menu,
  RotateCcw,
  Search,
  Server,
  Shield,
  X,
} from 'lucide-react'
import type { HealthResponse } from '../types'
import { ConfirmModal } from './ui'

const NAV_LINKS = [
  { href: '#scanner', id: 'scanner', label: 'Scanner', icon: Search },
  { href: '#overview', id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { href: '#timeline', id: 'timeline', label: 'Timeline', icon: Activity },
  { href: '#feed', id: 'feed', label: 'Live Feed', icon: List },
  { href: '#model', id: 'model', label: 'Model', icon: BrainCircuit },
]

export default function Navbar({
  health,
  healthError,
  onReset,
}: {
  health: HealthResponse | null
  healthError: string | null
  onReset: () => Promise<void>
}) {
  const online = !!health && health.status === 'ok' && !healthError
  const [activeId, setActiveId] = useState('scanner')
  const [menuOpen, setMenuOpen] = useState(false)
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [resetError, setResetError] = useState<string | null>(null)

  const activeLabel = NAV_LINKS.find((l) => l.id === activeId)?.label ?? 'Dashboard'

  const handleConfirmReset = async () => {
    if (busy) return
    setBusy(true)
    setResetError(null)
    try {
      await onReset()
      setConfirmOpen(false)
    } catch (err) {
      setResetError((err as Error).message || 'Reset failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      {/* Sticky 56px Topbar */}
      <header className="sticky top-0 z-30 col-span-full flex h-14 items-center justify-between gap-6 border-b border-[rgba(148,163,184,0.13)] bg-[#0e121a]/90 px-5 backdrop-blur-md">
        <div className="flex min-w-0 items-center gap-3">
          <button
            type="button"
            onClick={() => setMenuOpen((o) => !o)}
            aria-label="Toggle navigation"
            aria-expanded={menuOpen}
            className="grid h-8 w-8 place-items-center rounded-md border border-transparent text-[#8b95a7] transition hover:border-[rgba(148,163,184,0.13)] hover:bg-[#171d29] hover:text-[#f1f5f9] lg:hidden"
          >
            {menuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>

          <a
            href="#top"
            onClick={() => setActiveId('scanner')}
            className="inline-flex shrink-0 items-center gap-2.5 whitespace-nowrap text-[15px] font-bold tracking-[-0.025em] text-[#f1f5f9]"
          >
            <span className="grid h-[30px] w-[30px] place-items-center rounded-md bg-[#3b82f6] text-white">
              <Shield className="h-4 w-4" strokeWidth={2.2} />
            </span>
            <span>
              SQL<span className="font-semibold text-[#93c5fd]">-Sniffer</span>
            </span>
          </a>

          <span
            className="hidden h-5 w-px shrink-0 bg-[rgba(148,163,184,0.24)] sm:block"
            aria-hidden="true"
          />
          <div className="hidden items-center gap-1.5 truncate text-[13px] text-[#8b95a7] sm:flex">
            <span>Workspace</span>
            <span aria-hidden="true">/</span>
            <strong className="font-semibold text-[#f1f5f9]">{activeLabel}</strong>
          </div>
        </div>

        <button
          type="button"
          onClick={() => {
            setResetError(null)
            setConfirmOpen(true)
          }}
          disabled={busy}
          title="Clear all recorded detections"
          className="inline-flex min-h-[34px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md border border-[rgba(148,163,184,0.24)] bg-[#171d29] px-3 text-[12.5px] font-semibold text-[#cbd5e1] transition hover:border-[rgba(244,63,94,0.45)] hover:bg-rose-500/10 hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RotateCcw className={`h-3.5 w-3.5 ${busy ? 'animate-spin' : ''}`} />
          <span>{busy ? 'Resetting…' : 'Reset'}</span>
        </button>
      </header>

      {/* Mobile backdrop */}
      {menuOpen && (
        <div
          className="fixed inset-0 z-20 bg-black/60 backdrop-blur-[2px] lg:hidden"
          onClick={() => setMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* 248px Enterprise Left Sidebar */}
      <aside
        className={`fixed bottom-0 left-0 top-14 z-30 flex w-[248px] flex-col justify-between gap-3.5 border-r border-[rgba(148,163,184,0.13)] bg-[#0e121a] px-3 pb-3.5 pt-4 transition-transform duration-200 lg:sticky lg:top-14 lg:z-10 lg:h-[calc(100dvh-56px)] lg:translate-x-0 ${
          menuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="min-h-0 flex-1 overflow-y-auto scroll-thin">
          <p className="px-2.5 pb-2 pt-1 text-[11px] font-semibold tracking-[0.04em] text-[#647084]">
            Workspace
          </p>
          <nav className="flex flex-col gap-0.5" aria-label="Workspace sections">
            {NAV_LINKS.map(({ href, id, label, icon: Icon }) => {
              const active = activeId === id
              return (
                <a
                  key={id}
                  href={href}
                  onClick={() => {
                    setActiveId(id)
                    setMenuOpen(false)
                  }}
                  className={`flex min-h-[38px] w-full items-center gap-2.5 whitespace-nowrap rounded-md px-2.5 text-left text-[13.5px] transition ${
                    active
                      ? 'bg-[#171d29] font-semibold text-[#f1f5f9]'
                      : 'font-medium text-[#8b95a7] hover:bg-[#141923] hover:text-[#cbd5e1]'
                  }`}
                >
                  <Icon
                    className={`h-4 w-4 shrink-0 ${
                      active ? 'text-[#60a5fa]' : 'text-[#647084]'
                    }`}
                    strokeWidth={active ? 2.1 : 1.8}
                  />
                  <span>{label}</span>
                </a>
              )
            })}
          </nav>
        </div>

        {/* Engine status card */}
        <div
          className="flex shrink-0 items-center gap-2.5 rounded-lg border border-[rgba(148,163,184,0.13)] bg-[#12161f] px-3 py-2.5 text-[#8b95a7]"
          title={
            online
              ? `Backend online · v${health?.version}`
              : 'Backend unreachable'
          }
        >
          <Server className="h-[15px] w-[15px] shrink-0 text-[#8b95a7]" />
          <div className="min-w-0">
            <strong className="block text-[12px] font-semibold text-[#cbd5e1]">
              SQL-Sniffer engine
            </strong>
            <span className="mt-0.5 inline-flex items-center gap-1.5 whitespace-nowrap text-[11.5px]">
              <i
                className={`inline-block h-[7px] w-[7px] rounded-full ${
                  online
                    ? 'bg-[#10b981] shadow-[0_0_0_3px_rgba(16,185,129,0.18)]'
                    : 'bg-rose-500'
                }`}
              />
              <span>
                {online ? 'Backend online' : 'Backend offline'} ·{' '}
                {health?.model_loaded ? 'Model ready' : '—'}
              </span>
            </span>
          </div>
        </div>
      </aside>

      <ConfirmModal
        open={confirmOpen}
        title="Clear all recorded detections?"
        description="This resets every counter, chart, and the live feed back to zero and cannot be undone."
        confirmLabel="Clear detections"
        busy={busy}
        error={resetError}
        onConfirm={() => void handleConfirmReset()}
        onCancel={() => {
          setConfirmOpen(false)
          setResetError(null)
        }}
      />
    </>
  )
}
