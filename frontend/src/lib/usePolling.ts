import { useCallback, useEffect, useState } from 'react'

export function usePolling<T>(fetcher: (signal: AbortSignal) => Promise<T>, intervalMs: number) {
  const [state, setState] = useState<{ data: T | null; error: string | null }>({ data: null, error: null })
  const [nonce, setNonce] = useState(0)
  const refresh = useCallback(() => setNonce((current) => current + 1), [])
  const clear = useCallback(() => setState({ data: null, error: null }), [])

  useEffect(() => {
    let controller: AbortController | null = null
    let timer = 0
    let failures = 0
    async function tick() {
      if (controller || document.hidden) return
      const current = new AbortController()
      controller = current
      try {
        const result = await fetcher(current.signal)
        if (!current.signal.aborted) {
          failures = 0
          setState({ data: result, error: null })
        }
      } catch (error) {
        if (!current.signal.aborted) {
          failures++
          setState((prior) => ({
            data: prior.data, error: error instanceof Error ? error.message : 'Request failed',
          }))
        }
      } finally {
        if (controller === current) controller = null
        if (!current.signal.aborted && !document.hidden) {
          timer = window.setTimeout(tick, Math.min(intervalMs * 2 ** failures, 60000))
        }
      }
    }
    function stop() {
      window.clearTimeout(timer)
      controller?.abort()
      controller = null
    }
    function onVisibilityChange() {
      if (document.hidden) stop()
      else void tick()
    }
    void tick()
    document.addEventListener('visibilitychange', onVisibilityChange)
    return () => {
      stop()
      document.removeEventListener('visibilitychange', onVisibilityChange)
    }
  }, [fetcher, intervalMs, nonce])

  return { ...state, refresh, clear }
}
