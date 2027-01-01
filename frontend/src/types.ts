// Shared API types for SQL-Sniffer (email alert and IP/geo fields omitted).

export interface HealthResponse {
  status: 'ok' | 'degraded'
  model_loaded: boolean
  error?: string
}

export type Verdict = 'Suspicious' | 'Normal'

export interface ScanEvent {
  id: number
  query: string
  prediction: 0 | 1
  confidence: number
  verdict: Verdict
  attack_type: string | null
  ts: string
  method: string | null
  path: string | null
}

export interface EventsResponse {
  events: ScanEvent[]
}

export interface ConfusionMatrix {
  tn: number
  fp: number
  fn: number
  tp: number
}

export interface ExperimentMetrics extends Headline {
  status?: undefined
  confusion_matrix: ConfusionMatrix
  samples: number
}

export type Experiment = ExperimentMetrics | { status: 'unavailable'; reason?: string }

export interface Headline {
  accuracy: number
  precision: number
  recall: number
  f1: number
}

export interface ModelResponse {
  headline: Headline | null
  experiment_1: Experiment
  experiment_2_unseen: Experiment
  experiment_2_grouped?: Experiment
  evaluation_scope?: string
  model: string
  features: { n_features: number; vectorizer?: string }
  datasets?: {
    train?: { file?: string; rows?: number }
    eval?: { file?: string; rows?: number }
  }
  sklearn_version?: string
}

export interface TimeseriesBucket {
  bucket: string
  hour: string
  attacks: number
  normal: number
}

export interface ByType {
  type: string
  count: number
}

export interface StatsResponse {
  totals: {
    requests: number
    attacks: number
    normal: number
    attack_rate: number
  }
  last_24h: { attacks: number; normal: number }
  timeseries: TimeseriesBucket[]
  by_type: ByType[]
}
