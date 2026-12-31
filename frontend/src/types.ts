// Shared API types for SQL-Sniffer (email alert and IP/geo fields omitted).

export interface HealthResponse {
  status: string
  version?: string
  model_loaded: boolean
}

export interface ScanEvent {
  id: number
  query: string
  prediction: 0 | 1
  confidence: number
  verdict: 'Suspicious' | 'Normal' | string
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

interface ExperimentMetrics {
  accuracy: number
  precision: number
  recall: number
  f1: number
  confusion_matrix: ConfusionMatrix
  samples: number
}

export interface Headline {
  accuracy: number
  precision: number
  recall: number
  f1: number
}

export interface ModelResponse {
  headline: Headline
  experiment_1: ExperimentMetrics
  experiment_2_unseen: ExperimentMetrics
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
  last_24h: { attacks: number }
  timeseries: TimeseriesBucket[]
  by_type: ByType[]
  model: {
    accuracy: number
    precision: number
    recall: number
    f1: number
  }
}
