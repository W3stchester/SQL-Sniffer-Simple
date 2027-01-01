import { BrainCircuit } from 'lucide-react'
import type { ConfusionMatrix, Experiment, Headline, ModelResponse } from '../../types'
import { thousands } from '../../lib/format'
import { Card, EmptyState, SectionHeader, Skeleton } from '../ui'

const metrics: [keyof Headline, string][] = [
  ['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1 score'],
]

export default function ModelPerformance({ model, error }: { model: ModelResponse | null; error: string | null }) {
  const result = model?.experiment_2_grouped ?? model?.experiment_2_unseen
  return (
    <section id="model">
      <Card className="p-5">
        <SectionHeader
          eyebrow="Classifier"
          title="Model Performance"
          subtitle={model ? `${model.model} · ${thousands(model.features.n_features)} features` : 'Evaluation metrics'}
          right={<BrainCircuit className="h-4 w-4 text-blue-400" aria-hidden="true" />}
        />
        {error && <p role="status" className="mb-3 text-sm text-amber-300">
          {model ? 'Showing the last available model metrics. ' : 'Model metrics unavailable. '}{error}
        </p>}
        {!model ? !error && <Skeleton className="h-40 w-full" /> : (
          <div className="space-y-4">
            <p className="text-xs text-slate-400">
              {model.evaluation_scope ?? 'Historical evaluation: excludes training overlap only.'}
            </p>
            <div className="grid gap-3 lg:grid-cols-2">
              <ExperimentBlock title="Training holdout" experiment={model.experiment_1} />
              <ExperimentBlock title={model.experiment_2_grouped ? 'Grouped test' : 'Historical unseen test'} experiment={result} />
            </div>
            {result && result.status !== 'unavailable' && (
              <>
                <p className="text-xs text-slate-400">
                  {thousands(result.confusion_matrix.fn)} labeled attacks were missed on this test.
                </p>
                <ConfusionGrid cm={result.confusion_matrix} />
              </>
            )}
          </div>
        )}
      </Card>
    </section>
  )
}

function ExperimentBlock({ title, experiment }: { title: string; experiment?: Experiment }) {
  return (
    <div className="surface p-4">
      <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
      {!experiment || experiment.status === 'unavailable' ? (
        <EmptyState title="No evaluation metrics" hint={experiment?.reason} />
      ) : (
        <>
          <dl className="mt-3 grid grid-cols-2 gap-2 text-xs">
            {metrics.map(([key, label]) => (
              <div key={key} className="flex justify-between gap-2">
                <dt className="text-slate-400">{label}</dt>
                <dd className="font-mono text-slate-200">{experiment[key].toFixed(2)}%</dd>
              </div>
            ))}
          </dl>
          <p className="mt-3 text-xs text-slate-400">{thousands(experiment.samples)} samples</p>
        </>
      )}
    </div>
  )
}

function ConfusionGrid({ cm }: { cm: ConfusionMatrix }) {
  const cells = [
    ['True negatives', cm.tn], ['False positives', cm.fp],
    ['False negatives', cm.fn], ['True positives', cm.tp],
  ] as const
  return (
    <dl className="grid grid-cols-2 gap-2.5 sm:grid-cols-4" aria-label="Confusion matrix">
      {cells.map(([label, value]) => (
        <div key={label} className="surface p-3">
          <dt className="text-xs text-slate-400">{label}</dt>
          <dd className="font-mono text-lg text-slate-100">{thousands(value)}</dd>
        </div>
      ))}
    </dl>
  )
}
