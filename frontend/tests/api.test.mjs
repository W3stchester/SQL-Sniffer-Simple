import { strict as assert } from 'node:assert'
import { test } from 'node:test'
import { validEvent, validModel } from '../src/lib/api.ts'

test('recognizes unavailable experiments without requiring a confusion matrix', () => {
  const data = {
    model: 'example', features: { n_features: 100 }, headline: null,
    experiment_1: { status: 'unavailable' }, experiment_2_unseen: { status: 'unavailable' },
  }
  assert.equal(validModel(data), true)
  assert.equal(validModel({ ...data, experiment_2_unseen: {} }), false)
})

test('reports a malformed event before rendering a score', () => {
  const event = {
    id: 1, query: 'blue shirts', ts: '2027-01-01T00:00:00Z', prediction: 0,
    confidence: 0.2, verdict: 'Normal', attack_type: null, method: 'GET', path: '/search',
  }
  assert.equal(validEvent(event), true)
  assert.equal(validEvent({ ...event, confidence: NaN }), false)
  assert.equal(validEvent({ ...event, verdict: 'Unknown' }), false)
})
