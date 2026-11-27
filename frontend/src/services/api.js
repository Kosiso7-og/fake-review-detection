
const API_BASE_URL = (
  import.meta.env.VITE_API_URL || '/api'
).replace(/\/+$/, '')

async function request(endpoint, options = {}) {
  const response = await fetch(
    `${API_BASE_URL}${endpoint}`,
    {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    }
  )

  if (!response.ok) {
    const error = await response.json().catch(() => ({}))

    const message =
      typeof error.detail === 'string'
        ? error.detail
        : `Request failed: ${response.status}`

    throw new Error(message)
  }

  return response.json()
}

export const api = {
  // Backend health
  getHealth: () => request('/health'),

  // Review prediction
  predictSVM: (reviewText) =>
    request('/predict/svm', {
      method: 'POST',
      body: JSON.stringify({
        review_text: reviewText,
      }),
    }),

  predictDistilBERT: (reviewText) =>
    request('/predict/distilbert', {
      method: 'POST',
      body: JSON.stringify({
        review_text: reviewText,
      }),
    }),

  compareModels: (reviewText) =>
    request('/predict/compare', {
      method: 'POST',
      body: JSON.stringify({
        review_text: reviewText,
      }),
    }),

  // Research results
  getOverview: () =>
    request('/experiments/overview'),

  getConfusionMatrices: () =>
    request('/experiments/confusion-matrices'),

  getConfusionMatrixUrl: (experimentId, modelId) =>
    `${API_BASE_URL}/experiments/confusion-matrix/${experimentId}/${modelId}`,

  getRobustness: () =>
    request('/experiments/robustness'),

  getStatisticalComparison: () =>
    request('/experiments/statistical-comparison'),

  getDatasetSplits: () =>
    request('/experiments/dataset-splits'),

  getExternalGeneralization: () =>
    request('/experiments/external-generalization'),

  getCrossTaskGeneralization: () =>
    request('/experiments/cross-task-generalization'),

  getErrorAnalysis: () =>
    request('/experiments/error-analysis'),

  getLinguisticAnalysis: () =>
    request('/experiments/linguistic-analysis'),

  // Dataset management
  getDatasets: () =>
    request('/lab/datasets'),

  getModels: () =>
    request('/lab/models'),

  // Live experiment execution
  runExperiment: (configuration) =>
    request('/lab/run', {
      method: 'POST',
      body: JSON.stringify(configuration),
    }),

  evaluateDistilBERT: (dataset) =>
    request('/lab/evaluate-distilbert', {
      method: 'POST',
      body: JSON.stringify({ dataset }),
    }),
}
