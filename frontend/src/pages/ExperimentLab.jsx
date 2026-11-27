
import { useState, useEffect } from 'react'

import {
  FlaskConical,
  BrainCircuit,
  Cpu,
  Play,
  LoaderCircle,
  AlertCircle,
  Info,
  Clock,
  CheckCircle2,
  Download,
} from 'lucide-react'

import { api } from '../services/api'


const inputClass =
  'w-full rounded-lg border border-slate-300 ' +
  'bg-white px-4 py-3 text-sm text-slate-700 ' +
  'outline-none focus:border-blue-500 ' +
  'focus:ring-2 focus:ring-blue-100 ' +
  'disabled:bg-slate-100'


function MetricCard({ label, value }) {
  return (
    <div className="rounded-xl border border-slate-200
                    bg-white p-5 shadow-sm">

      <p className="text-sm font-medium text-slate-500">
        {label}
      </p>

      <p className="mt-2 text-3xl font-bold
                    text-slate-900">
        {(value * 100).toFixed(2)}%
      </p>
    </div>
  )
}


function ConfusionMatrix({ matrix, labels }) {
  const maximum = Math.max(...matrix.flat(), 1)

  return (
    <div className="rounded-xl border border-slate-200
                    bg-white p-6 shadow-sm">

      <h3 className="text-lg font-semibold text-slate-900">
        Confusion Matrix
      </h3>

      <p className="mt-1 text-sm text-slate-500">
        Actual versus predicted classifications
      </p>

      <div className="mt-6 overflow-x-auto">

        <table className="mx-auto w-full max-w-lg
                          border-separate border-spacing-2
                          text-center">

          <thead>
            <tr>
              <th />

              <th
                colSpan={2}
                className="pb-2 text-sm text-slate-500"
              >
                Predicted Class
              </th>
            </tr>

            <tr>
              <th className="text-xs text-slate-500">
                Actual Class
              </th>

              {labels.map((label) => (
                <th
                  key={label}
                  className="text-xs font-medium
                             text-slate-600"
                >
                  {label}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {matrix.map((row, rowIndex) => (
              <tr key={rowIndex}>

                <th className="px-2 text-xs font-medium
                               text-slate-600">
                  {labels[rowIndex]}
                </th>

                {row.map((value, columnIndex) => {
                  const intensity = value / maximum

                  return (
                    <td
                      key={columnIndex}
                      className="h-28 min-w-24 rounded-lg"
                      style={{
                        backgroundColor:
                          `rgba(37, 99, 235, ${
                            0.08 + intensity * 0.92
                          })`,
                        color:
                          intensity > 0.5
                            ? '#ffffff'
                            : '#1e3a8a',
                      }}
                    >
                      <p className="text-2xl font-bold">
                        {value}
                      </p>

                      <p className="mt-1 text-xs">
                        {rowIndex === columnIndex
                          ? 'Correct'
                          : 'Incorrect'}
                      </p>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}


function ClassificationReport({ report, labels }) {
  const rows = [
    ...labels,
    'macro avg',
    'weighted avg',
  ]

  return (
    <div className="rounded-xl border border-slate-200
                    bg-white p-6 shadow-sm">

      <h3 className="text-lg font-semibold text-slate-900">
        Classification Report
      </h3>

      <p className="mt-1 text-sm text-slate-500">
        Class-level evaluation metrics
      </p>

      <div className="mt-5 overflow-x-auto">

        <table className="w-full text-left text-sm">

          <thead className="border-b border-slate-200
                            bg-slate-50 text-slate-600">
            <tr>
              {[
                'Class',
                'Precision',
                'Recall',
                'F1-score',
                'Support',
              ].map((heading) => (
                <th
                  key={heading}
                  className="whitespace-nowrap px-4 py-3
                             font-medium"
                >
                  {heading}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {rows.map((label) => {
              const item = report[label]

              if (!item) return null

              return (
                <tr
                  key={label}
                  className="border-b border-slate-100"
                >
                  <td className="whitespace-nowrap px-4
                                 py-4 font-medium
                                 text-slate-700">
                    {label}
                  </td>

                  <td className="px-4 py-4">
                    {(item.precision * 100).toFixed(2)}%
                  </td>

                  <td className="px-4 py-4">
                    {(item.recall * 100).toFixed(2)}%
                  </td>

                  <td className="px-4 py-4">
                    {(item['f1-score'] * 100).toFixed(2)}%
                  </td>

                  <td className="px-4 py-4">
                    {item.support}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}


export default function ExperimentLab() {
  const [mode, setMode] = useState('classical')

  const [dataset, setDataset] = useState('maide')
  const [model, setModel] = useState('svm')
  const [split, setSplit] = useState('hotel')

  const [transformerDataset, setTransformerDataset] =
    useState('maide_hotel')

  const [datasets, setDatasets] = useState([])
  const [models, setModels] = useState([])

  const [initializing, setInitializing] = useState(true)
  const [loading, setLoading] = useState(false)
  const [elapsed, setElapsed] = useState(0)

  const [result, setResult] = useState(null)
  const [error, setError] = useState('')


  // Load available configurations
  useEffect(() => {
    async function loadConfigurations() {
      try {
        const [datasetResponse, modelResponse] =
          await Promise.all([
            api.getDatasets(),
            api.getModels(),
          ])

        setDatasets(datasetResponse.datasets)
        setModels(modelResponse.models)

      } catch (err) {
        setError(err.message)

      } finally {
        setInitializing(false)
      }
    }

    loadConfigurations()
  }, [])


  // Track elapsed time while an experiment runs
  useEffect(() => {
    if (!loading) return

    const startedAt = Date.now()

    const timer = setInterval(() => {
      setElapsed(
        Math.floor((Date.now() - startedAt) / 1000)
      )
    }, 1000)

    return () => clearInterval(timer)
  }, [loading])


  const trainingDatasets = datasets.filter(
    (item) => item.training_supported && item.available
  )

  const selectedDataset = trainingDatasets.find(
    (item) => item.id === dataset
  )

  const transformerAvailable = datasets.some(
    (item) =>
      item.id === (
        transformerDataset === 'maide_hotel'
          ? 'maide'
          : 'external'
      ) && item.available
  )


  function resetResults() {
    setResult(null)
    setError('')
  }


  function changeMode(nextMode) {
    setMode(nextMode)
    resetResults()
  }


  function changeDataset(nextDataset) {
    setDataset(nextDataset)

    setSplit(
      nextDataset === 'maide' ? 'hotel' : 'random'
    )

    resetResults()
  }


  async function handleRun(event) {
    event.preventDefault()

    setLoading(true)
    setElapsed(0)
    setResult(null)
    setError('')

    try {
      let response

      if (mode === 'classical') {
        response = await api.runExperiment({
          dataset,
          model,
          split,
        })

      } else {
        response = await api.evaluateDistilBERT(
          transformerDataset
        )
      }

      setResult(response)

    } catch (err) {
      setError(err.message)

    } finally {
      setLoading(false)
    }
  }


  function downloadResults() {
    if (!result) return

    const blob = new Blob(
      [JSON.stringify(result, null, 2)],
      { type: 'application/json' }
    )

    const url = URL.createObjectURL(blob)

    const link = document.createElement('a')

    link.href = url

    link.download =
      `reviewguard-experiment-${Date.now()}.json`

    document.body.appendChild(link)
    link.click()
    link.remove()

    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }


  return (
    <div className="space-y-8">

      {/* Page heading */}
      <section>
        <p className="text-sm font-semibold text-blue-600">
          EXPERIMENTAL WORKSPACE
        </p>

        <h1 className="mt-2 text-3xl font-bold
                       tracking-tight text-slate-900
                       sm:text-4xl">
          Experiment Lab
        </h1>

        <p className="mt-3 max-w-3xl leading-relaxed
                      text-slate-500">
          Configure and execute classification experiments.
          Train classical machine learning models or
          evaluate pretrained transformer models on
          supported research datasets.
        </p>
      </section>


      {/* Experiment mode */}
      <section className="grid gap-4 md:grid-cols-2">

        {[
          {
            id: 'classical',
            title: 'Classical ML Training',
            description:
              'Train a new model using TF-IDF features.',
            icon: Cpu,
          },
          {
            id: 'transformer',
            title: 'Transformer Evaluation',
            description:
              'Evaluate the pretrained DistilBERT model.',
            icon: BrainCircuit,
          },
        ].map((item) => {
          const Icon = item.icon
          const active = mode === item.id

          return (
            <button
              key={item.id}
              disabled={loading}
              aria-pressed={active}
              onClick={() => changeMode(item.id)}
              className={`rounded-xl border p-5
                          text-left transition ${
                active
                  ? 'border-blue-500 bg-blue-50 ring-1 ring-blue-500'
                  : 'border-slate-200 bg-white hover:border-blue-300'
              }`}
            >
              <Icon
                size={26}
                className={
                  active
                    ? 'text-blue-600'
                    : 'text-slate-500'
                }
              />

              <h2 className="mt-3 font-semibold
                             text-slate-900">
                {item.title}
              </h2>

              <p className="mt-1 text-sm text-slate-500">
                {item.description}
              </p>
            </button>
          )
        })}
      </section>


      {/* Experiment configuration */}
      <form
        onSubmit={handleRun}
        className="space-y-6 rounded-xl border
                   border-slate-200 bg-white
                   p-5 shadow-sm sm:p-6"
      >
        <div className="flex items-center gap-3">
          <FlaskConical className="text-blue-600" />

          <h2 className="text-lg font-semibold
                         text-slate-900">
            Experiment Configuration
          </h2>
        </div>

        {initializing && (
          <p className="flex items-center gap-2
                        text-sm text-slate-500">
            <LoaderCircle
              size={18}
              className="animate-spin"
            />
            Loading available configurations...
          </p>
        )}

        {mode === 'classical' ? (
          <div className="grid gap-5 md:grid-cols-3">

            <div>
              <label
                htmlFor="dataset"
                className="mb-2 block text-sm
                           font-medium text-slate-700"
              >
                Dataset
              </label>

              <select
                id="dataset"
                value={dataset}
                disabled={loading || initializing}
                onChange={(event) =>
                  changeDataset(event.target.value)
                }
                className={inputClass}
              >
                {trainingDatasets.map((item) => (
                  <option
                    key={item.id}
                    value={item.id}
                  >
                    {item.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="model"
                className="mb-2 block text-sm
                           font-medium text-slate-700"
              >
                Classification Model
              </label>

              <select
                id="model"
                value={model}
                disabled={loading || initializing}
                onChange={(event) => {
                  setModel(event.target.value)
                  resetResults()
                }}
                className={inputClass}
              >
                {models.map((item) => (
                  <option
                    key={item.id}
                    value={item.id}
                  >
                    {item.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="split"
                className="mb-2 block text-sm
                           font-medium text-slate-700"
              >
                Evaluation Method
              </label>

              <select
                id="split"
                value={split}
                disabled={loading || initializing}
                onChange={(event) => {
                  setSplit(event.target.value)
                  resetResults()
                }}
                className={inputClass}
              >
                <option value="random">
                  Random stratified split
                </option>

                <option
                  value="hotel"
                  disabled={dataset !== 'maide'}
                >
                  Hotel-disjoint split
                </option>
              </select>
            </div>
          </div>

        ) : (
          <div className="grid gap-5 md:grid-cols-2">

            <div>
              <label
                htmlFor="transformer-dataset"
                className="mb-2 block text-sm
                           font-medium text-slate-700"
              >
                Evaluation Dataset
              </label>

              <select
                id="transformer-dataset"
                value={transformerDataset}
                disabled={loading || initializing}
                onChange={(event) => {
                  setTransformerDataset(
                    event.target.value
                  )
                  resetResults()
                }}
                className={inputClass}
              >
                <option value="maide_hotel">
                  MAiDE-up — Hotel-disjoint
                </option>

                <option value="external">
                  Ott/Llama External
                </option>
              </select>
            </div>

            <div>
              <p className="mb-2 text-sm font-medium
                            text-slate-700">
                Transformer Model
              </p>

              <div className="rounded-lg border
                              border-slate-200
                              bg-slate-50 px-4 py-3
                              text-sm text-slate-700">
                DistilBERT (Pretrained)
              </div>
            </div>
          </div>
        )}


        {/* Configuration information */}
        <div className="flex items-start gap-3
                        rounded-lg border border-slate-200
                        bg-slate-50 p-4">

          <Info
            size={20}
            className="shrink-0 text-blue-600"
          />

          <div className="text-sm leading-relaxed
                          text-slate-600">

            {mode === 'classical' ? (
              <>
                <p className="font-medium text-slate-800">
                  Training configuration
                </p>

                <p className="mt-1">
                  Dataset entries:{' '}
                  {selectedDataset?.total_reviews
                    ?.toLocaleString() || '—'}
                  {' · '}Random seed: 42
                  {' · '}Maximum TF-IDF features: 20,000
                </p>

                <p className="mt-2">
                  A new model will be trained and evaluated.
                  Original research files and saved models
                  will remain unchanged.
                </p>
              </>
            ) : (
              <>
                <p className="font-medium text-slate-800">
                  Pretrained transformer evaluation
                </p>

                <p className="mt-1">
                  The existing DistilBERT model will be
                  evaluated without retraining. Evaluation
                  may take several minutes on a CPU.
                </p>
              </>
            )}
          </div>
        </div>


        {error && (
          <div
            role="alert"
            className="flex items-center gap-3 rounded-lg
                       border border-red-200 bg-red-50
                       p-4 text-sm text-red-700"
          >
            <AlertCircle size={20} />
            {error}
          </div>
        )}


        <button
          type="submit"
          disabled={
            loading ||
            initializing ||
            (
              mode === 'classical'
                ? !selectedDataset ||
                  !models.some((item) => item.id === model)
                : !transformerAvailable
            )
          }
          className="flex w-full items-center
                     justify-center gap-2 rounded-lg
                     bg-blue-600 px-5 py-3
                     font-medium text-white
                     hover:bg-blue-700
                     disabled:bg-slate-300"
        >
          {loading
            ? <LoaderCircle
                size={20}
                className="animate-spin"
              />
            : <Play size={20} />
          }

          {loading
            ? 'Running Experiment...'
            : 'Run Experiment'}
        </button>
      </form>


      {/* Experiment output */}
      <section aria-live="polite" className="space-y-5">

        <h2 className="text-xl font-semibold
                       text-slate-900">
          Experiment Results
        </h2>

        {loading && (
          <div className="rounded-xl border
                          border-slate-200 bg-white
                          p-10 text-center shadow-sm">

            <LoaderCircle
              size={42}
              className="mx-auto animate-spin
                         text-blue-600"
            />

            <h3 className="mt-4 font-semibold
                           text-slate-800">
              Experiment in Progress
            </h3>

            <p className="mt-2 text-sm text-slate-500">
              {mode === 'classical'
                ? 'Training and evaluating the selected model.'
                : 'Evaluating the pretrained transformer.'}
            </p>

            <p className="mt-4 flex items-center
                          justify-center gap-2
                          text-sm font-medium
                          text-slate-600">
              <Clock size={17} />
              Elapsed time: {elapsed}s
            </p>

            <p className="mt-2 text-xs text-slate-400">
              Please remain on this page until completion.
            </p>
          </div>
        )}


        {!result && !loading && (
          <div className="rounded-xl border border-dashed
                          border-slate-300 bg-white
                          p-12 text-center">

            <FlaskConical
              size={42}
              className="mx-auto text-slate-300"
            />

            <p className="mt-4 font-medium text-slate-600">
              No experiment results yet
            </p>

            <p className="mt-2 text-sm text-slate-400">
              Select a configuration and run an experiment.
            </p>
          </div>
        )}


        {result && (
          <div className="space-y-5">

            {/* Completion summary */}
            <div className="flex flex-wrap items-center
                            justify-between gap-4
                            rounded-xl border
                            border-emerald-200
                            bg-emerald-50 p-5">

              <div className="flex items-start gap-3">

                <CheckCircle2
                  className="text-emerald-600"
                  size={24}
                />

                <div>
                  <p className="font-semibold
                                text-emerald-800">
                    Experiment Completed
                  </p>

                  <p className="mt-1 text-sm
                                text-emerald-700">
                    {result.model} · {result.dataset}
                  </p>
                </div>
              </div>

              <button
                onClick={downloadResults}
                className="flex items-center gap-2
                           rounded-lg border
                           border-emerald-300
                           bg-white px-4 py-2
                           text-sm font-medium
                           text-emerald-700
                           hover:bg-emerald-100"
              >
                <Download size={17} />
                Export JSON
              </button>
            </div>


            {/* Performance metrics */}
            <div className="grid grid-cols-2 gap-4
                            xl:grid-cols-4">

              <MetricCard
                label="Accuracy"
                value={result.metrics.accuracy}
              />

              <MetricCard
                label="Precision"
                value={result.metrics.precision}
              />

              <MetricCard
                label="Recall"
                value={result.metrics.recall}
              />

              <MetricCard
                label="F1-score"
                value={result.metrics.f1_score}
              />
            </div>

            <p className="text-xs text-slate-500">
              Precision, recall and F1-score refer to the
              positive class: {result.positive_class}.
            </p>


            {/* Experiment metadata */}
            <div className="rounded-xl border
                            border-slate-200 bg-white
                            p-6 shadow-sm">

              <h3 className="font-semibold text-slate-900">
                Experiment Details
              </h3>

              <div className="mt-5 grid grid-cols-2
                              gap-5 lg:grid-cols-4">

                {[
                  [
                    'Training Samples',
                    result.training_samples
                      ?.toLocaleString() ?? 'Not applicable',
                  ],
                  [
                    'Testing Samples',
                    result.testing_samples.toLocaleString(),
                  ],
                  [
                    'Execution Time',
                    `${result.execution_time_seconds}s`,
                  ],
                  [
                    'Macro F1-score',
                    `${(
                      result.metrics.macro_f1 * 100
                    ).toFixed(2)}%`,
                  ],
                  [
                    'Evaluation Method',
                    result.evaluation ||
                      (
                        result.split === 'hotel'
                          ? 'Hotel-disjoint'
                          : 'Random stratified'
                      ),
                  ],
                  [
                    'TF-IDF Features',
                    result.tfidf_features
                      ?.toLocaleString() ?? 'Not applicable',
                  ],
                  [
                    'Training Performed',
                    result.result_type === 'live_experiment'
                      ? 'Yes'
                      : 'No',
                  ],
                  [
                    'Random Seed',
                    result.random_state ?? 'Not applicable',
                  ],
                ].map(([label, value]) => (
                  <div key={label}>
                    <p className="text-xs text-slate-500">
                      {label}
                    </p>

                    <p className="mt-1 text-sm font-semibold
                                  text-slate-800">
                      {value}
                    </p>
                  </div>
                ))}
              </div>
            </div>


            <ConfusionMatrix
              matrix={result.confusion_matrix}
              labels={result.class_labels}
            />

            <ClassificationReport
              report={result.classification_report}
              labels={result.class_labels}
            />
          </div>
        )}
      </section>


      {/* Research integrity notice */}
      <section className="flex items-start gap-3
                          rounded-xl border
                          border-slate-200
                          bg-slate-100 p-5">

        <Info
          size={22}
          className="shrink-0 text-slate-500"
        />

        <div>
          <h3 className="text-sm font-semibold
                         text-slate-700">
            Experimental Integrity
          </h3>

          <p className="mt-2 text-sm leading-relaxed
                        text-slate-600">
            Results are calculated from actual model
            predictions. Live experiments are separate
            from the original recorded research results.
            Differences in model configuration, dataset
            partitioning, or software versions may affect
            reproducibility. Higher accuracy alone does
            not establish statistical significance or
            reliable generalization.
          </p>
        </div>
      </section>
    </div>
  )
}
