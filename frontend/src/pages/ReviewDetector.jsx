
import { useState } from 'react'

import {
  ScanText,
  BrainCircuit,
  Cpu,
  GitCompareArrows,
  LoaderCircle,
  AlertCircle,
  Info,
  CheckCircle2,
  AlertTriangle,
  Trash2,
} from 'lucide-react'

import { api } from '../services/api'


const modelOptions = [
  {
    id: 'svm',
    name: 'Linear SVM',
    description: 'Classical machine learning with TF-IDF',
    icon: Cpu,
  },
  {
    id: 'distilbert',
    name: 'DistilBERT',
    description: 'Transformer-based text classification',
    icon: BrainCircuit,
  },
  {
    id: 'compare',
    name: 'Compare Both Models',
    description: 'Side-by-side prediction comparison',
    icon: GitCompareArrows,
  },
]


function PredictionCard({ result }) {
  const isAI = result.prediction === 1

  return (
    <div className="rounded-xl border border-slate-200
                    bg-white p-6 shadow-sm">

      <div className="flex items-center gap-3">
        <div className="rounded-lg bg-blue-50 p-3
                        text-blue-600">
          <BrainCircuit size={23} />
        </div>

        <div>
          <h3 className="font-semibold text-slate-900">
            {result.model}
          </h3>

          <p className="text-xs text-slate-500">
            Classification result
          </p>
        </div>
      </div>

      <div className={`mt-6 rounded-lg border p-5 ${
        isAI
          ? 'border-amber-200 bg-amber-50'
          : 'border-blue-200 bg-blue-50'
      }`}>

        <p className="text-xs font-medium text-slate-500">
          PREDICTED CLASS
        </p>

        <div className="mt-2 flex items-center gap-2">

          {isAI
            ? <AlertTriangle
                className="text-amber-600"
                size={24}
              />
            : <CheckCircle2
                className="text-blue-600"
                size={24}
              />
          }

          <p className={`text-2xl font-bold ${
            isAI ? 'text-amber-700' : 'text-blue-700'
          }`}>
            {result.label}
          </p>
        </div>
      </div>

      {/* DistilBERT probability scores */}
      {result.probabilities && (
        <div className="mt-6 space-y-4">

          <h4 className="text-sm font-semibold
                         text-slate-700">
            Model Probability Scores
          </h4>

          {[
            {
              label: 'Human-Written',
              value: result.probabilities.human_written,
              color: 'bg-blue-600',
            },
            {
              label: 'AI-Generated',
              value: result.probabilities.ai_generated,
              color: 'bg-amber-500',
            },
          ].map((item) => (
            <div key={item.label}>

              <div className="mb-2 flex justify-between
                              text-sm text-slate-600">
                <span>{item.label}</span>

                <span className="font-semibold">
                  {(item.value * 100).toFixed(2)}%
                </span>
              </div>

              <div className="h-2.5 overflow-hidden
                              rounded-full bg-slate-100">

                <div
                  className={`h-full rounded-full
                              ${item.color}`}
                  style={{
                    width: `${item.value * 100}%`,
                  }}
                />
              </div>
            </div>
          ))}

          <p className="text-xs leading-relaxed
                        text-slate-500">
            These are uncalibrated model probability
            scores, not verified probabilities of
            review authorship.
          </p>
        </div>
      )}

      {!result.probabilities && (
        <p className="mt-6 text-sm leading-relaxed
                      text-slate-500">
          Linear SVM returns a classification label.
          Calibrated probability estimates are not
          available for this model.
        </p>
      )}
    </div>
  )
}


export default function ReviewDetector() {
  const [review, setReview] = useState('')
  const [selectedModel, setSelectedModel] =
    useState('compare')

  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const wordCount = review.trim()
    ? review.trim().split(/\s+/).length
    : 0

  const characterLimit = 10000


  async function handleAnalyze(event) {
    event.preventDefault()

    const text = review.trim()

    if (!text) {
      setError('Please enter a review before analyzing.')
      return
    }

    if (text.length > characterLimit) {
      setError('Review exceeds the character limit.')
      return
    }

    setLoading(true)
    setError('')
    setResult(null)

    try {
      let response

      if (selectedModel === 'svm') {
        response = await api.predictSVM(text)

      } else if (selectedModel === 'distilbert') {
        response = await api.predictDistilBERT(text)

      } else {
        response = await api.compareModels(text)
      }

      setResult(response)

    } catch (err) {
      setError(err.message)

    } finally {
      setLoading(false)
    }
  }


  function handleClear() {
    setReview('')
    setResult(null)
    setError('')
  }


  function handleReviewChange(event) {
    setReview(event.target.value)
    setResult(null)
    setError('')
  }


  function handleModelChange(modelId) {
    setSelectedModel(modelId)
    setResult(null)
    setError('')
  }


  return (
    <div className="space-y-8">

      {/* Page heading */}
      <section>
        <p className="text-sm font-semibold text-blue-600">
          CLASSIFICATION TOOL
        </p>

        <h1 className="mt-2 text-3xl font-bold
                       tracking-tight text-slate-900
                       sm:text-4xl">
          Review Detector
        </h1>

        <p className="mt-3 max-w-3xl leading-relaxed
                      text-slate-500">
          Analyze online hotel reviews using trained
          machine learning and transformer-based models.
          Compare their predictions to explore differences
          in classification behavior.
        </p>
      </section>


      {/* Review input */}
      <form
        onSubmit={handleAnalyze}
        className="space-y-6 rounded-xl border
                   border-slate-200 bg-white
                   p-5 shadow-sm sm:p-6"
      >

        <div className="flex items-center gap-3">
          <ScanText className="text-blue-600" />

          <h2 className="text-lg font-semibold
                         text-slate-900">
            Analyze a Review
          </h2>
        </div>

        <div>
          <label
            htmlFor="review"
            className="mb-2 block text-sm font-medium
                       text-slate-700"
          >
            Review text
          </label>

          <textarea
            id="review"
            value={review}
            onChange={handleReviewChange}
            disabled={loading}
            maxLength={characterLimit}
            rows={7}
            placeholder="Enter or paste a hotel review here..."
            className="w-full resize-y rounded-lg border
                       border-slate-300 bg-slate-50 p-4
                       text-sm leading-relaxed
                       text-slate-800 outline-none
                       focus:border-blue-500
                       focus:ring-2 focus:ring-blue-100
                       disabled:opacity-60"
          />

          <div className="mt-2 flex flex-wrap
                          items-center justify-between gap-2">

            <p className="text-xs text-slate-500">
              {wordCount} words ·{' '}
              {review.length.toLocaleString()} /{' '}
              {characterLimit.toLocaleString()} characters
            </p>

            <button
              type="button"
              onClick={handleClear}
              disabled={loading}
              className="flex items-center gap-1
                         text-sm text-slate-500
                         hover:text-red-600"
            >
              <Trash2 size={15} />
              Clear
            </button>
          </div>
        </div>


        {/* Model selection */}
        <div>
          <p className="mb-3 text-sm font-medium
                        text-slate-700">
            Select classification model
          </p>

          <div className="grid gap-3 md:grid-cols-3">

            {modelOptions.map((model) => {
              const Icon = model.icon

              const active =
                selectedModel === model.id

              return (
                <button
                  key={model.id}
                  type="button"
                  disabled={loading}
                  aria-pressed={active}
                  onClick={() =>
                    handleModelChange(model.id)
                  }
                  className={`rounded-xl border p-4
                              text-left transition ${
                    active
                      ? 'border-blue-500 bg-blue-50 ring-1 ring-blue-500'
                      : 'border-slate-200 hover:border-blue-300'
                  }`}
                >
                  <Icon
                    size={23}
                    className={
                      active
                        ? 'text-blue-600'
                        : 'text-slate-500'
                    }
                  />

                  <p className="mt-3 text-sm font-semibold
                                text-slate-800">
                    {model.name}
                  </p>

                  <p className="mt-1 text-xs leading-relaxed
                                text-slate-500">
                    {model.description}
                  </p>
                </button>
              )
            })}
          </div>
        </div>


        {/* Error message */}
        {error && (
          <div
            role="alert"
            className="flex items-center gap-3
                       rounded-lg border border-red-200
                       bg-red-50 p-4 text-sm text-red-700"
          >
            <AlertCircle size={20} />
            {error}
          </div>
        )}


        {/* Analyze button */}
        <button
          type="submit"
          disabled={loading || !review.trim()}
          className="flex w-full items-center
                     justify-center gap-2 rounded-lg
                     bg-blue-600 px-5 py-3
                     font-medium text-white
                     transition hover:bg-blue-700
                     disabled:bg-slate-300"
        >
          {loading
            ? <LoaderCircle
                size={20}
                className="animate-spin"
              />
            : <ScanText size={20} />
          }

          {loading
            ? 'Analyzing Review...'
            : 'Analyze Review'}
        </button>
      </form>


      {/* Results section */}
      <section aria-live="polite">
        <h2 className="mb-4 text-xl font-semibold
                       text-slate-900">
          Analysis Results
        </h2>

        {loading && (
          <div className="flex min-h-48 items-center
                          justify-center gap-3 rounded-xl
                          border border-slate-200
                          bg-white text-slate-500">

            <LoaderCircle className="animate-spin" />

            Processing review with selected model...
          </div>
        )}

        {!result && !loading && (
          <div className="rounded-xl border border-dashed
                          border-slate-300 bg-white
                          p-12 text-center">

            <ScanText
              size={40}
              className="mx-auto text-slate-300"
            />

            <p className="mt-4 font-medium text-slate-600">
              No analysis results yet
            </p>

            <p className="mt-2 text-sm text-slate-400">
              Enter a review and select a model
              to begin classification.
            </p>
          </div>
        )}

        {result && result.models && (
          <div className="space-y-4">

            {/* Model agreement */}
            <div className={`flex items-start gap-3
                             rounded-xl border p-4 ${
              result.agreement
                ? 'border-blue-200 bg-blue-50 text-blue-800'
                : 'border-amber-200 bg-amber-50 text-amber-800'
            }`}>

              {result.agreement
                ? <CheckCircle2 size={22} />
                : <AlertTriangle size={22} />
              }

              <div>
                <p className="font-semibold">
                  {result.agreement
                    ? 'Models Agree'
                    : 'Models Disagree'}
                </p>

                <p className="mt-1 text-sm">
                  {result.summary}
                </p>
              </div>
            </div>

            <div className="grid gap-4 md:grid-cols-2">

              <PredictionCard
                result={result.models.svm}
              />

              <PredictionCard
                result={result.models.distilbert}
              />
            </div>
          </div>
        )}

        {result && !result.models && (
          <PredictionCard result={result} />
        )}
      </section>


      {/* Research limitations */}
      <section className="flex items-start gap-3
                          rounded-xl border
                          border-slate-200 bg-slate-100 p-5">

        <Info
          size={22}
          className="shrink-0 text-slate-500"
        />

        <div>
          <h3 className="text-sm font-semibold
                         text-slate-700">
            Research Use and Limitations
          </h3>

          <p className="mt-2 text-sm leading-relaxed
                        text-slate-600">
            These models were trained on labeled hotel
            review datasets. Predictions are experimental
            and should not be treated as definitive
            evidence of AI authorship or deception.
            Human-written reviews can also be deceptive.
            Model agreement does not guarantee correctness.
            DistilBERT processes a maximum of 256 tokens
            per review, so longer inputs may be truncated.
            Performance may decline on unfamiliar datasets,
            writing styles, and AI generators.
          </p>
        </div>
      </section>
    </div>
  )
}
