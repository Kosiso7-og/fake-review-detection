
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import {
  BrainCircuit,
  Database,
  Files,
  ChartColumn,
  ScanText,
  FlaskConical,
  ChartNoAxesCombined,
  ArrowRight,
  AlertCircle,
  LoaderCircle,
  Info,
} from 'lucide-react'

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'

import { api } from '../services/api'

const panelClass =
  'rounded-xl border border-slate-200 ' +
  'bg-white p-5 shadow-sm sm:p-6'

const percent = (value) =>
  value == null
    ? '—'
    : `${(Number(value) * 100).toFixed(2)}%`

const percentagePoints = (value) =>
  value == null
    ? '—'
    : `${(Number(value) * 100).toFixed(2)} pp`

function StatCard({ title, value, icon: Icon, description }) {
  return (
    <div className="rounded-xl border border-slate-200
                    bg-white p-5 shadow-sm">

      <div className="flex items-start justify-between">

        <div>
          <p className="text-sm font-medium text-slate-500">
            {title}
          </p>

          <p className="mt-2 text-3xl font-bold
                        tracking-tight text-slate-900">
            {value}
          </p>
        </div>

        <div className="rounded-xl bg-blue-50 p-3
                        text-blue-600">
          <Icon size={23} />
        </div>
      </div>

      <p className="mt-3 text-xs text-slate-500">
        {description}
      </p>
    </div>
  )
}

function ResearchFinding({ title, children }) {
  return (
    <div className="rounded-lg border border-slate-200
                    bg-slate-50 p-4">

      <p className="text-sm font-semibold text-slate-800">
        {title}
      </p>

      <div className="mt-2 text-sm leading-relaxed
                      text-slate-600">
        {children}
      </div>
    </div>
  )
}

function ToolCard({
  title,
  description,
  path,
  icon: Icon,
  color = 'blue',
}) {
  const colorClass =
    color === 'teal'
      ? 'bg-teal-50 text-teal-600'
      : 'bg-blue-50 text-blue-600'

  return (
    <Link
      to={path}
      className="group rounded-xl border
                 border-slate-200 bg-white p-6
                 shadow-sm transition
                 hover:border-blue-300 hover:shadow-md"
    >
      <div className="flex items-center justify-between">

        <div className={`rounded-xl p-3 ${colorClass}`}>
          <Icon size={26} />
        </div>

        <ArrowRight
          size={20}
          className="text-slate-400
                     group-hover:text-blue-600"
        />
      </div>

      <h3 className="mt-4 font-semibold text-slate-900">
        {title}
      </h3>

      <p className="mt-2 text-sm leading-relaxed
                    text-slate-500">
        {description}
      </p>
    </Link>
  )
}

export default function Dashboard() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      try {
        const [overview, datasets, external, cross] =
          await Promise.all([
            api.getOverview(),
            api.getDatasets(),
            api.getExternalGeneralization(),
            api.getCrossTaskGeneralization(),
          ])

        if (!cancelled) {
          setData({
            overview,
            datasets,
            external,
            cross,
          })
        }

      } catch (err) {
        if (!cancelled) {
          setError(err.message)
        }

      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    }

    loadDashboard()

    return () => {
      cancelled = true
    }
  }, [])

  if (loading) {
    return (
      <div className="flex min-h-[60vh] items-center
                      justify-center gap-3 text-slate-500">

        <LoaderCircle className="animate-spin" />

        Loading research dashboard...
      </div>
    )
  }

  if (error) {
    return (
      <div
        role="alert"
        className="flex items-center gap-3 rounded-xl
                   border border-red-200 bg-red-50
                   p-5 text-red-700"
      >
        <AlertCircle />

        Unable to load dashboard: {error}
      </div>
    )
  }

  if (!data) {
    return null
  }

  const experiments = data.overview.experiments
  const datasets = data.datasets.datasets

  // Normalize equivalent model names when counting
  // distinct model architectures.
  const normalizeModelName = (name) => {
    const normalized = name.trim().toLowerCase()

    if (
      normalized === 'naive bayes' ||
      normalized === 'multinomial naive bayes'
    ) {
      return 'multinomial naive bayes'
    }

    if (
      normalized === 'svm' ||
      normalized === 'linear svm'
    ) {
      return 'linear svm'
    }

    return normalized
  }

  const modelCount = new Set(
    experiments.flatMap(
      (experiment) =>
        experiment.models.map(
          (model) => normalizeModelName(model.model)
        )
    )
  ).size

  // Count primary model evaluations displayed
  // in the research overview.
  const evaluationCount = experiments.reduce(
    (total, experiment) =>
      total + experiment.models.length,
    0
  )

  const reviewCount = datasets.reduce(
    (total, dataset) =>
      total + (dataset.total_reviews || 0),
    0
  )

  const svm = data.external.models.svm
  const distilbert = data.external.models.distilbert

  const cross = data.cross
  const crossModels = cross.models || []

  const bestTransfer =
    cross.best_observed_transfer_model

  const bestTransferDetails = crossModels.find(
    (model) => model.model === bestTransfer?.model
  )

  const classicalModels = crossModels.filter(
    (model) =>
      model.model_type === 'Classical Machine Learning'
  )

  const bestClassical = classicalModels.reduce(
    (best, model) =>
      !best ||
      model.cross_task_accuracy > best.cross_task_accuracy
        ? model
        : best,
    null
  )

  const transferAdvantage =
    bestTransfer && bestClassical
      ? bestTransfer.accuracy -
        bestClassical.cross_task_accuracy
      : null

  // External generalization comparison.
  const externalChartData = [
    {
      evaluation: 'Hotel-disjoint',
      SVM: Number(
        (svm.internal_accuracy * 100).toFixed(2)
      ),
      DistilBERT: Number(
        (distilbert.internal_accuracy * 100).toFixed(2)
      ),
    },
    {
      evaluation: 'External',
      SVM: Number(
        (svm.external_metrics.accuracy * 100).toFixed(2)
      ),
      DistilBERT: Number(
        (distilbert.external_metrics.accuracy * 100)
          .toFixed(2)
      ),
    },
  ]

  // Cross-task generalization comparison.
  const crossChartData = crossModels.map((model) => ({
    model:
      model.model === 'Multinomial Naive Bayes'
        ? 'Naive Bayes'
        : model.model,

    Internal: Number(
      (model.internal_accuracy * 100).toFixed(2)
    ),

    Transfer: Number(
      (model.cross_task_accuracy * 100).toFixed(2)
    ),
  }))

  return (
    <div className="space-y-8">

      {/* Page introduction */}
      <section>
        <p className="text-sm font-semibold text-blue-600">
          RESEARCH OVERVIEW
        </p>

        <h1 className="mt-2 text-3xl font-bold
                       tracking-tight text-slate-900
                       sm:text-4xl">
          Research Dashboard
        </h1>

        <p className="mt-3 max-w-3xl text-sm
                      leading-relaxed text-slate-500
                      sm:text-base">
          Comparative evaluation of machine learning
          and transformer-based models for detecting
          deceptive and AI-generated online reviews.
        </p>

        <p className="mt-2 max-w-3xl text-sm
                      leading-relaxed text-slate-500">
          Investigating classification performance,
          hotel-disjoint robustness, external
          generalization and cross-task transfer
          between traditional deception detection
          and AI-generated review detection.
        </p>
      </section>

      {/* Research statistics */}
      <section className="grid grid-cols-1 gap-4
                          sm:grid-cols-2 xl:grid-cols-4">

        <StatCard
          title="Model Architectures"
          value={modelCount}
          icon={BrainCircuit}
          description="Classical ML and transformer models"
        />

        <StatCard
          title="Research Datasets"
          value={datasets.length}
          icon={Database}
          description="Traditional and AI-generated reviews"
        />

        <StatCard
          title="Dataset Entries"
          value={reviewCount.toLocaleString()}
          icon={Files}
          description="Combined entries, not necessarily unique reviews"
        />

        <StatCard
          title="Model Evaluations"
          value={evaluationCount}
          icon={ChartColumn}
          description="Primary evaluations in the research overview"
        />

      </section>

      {/* Research scope */}
      <section className={panelClass}>

        <h2 className="text-lg font-semibold text-slate-900">
          Experimental Research Scope
        </h2>

        <p className="mt-1 text-sm text-slate-500">
          Overview of the completed primary experimental
          evaluations.
        </p>

        <div className="mt-5 grid gap-3
                        sm:grid-cols-2 xl:grid-cols-3">

          {experiments.map((experiment) => (
            <div
              key={experiment.id}
              className="rounded-lg border
                         border-slate-200 bg-slate-50 p-4"
            >
              <p className="text-sm font-semibold
                            text-slate-800">
                {experiment.name}
              </p>

              <p className="mt-2 text-xs
                            leading-relaxed text-slate-500">
                {experiment.dataset}
              </p>

              <p className="mt-3 text-sm font-medium
                            text-blue-600">
                {experiment.models.length}
                {' '}
                {experiment.models.length === 1
                  ? 'model evaluation'
                  : 'model evaluations'}
              </p>
            </div>
          ))}

        </div>

        <p className="mt-4 text-xs leading-relaxed
                      text-slate-500">
          The overview count represents primary displayed
          model evaluations. Additional repeated runs,
          paired internal baselines and diagnostic
          subset evaluations are reported separately.
        </p>

      </section>

      {/* External generalization chart */}
      <section className={panelClass}>

        <h2 className="text-lg font-semibold text-slate-900">
          External Generalization Performance
        </h2>

        <p className="mt-1 text-sm text-slate-500">
          Hotel-disjoint MAiDE-up evaluation versus
          external Ott/Llama evaluation
        </p>

        <div className="mt-6 h-80 w-full">

          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={externalChartData}
              barGap={8}
              margin={{
                top: 15,
                right: 10,
                left: 0,
                bottom: 5,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
                stroke="#e2e8f0"
              />

              <XAxis
                dataKey="evaluation"
                tick={{ fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />

              <YAxis
                domain={[0, 100]}
                tickFormatter={(value) => `${value}%`}
                tick={{ fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />

              <Tooltip
                formatter={(value) =>
                  `${Number(value).toFixed(2)}%`
                }
                cursor={{ fill: '#f1f5f9' }}
              />

              <Legend />

              <Bar
                dataKey="SVM"
                fill="#2563eb"
                radius={[5, 5, 0, 0]}
                maxBarSize={65}
              />

              <Bar
                dataKey="DistilBERT"
                fill="#14b8a6"
                radius={[5, 5, 0, 0]}
                maxBarSize={65}
              />

            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2">

          <StatCard
            title="SVM External Accuracy"
            value={percent(svm.external_metrics.accuracy)}
            icon={ChartColumn}
            description={
              `Decline: ${percentagePoints(
                svm.accuracy_decline
              )}`
            }
          />

          <StatCard
            title="DistilBERT External Accuracy"
            value={percent(
              distilbert.external_metrics.accuracy
            )}
            icon={BrainCircuit}
            description={
              `Decline: ${percentagePoints(
                distilbert.accuracy_decline
              )}`
            }
          />

        </div>

        <div className="mt-4">

          <ResearchFinding title="External generalization finding">
            External accuracy declined by{' '}
            {(svm.accuracy_decline * 100).toFixed(2)}
            {' '}percentage points for Linear SVM and{' '}
            {(distilbert.accuracy_decline * 100).toFixed(2)}
            {' '}percentage points for DistilBERT.

            These results highlight limitations in
            cross-dataset and cross-generator generalization.
            Because both the dataset and AI generator changed,
            the decline cannot be attributed solely to
            the generator.
          </ResearchFinding>

        </div>

      </section>

      {/* Cross-task generalization */}
      <section className={panelClass}>

        <h2 className="text-lg font-semibold text-slate-900">
          Cross-Task Generalization Performance
        </h2>

        <p className="mt-1 text-sm text-slate-500">
          Traditional deception detection to
          AI-generated review detection
        </p>

        <div className="mt-5 grid gap-4 sm:grid-cols-2">

          <div className="rounded-lg border border-blue-200
                          bg-blue-50 p-4">

            <p className="text-xs font-semibold uppercase
                          tracking-wide text-blue-600">
              Source dataset
            </p>

            <p className="mt-2 font-semibold text-slate-900">
              {cross.training_dataset}
            </p>

            <p className="mt-1 text-sm text-slate-600">
              {cross.source_task}
            </p>

          </div>

          <div className="rounded-lg border border-teal-200
                          bg-teal-50 p-4">

            <p className="text-xs font-semibold uppercase
                          tracking-wide text-teal-600">
              Target dataset
            </p>

            <p className="mt-2 font-semibold text-slate-900">
              {cross.evaluation_dataset}
            </p>

            <p className="mt-1 text-sm text-slate-600">
              {cross.target_task}
            </p>

          </div>

        </div>

        <div className="mt-6 h-96 w-full">

          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={crossChartData}
              barGap={5}
              margin={{
                top: 15,
                right: 10,
                left: 0,
                bottom: 35,
              }}
            >

              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
                stroke="#e2e8f0"
              />

              <XAxis
                dataKey="model"
                interval={0}
                angle={-15}
                textAnchor="end"
                height={65}
                tick={{ fontSize: 11 }}
              />

              <YAxis
                domain={[0, 100]}
                tickFormatter={(value) => `${value}%`}
                tick={{ fontSize: 12 }}
                axisLine={false}
                tickLine={false}
              />

              <Tooltip
                formatter={(value) =>
                  `${Number(value).toFixed(2)}%`
                }
                cursor={{ fill: '#f1f5f9' }}
              />

              <Legend />

              <Bar
                dataKey="Internal"
                name="Internal Deception Accuracy"
                fill="#2563eb"
                radius={[5, 5, 0, 0]}
                maxBarSize={45}
              />

              <Bar
                dataKey="Transfer"
                name="Cross-Task Transfer Accuracy"
                fill="#14b8a6"
                radius={[5, 5, 0, 0]}
                maxBarSize={45}
              />

            </BarChart>
          </ResponsiveContainer>

        </div>

        <div className="mt-4 grid gap-4
                        sm:grid-cols-2 xl:grid-cols-4">

          <StatCard
            title="Models Evaluated"
            value={cross.total_models}
            icon={BrainCircuit}
            description="Classical and transformer models"
          />

          <StatCard
            title="Target Test Reviews"
            value={
              Number(
                cross.cross_task_test_reviews
              ).toLocaleString()
            }
            icon={Files}
            description="No additional target-task training"
          />

          <StatCard
            title="Best Observed Transfer"
            value={percent(bestTransfer?.accuracy)}
            icon={ChartColumn}
            description={bestTransfer?.model}
          />

          <StatCard
            title="Best Transfer Model Decline"
            value={percentagePoints(
              bestTransferDetails?.accuracy_decline
            )}
            icon={ChartColumn}
            description="Relative to its paired internal baseline"
          />

        </div>

        <div className="mt-5 space-y-4">

          <ResearchFinding title="Cross-task generalization finding">

            {bestTransfer && (
              <p>
                {bestTransfer.model} achieved the highest
                observed cross-task accuracy of{' '}
                {percent(bestTransfer.accuracy)} without
                additional training on the target dataset.
              </p>
            )}

            {bestClassical && (
              <p className="mt-2">
                The strongest classical transfer result
                was obtained by {bestClassical.model},
                with an accuracy of{' '}
                {percent(bestClassical.cross_task_accuracy)}.
              </p>
            )}

            {transferAdvantage != null && (
              <p className="mt-2">
                The difference between the best observed
                transfer result and the strongest classical
                result was{' '}
                {(transferAdvantage * 100).toFixed(2)}
                {' '}percentage points. This difference
                is descriptive and was not tested for
                statistical significance.
              </p>
            )}

          </ResearchFinding>

          <div className="flex items-start gap-3
                          rounded-lg border border-slate-200
                          bg-slate-50 p-4">

            <Info
              size={20}
              className="shrink-0 text-blue-600"
            />

            <p className="text-sm leading-relaxed
                          text-slate-600">
              Traditional deception and AI authorship
              are distinct classification objectives.
              AI-generated reviews are not necessarily
              deceptive, and human-written reviews
              are not necessarily truthful.

              Differences in datasets and training
              configurations should also be considered
              when interpreting these results.
            </p>

          </div>

        </div>

        <Link
          to="/research"
          className="mt-5 inline-flex items-center gap-2
                     text-sm font-semibold text-blue-600
                     hover:text-blue-700"
        >
          Explore detailed research results
          <ArrowRight size={16} />
        </Link>

      </section>

      {/* Research interpretation */}
      <section className={panelClass}>

        <h2 className="text-lg font-semibold text-slate-900">
          Overall Research Interpretation
        </h2>

        <p className="mt-2 text-sm leading-relaxed
                      text-slate-500">
          The experimental results demonstrate why
          model evaluation should extend beyond
          performance on a single dataset.
        </p>

        <div className="mt-5 grid gap-4 md:grid-cols-2">

          <ResearchFinding title="In-domain classification">
            Classical machine learning and transformer
            models demonstrate strong performance
            on the evaluated internal classification
            tasks. However, internal accuracy alone
            does not establish generalization to
            unfamiliar review distributions.
          </ResearchFinding>

          <ResearchFinding title="Hotel-disjoint robustness">
            Hotel-disjoint evaluation reduces the
            risk of relying on hotel-specific patterns
            shared between training and testing.
            Repeated evaluations and paired statistical
            comparisons provide additional context
            for interpreting model performance.
          </ResearchFinding>

          <ResearchFinding title="External generalization">
            Performance decreases when models are
            evaluated on reviews from a different
            dataset and AI generator. This demonstrates
            the importance of external validation
            when assessing AI-generated review detectors.
          </ResearchFinding>

          <ResearchFinding title="Cross-task transfer">
            Models trained on traditional deception
            exhibit reduced performance when transferred
            to AI-generated review detection.
            The observed results suggest that the
            two classification tasks cannot be
            treated as interchangeable.
          </ResearchFinding>

        </div>

      </section>

      {/* Quick access */}
      <section>

        <h2 className="mb-4 text-lg font-semibold
                       text-slate-900">
          Research Tools
        </h2>

        <div className="grid gap-4 md:grid-cols-2">

          <ToolCard
            title="Review Detector"
            description="Analyze review text and compare predictions from Linear SVM and DistilBERT."
            path="/detector"
            icon={ScanText}
          />

          <ToolCard
            title="Experiment Lab"
            description="Configure experiments, train classical models, and evaluate pretrained transformers."
            path="/lab"
            icon={FlaskConical}
            color="teal"
          />

          <ToolCard
            title="Research Results"
            description="Explore recorded model evaluations, confusion matrices, robustness, statistical comparisons and generalization experiments."
            path="/research"
            icon={ChartNoAxesCombined}
          />

          <ToolCard
            title="Datasets"
            description="Inspect research datasets, class distributions, training and testing partitions, and dataset limitations."
            path="/datasets"
            icon={Database}
            color="teal"
          />

        </div>

      </section>

      {/* Research disclaimer */}
      <section className="rounded-xl border
                          border-slate-200 bg-white p-5">

        <div className="flex items-start gap-3">

          <Info
            size={20}
            className="shrink-0 text-blue-600"
          />

          <div>

            <p className="text-sm font-semibold text-slate-800">
              Research Use Notice
            </p>

            <p className="mt-2 text-sm leading-relaxed
                          text-slate-500">
              ReviewGuard is an experimental research
              platform developed as a computer science
              capstone project. Model predictions and
              recorded evaluation results should not
              be interpreted as definitive proof of
              review authenticity, deception or
              AI authorship.
            </p>

          </div>

        </div>

      </section>

    </div>
  )
}
