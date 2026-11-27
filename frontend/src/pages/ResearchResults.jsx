
import { useEffect, useState } from 'react'

import {
  ChartNoAxesCombined,
  LoaderCircle,
  AlertCircle,
  Info,
  Image,
} from 'lucide-react'

import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'

import { api } from '../services/api'

const tabs = [
  { id: 'overview', name: 'Model Comparison' },
  { id: 'external', name: 'Generalization' },
  { id: 'cross_task', name: 'Cross-Task Generalization' },
  { id: 'robustness', name: 'Robustness & Statistics' },
  { id: 'errors', name: 'Error Analysis' },
  { id: 'linguistic', name: 'Linguistic Analysis' },
]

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

function Panel({ title, description, children }) {
  return (
    <section className={panelClass}>
      <h2 className="text-lg font-semibold text-slate-900">
        {title}
      </h2>

      {description && (
        <p className="mt-1 text-sm text-slate-500">
          {description}
        </p>
      )}

      <div className="mt-5">
        {children}
      </div>
    </section>
  )
}

function StatCard({ label, value, description }) {
  return (
    <div className={panelClass}>
      <p className="text-sm font-medium text-slate-500">
        {label}
      </p>

      <p className="mt-2 text-2xl font-bold text-slate-900">
        {value}
      </p>

      {description && (
        <p className="mt-2 text-xs text-slate-500">
          {description}
        </p>
      )}
    </div>
  )
}

function Notice({ children }) {
  return (
    <div className="flex items-start gap-3 rounded-lg
                    border border-slate-200
                    bg-slate-50 p-4">

      <Info
        size={20}
        className="shrink-0 text-blue-600"
      />

      <div className="text-sm leading-relaxed
                      text-slate-600">
        {children}
      </div>
    </div>
  )
}

function DataTable({ rows, columns }) {
  if (!rows?.length) {
    return (
      <p className="text-sm text-slate-500">
        No records available.
      </p>
    )
  }

  const fields = columns || Object.keys(rows[0]).map(
    (key) => ({
      key,
      label: key.replaceAll('_', ' '),
    })
  )

  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">

        <thead className="border-b border-slate-200
                          bg-slate-50 text-slate-600">
          <tr>
            {fields.map((field) => (
              <th
                key={field.key}
                className="whitespace-nowrap px-4 py-3
                           font-medium capitalize"
              >
                {field.label}
              </th>
            ))}
          </tr>
        </thead>

        <tbody>
          {rows.map((row, index) => (
            <tr
              key={index}
              className="border-b border-slate-100
                         hover:bg-slate-50"
            >
              {fields.map((field) => {
                const value = row[field.key]

                return (
                  <td
                    key={field.key}
                    className="whitespace-nowrap
                               px-4 py-3 text-slate-700"
                  >
                    {field.format
                      ? field.format(value)
                      : formatValue(value)}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function formatValue(value) {
  if (value == null) return '—'

  if (typeof value === 'boolean') {
    return value ? 'Yes' : 'No'
  }

  if (typeof value === 'number') {
    if (Number.isInteger(value)) {
      return value.toLocaleString()
    }

    if (Math.abs(value) < 0.0001 && value !== 0) {
      return value.toExponential(3)
    }

    return Number(value.toFixed(4)).toString()
  }

  if (typeof value === 'object') {
    return JSON.stringify(value)
  }

  return String(value)
}

function AccuracyChart({ models }) {
  const chartData = models.map((model) => ({
    model: model.model,
    Accuracy: Number(
      (model.accuracy * 100).toFixed(2)
    ),
  }))

  return (
    <div className="h-72 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={chartData}
          margin={{
            top: 10,
            right: 10,
            left: 0,
            bottom: 30,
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
            angle={-12}
            textAnchor="end"
            tick={{ fontSize: 11 }}
          />

          <YAxis
            domain={[0, 100]}
            tickFormatter={(value) => `${value}%`}
            tick={{ fontSize: 12 }}
          />

          <Tooltip
            formatter={(value) => `${value}%`}
          />

          <Bar
            dataKey="Accuracy"
            fill="#2563eb"
            radius={[5, 5, 0, 0]}
            maxBarSize={65}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function ModelTable({ models }) {
  return (
    <DataTable
      rows={models}
      columns={[
        { key: 'model', label: 'Model' },
        {
          key: 'accuracy',
          label: 'Accuracy',
          format: percent,
        },
        {
          key: 'precision',
          label: 'Precision',
          format: percent,
        },
        {
          key: 'recall',
          label: 'Recall',
          format: percent,
        },
        {
          key: 'f1_score',
          label: 'F1-score',
          format: percent,
        },
        {
          key: 'macro_f1',
          label: 'Macro F1',
          format: percent,
        },
        {
          key: 'test_samples',
          label: 'Test samples',
        },
      ]}
    />
  )
}

function ModelComparison({ overview, matrices }) {
  const [selectedMatrix, setSelectedMatrix] =
    useState('')

  const availableMatrices =
    matrices.confusion_matrices.filter(
      (item) => item.available
    )

  const activeMatrix = availableMatrices.find(
    (item) =>
      `${item.experiment_id}/${item.model_id}` ===
      selectedMatrix
  )

  return (
    <div className="space-y-6">

      {overview.experiments.map((experiment) => (
        <Panel
          key={experiment.id}
          title={experiment.name}
          description={
            `${experiment.dataset} · ${experiment.evaluation}`
          }
        >
          <AccuracyChart models={experiment.models} />

          <ModelTable models={experiment.models} />

          <p className="mt-4 text-xs text-slate-500">
            Classification task: {experiment.classification_task}.
            Precision, recall and F1-score refer to the
            positive class.
          </p>
        </Panel>
      ))}

      <Panel
        title="Recorded Confusion Matrices"
        description="Explore the original experimental visualizations."
      >
        <select
          value={selectedMatrix}
          onChange={(event) =>
            setSelectedMatrix(event.target.value)
          }
          className="w-full rounded-lg border
                     border-slate-300 bg-white
                     px-4 py-3 text-sm"
        >
          <option value="">
            Select an experiment and model
          </option>

          {availableMatrices.map((item) => (
            <option
              key={`${item.experiment_id}/${item.model_id}`}
              value={`${item.experiment_id}/${item.model_id}`}
            >
              {item.experiment_id.replaceAll('_', ' ')}
              {' — '}
              {item.model_id.replaceAll('_', ' ')}
            </option>
          ))}
        </select>

        {activeMatrix ? (
          <img
            key={selectedMatrix}
            src={api.getConfusionMatrixUrl(
              activeMatrix.experiment_id,
              activeMatrix.model_id
            )}
            alt="Recorded experimental confusion matrix"
            className="mx-auto mt-6 max-h-[550px]
                       max-w-full object-contain"
          />
        ) : (
          <div className="py-12 text-center text-slate-400">
            <Image size={36} className="mx-auto" />

            <p className="mt-3 text-sm">
              Select a confusion matrix to view it.
            </p>
          </div>
        )}
      </Panel>
    </div>
  )
}

function Generalization({ external, overview }) {
  const svm = external.models.svm
  const bert = external.models.distilbert

  const chartData = [
    {
      evaluation: 'Hotel-disjoint',
      SVM: Number(
        (svm.internal_accuracy * 100).toFixed(2)
      ),
      DistilBERT: Number(
        (bert.internal_accuracy * 100).toFixed(2)
      ),
    },
    {
      evaluation: 'External',
      SVM: Number(
        (svm.external_metrics.accuracy * 100).toFixed(2)
      ),
      DistilBERT: Number(
        (bert.external_metrics.accuracy * 100).toFixed(2)
      ),
    },
  ]

  const externalExperiment = overview.experiments.find(
    (item) => item.id === 'external_generalization'
  )

  return (
    <div className="space-y-6">

      <div className="grid gap-4 sm:grid-cols-2">
        <StatCard
          label="Linear SVM — External Accuracy"
          value={percent(svm.external_metrics.accuracy)}
          description={
            `Decline: ${(svm.accuracy_decline * 100)
              .toFixed(2)} percentage points`
          }
        />

        <StatCard
          label="DistilBERT — External Accuracy"
          value={percent(bert.external_metrics.accuracy)}
          description={
            `Decline: ${(bert.accuracy_decline * 100)
              .toFixed(2)} percentage points`
          }
        />
      </div>

      <Panel
        title="Cross-Dataset Generalization"
        description="Hotel-disjoint versus external evaluation"
      >
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData}>

              <CartesianGrid
                strokeDasharray="3 3"
                vertical={false}
              />

              <XAxis
                dataKey="evaluation"
                tick={{ fontSize: 12 }}
              />

              <YAxis
                domain={[0, 100]}
                tickFormatter={(value) => `${value}%`}
              />

              <Tooltip
                formatter={(value) => `${value}%`}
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
      </Panel>

      {externalExperiment && (
        <Panel title="External Evaluation Metrics">
          <ModelTable models={externalExperiment.models} />
        </Panel>
      )}

      <Notice>
        Both models were trained on MAiDE-up reviews.
        The external evaluation changes both the review
        dataset and the AI generator. Consequently, the
        performance decline cannot be attributed solely
        to the change in AI generator.
      </Notice>
    </div>
  )
}

function CrossTaskGeneralization({ cross, matrices }) {
  const [selectedMatrix, setSelectedMatrix] =
    useState('')

  const models = cross.models || []
  const methodology = cross.methodology || {}
  const bestModel = cross.best_observed_transfer_model

  const availableMatrices =
    matrices.confusion_matrices.filter(
      (item) =>
        item.available &&
        item.experiment_id === 'cross_task'
    )

  const activeMatrix = availableMatrices.find(
    (item) => item.model_id === selectedMatrix
  )

  const chartData = models.map((model) => ({
    model: model.model,
    Internal: Number(
      (model.internal_accuracy * 100).toFixed(2)
    ),
    Transfer: Number(
      (model.cross_task_accuracy * 100).toFixed(2)
    ),
    Decline: Number(
      (model.accuracy_decline * 100).toFixed(2)
    ),
  }))

  const methodologyRows = [
    {
      parameter: 'Training dataset',
      value: cross.training_dataset,
    },
    {
      parameter: 'Evaluation dataset',
      value: cross.evaluation_dataset,
    },
    {
      parameter: 'Source classification task',
      value: cross.source_task,
    },
    {
      parameter: 'Target classification task',
      value: cross.target_task,
    },
    {
      parameter: 'Random seed',
      value: methodology.random_state,
    },
    {
      parameter: 'Classical training samples',
      value: methodology.classical_training_samples,
    },
    {
      parameter: 'Transformer training samples',
      value: methodology.transformer_training_samples,
    },
    {
      parameter: 'Transformer validation samples',
      value: methodology.transformer_validation_samples,
    },
    {
      parameter: 'Internal test reviews',
      value: cross.internal_test_reviews,
    },
    {
      parameter: 'Cross-task test reviews',
      value: cross.cross_task_test_reviews,
    },
    {
      parameter: 'Target fine-tuning',
      value: cross.target_fine_tuning,
    },
    {
      parameter: 'Exact normalized text overlap',
      value: methodology.exact_normalized_overlap,
    },
    {
      parameter: 'Internal baseline',
      value: methodology.internal_baseline,
    },
  ]

  const labelMapping = Object.entries(
    methodology.label_mapping || {}
  ).map(([label, mapping]) => ({
    label,
    source: mapping.source,
    target: mapping.target,
  }))

  return (
    <div className="space-y-6">

      <Panel
        title="Cross-Task Generalization"
        description="Traditional deception detection to AI-generated review detection"
      >
        <p className="text-sm leading-relaxed text-slate-600">
          This experiment investigates whether models trained
          to distinguish truthful from deceptive reviews can
          generalize to the detection of AI-generated reviews
          without additional training on the target dataset.
        </p>

        <div className="mt-5 grid gap-4 sm:grid-cols-2">

          <div className="rounded-lg border border-blue-200
                          bg-blue-50 p-4">

            <p className="text-xs font-semibold uppercase
                          tracking-wide text-blue-600">
              Source task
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
              Target task
            </p>

            <p className="mt-2 font-semibold text-slate-900">
              {cross.evaluation_dataset}
            </p>

            <p className="mt-1 text-sm text-slate-600">
              {cross.target_task}
            </p>
          </div>

        </div>
      </Panel>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">

        <StatCard
          label="Models Evaluated"
          value={cross.total_models}
          description="Classical ML and transformer models"
        />

        <StatCard
          label="Internal Test Reviews"
          value={formatValue(cross.internal_test_reviews)}
          description="Traditional deception detection"
        />

        <StatCard
          label="Cross-Task Test Reviews"
          value={formatValue(cross.cross_task_test_reviews)}
          description="Human-written and AI-generated reviews"
        />

        <StatCard
          label="Best Observed Transfer Accuracy"
          value={percent(bestModel?.accuracy)}
          description={bestModel?.model}
        />

      </div>

      <Panel
        title="Experimental Methodology"
        description="Training configuration and evaluation design"
      >
        <DataTable
          rows={methodologyRows}
          columns={[
            { key: 'parameter', label: 'Parameter' },
            { key: 'value', label: 'Configuration' },
          ]}
        />
      </Panel>

      <Panel
        title="Source-to-Target Label Mapping"
        description="Operational mapping used for cross-task evaluation"
      >
        <DataTable
          rows={labelMapping}
          columns={[
            { key: 'label', label: 'Numeric Label' },
            { key: 'source', label: 'Source Class' },
            { key: 'target', label: 'Target Class' },
          ]}
        />

        <div className="mt-5">
          <Notice>
            This mapping is an experimental convention.
            AI-generated reviews are not necessarily
            deceptive, and human-written reviews are not
            necessarily truthful. The two classification
            tasks represent different concepts.
          </Notice>
        </div>
      </Panel>

      <Panel
        title="Internal versus Cross-Task Accuracy"
        description="Performance before and after transfer to the target task"
      >
        <div className="h-96 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              margin={{
                top: 10,
                right: 15,
                left: 0,
                bottom: 50,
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
              />

              <Tooltip
                formatter={(value) =>
                  `${Number(value).toFixed(2)}%`
                }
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

        <Notice>
          Internal accuracy is taken from each model's
          corresponding cross-task experiment. These paired
          internal results are used to calculate the
          performance decline.
        </Notice>
      </Panel>

      <Panel
        title="Cross-Task Performance Comparison"
        description="Recorded evaluation metrics for all five models"
      >
        <DataTable
          rows={models}
          columns={[
            {
              key: 'model',
              label: 'Model',
            },
            {
              key: 'model_type',
              label: 'Model Type',
            },
            {
              key: 'internal_accuracy',
              label: 'Internal Accuracy',
              format: percent,
            },
            {
              key: 'cross_task_accuracy',
              label: 'Transfer Accuracy',
              format: percent,
            },
            {
              key: 'accuracy_decline',
              label: 'Accuracy Decline',
              format: percentagePoints,
            },
            {
              key: 'cross_task_precision',
              label: 'Precision',
              format: percent,
            },
            {
              key: 'cross_task_recall',
              label: 'Recall',
              format: percent,
            },
            {
              key: 'cross_task_f1',
              label: 'F1-score',
              format: percent,
            },
            {
              key: 'cross_task_macro_f1',
              label: 'Macro F1',
              format: percent,
            },
          ]}
        />

        <p className="mt-4 text-xs leading-relaxed
                      text-slate-500">
          Cross-task precision, recall and F1-score use
          AI-Generated as the positive class. Macro F1
          averages the F1-scores of both target classes.
          Accuracy decline is expressed in percentage points.
        </p>
      </Panel>

      <Panel
        title="Accuracy Decline Across Models"
        description="Difference between internal and cross-task accuracy"
      >
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              margin={{
                top: 10,
                right: 10,
                left: 0,
                bottom: 45,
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
                tickFormatter={(value) => `${value} pp`}
              />

              <Tooltip
                formatter={(value) =>
                  `${Number(value).toFixed(2)} pp`
                }
              />

              <Bar
                dataKey="Decline"
                name="Accuracy Decline"
                fill="#f59e0b"
                radius={[5, 5, 0, 0]}
                maxBarSize={65}
              />

            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>

      <Panel
        title="Cross-Task Confusion Matrices"
        description="Inspect classification outcomes on the target dataset"
      >
        <select
          value={selectedMatrix}
          onChange={(event) =>
            setSelectedMatrix(event.target.value)
          }
          className="w-full rounded-lg border
                     border-slate-300 bg-white
                     px-4 py-3 text-sm"
        >
          <option value="">
            Select a model
          </option>

          {availableMatrices.map((item) => (
            <option
              key={item.model_id}
              value={item.model_id}
            >
              {item.model_id.replaceAll('_', ' ')}
            </option>
          ))}
        </select>

        {activeMatrix ? (
          <img
            key={selectedMatrix}
            src={api.getConfusionMatrixUrl(
              activeMatrix.experiment_id,
              activeMatrix.model_id
            )}
            alt={`${selectedMatrix} cross-task confusion matrix`}
            className="mx-auto mt-6 max-h-[550px]
                       max-w-full object-contain"
          />
        ) : (
          <div className="py-12 text-center text-slate-400">
            <Image size={36} className="mx-auto" />

            <p className="mt-3 text-sm">
              Select a model to view its recorded
              cross-task confusion matrix.
            </p>
          </div>
        )}
      </Panel>

      <Panel
        title="Research Interpretation"
        description="Observed transfer performance"
      >
        {bestModel && (
          <p className="text-sm leading-relaxed text-slate-600">
            {bestModel.model} achieved the highest observed
            cross-task accuracy of {percent(bestModel.accuracy)}.
            This represents its performance on the target
            dataset without additional target-task fine-tuning.
            The result should be interpreted alongside the
            performance decline, class-specific metrics,
            experimental design and research limitations.
          </p>
        )}

        <div className="mt-5">
          <Notice>
            The observed performance differences are
            descriptive. They do not establish statistical
            superiority or demonstrate that a model can
            reliably detect AI-generated reviews across
            all datasets and generators.
          </Notice>
        </div>
      </Panel>

      <Panel
        title="Research Limitations"
        description="Important considerations when interpreting cross-task results"
      >
        <ul className="list-disc space-y-3 pl-5
                       text-sm leading-relaxed text-slate-600">

          {(cross.limitations || []).map(
            (limitation, index) => (
              <li key={index}>
                {limitation}
              </li>
            )
          )}

        </ul>
      </Panel>

    </div>
  )
}

function Robustness({ robustness, statistics }) {
  const runs = robustness.runs

  const chartData = runs.map((run) => ({
    seed: String(run.seed),
    Accuracy: Number(
      (run.accuracy * 100).toFixed(2)
    ),
  }))

  const test = statistics.statistical_test
  const paired = statistics.paired_comparison

  return (
    <div className="space-y-6">

      <div className="grid gap-4 sm:grid-cols-3">

        <StatCard
          label="Repeated Runs"
          value={robustness.total_runs}
        />

        <StatCard
          label="Mean Accuracy"
          value={percent(
            robustness.summary.mean.accuracy
          )}
        />

        <StatCard
          label="Hotel Overlap"
          value={
            robustness.zero_hotel_overlap
              ? 'None'
              : 'Detected'
          }
        />
      </div>

      <Panel
        title="Repeated Hotel-Disjoint Evaluation"
        description="Linear SVM performance across random seeds"
      >
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>

              <CartesianGrid strokeDasharray="3 3" />

              <XAxis dataKey="seed" />

              <YAxis
                domain={[0, 100]}
                tickFormatter={(value) => `${value}%`}
              />

              <Tooltip
                formatter={(value) => `${value}%`}
              />

              <Line
                type="linear"
                dataKey="Accuracy"
                stroke="#2563eb"
                strokeWidth={3}
                dot={{ r: 5 }}
              />

            </LineChart>
          </ResponsiveContainer>
        </div>

        <DataTable rows={runs} />
      </Panel>

      <Panel
        title="Statistical Model Comparison"
        description={test.name}
      >
        <div className="grid gap-4 sm:grid-cols-3">

          <StatCard
            label="Linear SVM Accuracy"
            value={percent(statistics.svm_accuracy)}
          />

          <StatCard
            label="DistilBERT Accuracy"
            value={percent(statistics.distilbert_accuracy)}
          />

          <StatCard
            label="p-value"
            value={Number(test.p_value).toFixed(4)}
            description={`Significance level: ${test.alpha}`}
          />
        </div>

        <div className="mt-5">
          <DataTable
            rows={Object.entries(paired).map(
              ([outcome, count]) => ({
                outcome: outcome.replaceAll('_', ' '),
                count,
              })
            )}
          />
        </div>

        <div className="mt-5">
          <Notice>
            {test.conclusion} A nonsignificant result
            does not establish that the models are
            equivalent.
          </Notice>
        </div>
      </Panel>
    </div>
  )
}

// Render aggregate tables without exposing review-level text.
function AggregateSections({ data, prefix = '' }) {
  return Object.entries(data || {}).map(([key, value]) => {
    const heading = key.replaceAll('_', ' ')
    const sectionKey = `${prefix}-${key}`

    if (Array.isArray(value)) {
      const isTable =
        value.length > 0 &&
        value.every(
          (item) =>
            item !== null &&
            typeof item === 'object' &&
            !Array.isArray(item)
        )

      return (
        <Panel key={sectionKey} title={heading}>
          {isTable ? (
            <DataTable rows={value} />
          ) : (
            <p className="text-sm text-slate-600">
              {value.map(formatValue).join(', ') || '—'}
            </p>
          )}
        </Panel>
      )
    }

    if (value && typeof value === 'object') {
      const entries = Object.entries(value)

      const isSummary = entries.every(
        ([, item]) =>
          item === null || typeof item !== 'object'
      )

      return (
        <Panel key={sectionKey} title={heading}>
          {isSummary ? (
            <div className="grid gap-5 sm:grid-cols-2
                            lg:grid-cols-3">
              {entries.map(([label, item]) => (
                <div key={label}>
                  <p className="text-xs capitalize
                                text-slate-500">
                    {label.replaceAll('_', ' ')}
                  </p>

                  <p className="mt-1 font-semibold
                                text-slate-800">
                    {formatValue(item)}
                  </p>
                </div>
              ))}
            </div>
          ) : (
            <div className="space-y-4">
              <AggregateSections
                data={value}
                prefix={sectionKey}
              />
            </div>
          )}
        </Panel>
      )
    }

    return (
      <div
        key={sectionKey}
        className="flex flex-wrap justify-between
                   gap-3 rounded-lg border
                   border-slate-200 bg-white p-4"
      >
        <span className="text-sm capitalize text-slate-500">
          {heading}
        </span>

        <span className="text-sm font-medium text-slate-800">
          {formatValue(value)}
        </span>
      </div>
    )
  })
}

export default function ResearchResults() {
  const [activeTab, setActiveTab] = useState('overview')
  const [data, setData] = useState({})
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    let cancelled = false

    async function loadResults() {
      setLoading(true)
      setError('')

      try {
        let response

        if (activeTab === 'overview') {
          const [overview, matrices] = await Promise.all([
            api.getOverview(),
            api.getConfusionMatrices(),
          ])

          response = { overview, matrices }

        } else if (activeTab === 'external') {
          const [overview, external] = await Promise.all([
            api.getOverview(),
            api.getExternalGeneralization(),
          ])

          response = { overview, external }

        } else if (activeTab === 'cross_task') {
          const [cross, matrices] = await Promise.all([
            api.getCrossTaskGeneralization(),
            api.getConfusionMatrices(),
          ])

          response = { cross, matrices }

        } else if (activeTab === 'robustness') {
          const [robustness, statistics] =
            await Promise.all([
              api.getRobustness(),
              api.getStatisticalComparison(),
            ])

          response = { robustness, statistics }

        } else if (activeTab === 'errors') {
          response = {
            errors: await api.getErrorAnalysis(),
          }

        } else {
          response = {
            linguistic: await api.getLinguisticAnalysis(),
          }
        }

        if (!cancelled) {
          setData(response)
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

    loadResults()

    return () => {
      cancelled = true
    }
  }, [activeTab])

  function changeTab(tab) {
    if (tab === activeTab) return

    setLoading(true)
    setData({})
    setError('')
    setActiveTab(tab)
  }

  return (
    <div className="space-y-8">

      <section>
        <p className="text-sm font-semibold text-blue-600">
          EXPERIMENTAL FINDINGS
        </p>

        <h1 className="mt-2 text-3xl font-bold
                       tracking-tight text-slate-900
                       sm:text-4xl">
          Research Results
        </h1>

        <p className="mt-3 max-w-3xl leading-relaxed
                      text-slate-500">
          Explore recorded experimental evaluations,
          model comparisons, robustness, external
          generalization, cross-task transfer and
          linguistic error patterns.
        </p>
      </section>

      <div className="flex items-start gap-3 rounded-xl
                      border border-blue-200
                      bg-blue-50 p-4">

        <ChartNoAxesCombined
          className="shrink-0 text-blue-600"
        />

        <div>
          <p className="text-sm font-semibold text-blue-800">
            Recorded Research Results
          </p>

          <p className="mt-1 text-sm text-blue-700">
            This page presents previously completed
            experiments. Viewing these results does not
            retrain models or modify research files.
          </p>
        </div>
      </div>

      <nav className="flex flex-wrap gap-2 rounded-xl
                      border border-slate-200
                      bg-white p-2 shadow-sm">

        {tabs.map((tab) => (
          <button
            key={tab.id}
            onClick={() => changeTab(tab.id)}
            aria-pressed={activeTab === tab.id}
            className={`rounded-lg px-4 py-3
                        text-sm font-medium transition ${
              activeTab === tab.id
                ? 'bg-blue-600 text-white'
                : 'text-slate-600 hover:bg-slate-100'
            }`}
          >
            {tab.name}
          </button>
        ))}
      </nav>

      {loading && (
        <div className="flex min-h-64 items-center
                        justify-center gap-3
                        text-slate-500">

          <LoaderCircle className="animate-spin" />

          Loading recorded results...
        </div>
      )}

      {!loading && error && (
        <div
          role="alert"
          className="flex items-center gap-3
                     rounded-xl border border-red-200
                     bg-red-50 p-5 text-red-700"
        >
          <AlertCircle />
          {error}
        </div>
      )}

      {!loading && !error && (
        <>
          {activeTab === 'overview' && data.overview && (
            <ModelComparison
              overview={data.overview}
              matrices={data.matrices}
            />
          )}

          {activeTab === 'external' && data.external && (
            <Generalization
              external={data.external}
              overview={data.overview}
            />
          )}

          {activeTab === 'cross_task' && data.cross && (
            <CrossTaskGeneralization
              cross={data.cross}
              matrices={data.matrices}
            />
          )}

          {activeTab === 'robustness' && data.robustness && (
            <Robustness
              robustness={data.robustness}
              statistics={data.statistics}
            />
          )}

          {activeTab === 'errors' && data.errors && (
            <div className="space-y-5">

              <AggregateSections data={data.errors} />

              <Notice>
                Error patterns and matched-subset
                evaluations help identify possible
                limitations. They do not establish
                the causal mechanism behind model errors.
              </Notice>
            </div>
          )}

          {activeTab === 'linguistic' && data.linguistic && (
            <div className="space-y-5">

              <AggregateSections data={data.linguistic} />

              <Notice>
                Linguistic differences are exploratory
                associations. Statistical significance
                after multiple-testing correction does
                not establish causation.
              </Notice>
            </div>
          )}
        </>
      )}
    </div>
  )
}
