
import { useEffect, useState } from 'react'

import {
  Database,
  Files,
  FlaskConical,
  ShieldCheck,
  AlertTriangle,
  LoaderCircle,
  AlertCircle,
  Info,
  CheckCircle2,
  Lock,
} from 'lucide-react'

import { api } from '../services/api'


const panelClass =
  'rounded-xl border border-slate-200 ' +
  'bg-white p-5 shadow-sm sm:p-6'


const classColors = [
  '#2563eb',
  '#14b8a6',
  '#d97706',
]


const splitColors = {
  train: '#2563eb',
  validation: '#d97706',
  test: '#14b8a6',
}


const formatNumber = (value) =>
  value == null ? '—' : Number(value).toLocaleString()


function StatCard({ label, value, icon: Icon }) {
  return (
    <div className={panelClass}>
      <div className="flex items-center justify-between">

        <div>
          <p className="text-sm font-medium text-slate-500">
            {label}
          </p>

          <p className="mt-2 text-3xl font-bold
                        text-slate-900">
            {value}
          </p>
        </div>

        <div className="rounded-xl bg-blue-50 p-3
                        text-blue-600">
          <Icon size={24} />
        </div>
      </div>
    </div>
  )
}


function DatasetCard({ dataset }) {
  const distribution = Object.entries(
    dataset.class_distribution || {}
  )

  const total = distribution.reduce(
    (sum, [, count]) => sum + Number(count),
    0
  )

  return (
    <section className={panelClass}>

      {/* Dataset heading */}
      <div className="flex flex-wrap items-start
                      justify-between gap-4">

        <div className="flex items-start gap-3">

          <div className="rounded-xl bg-blue-50 p-3
                          text-blue-600">
            <Database size={24} />
          </div>

          <div>
            <h2 className="text-lg font-semibold
                           text-slate-900">
              {dataset.name}
            </h2>

            <p className="mt-1 text-sm text-slate-500">
              {dataset.task}
            </p>
          </div>
        </div>

        <div className="text-right">
          <p className="text-2xl font-bold
                        text-slate-900">
            {formatNumber(dataset.total_reviews)}
          </p>

          <p className="text-xs text-slate-500">
            Dataset entries
          </p>
        </div>
      </div>


      {/* Availability */}
      <div className="mt-5 flex flex-wrap gap-2">

        <span className={`flex items-center gap-1.5
                          rounded-full px-3 py-1.5
                          text-xs font-medium ${
          dataset.available
            ? 'bg-emerald-50 text-emerald-700'
            : 'bg-red-50 text-red-700'
        }`}>
          {dataset.available
            ? <CheckCircle2 size={14} />
            : <AlertCircle size={14} />
          }

          {dataset.available
            ? 'Available'
            : 'Unavailable'}
        </span>

        <span className="flex items-center gap-1.5
                         rounded-full bg-slate-100
                         px-3 py-1.5 text-xs
                         font-medium text-slate-600">

          {dataset.training_supported
            ? <FlaskConical size={14} />
            : <Lock size={14} />
          }

          {dataset.training_supported
            ? 'Training supported'
            : 'Evaluation only'}
        </span>
      </div>


      {/* Class distribution */}
      <div className="mt-6">
        <h3 className="text-sm font-semibold
                       text-slate-700">
          Class Distribution
        </h3>

        {total > 0 ? (
          <>
            <div className="mt-3 flex h-5
                            overflow-hidden
                            rounded-lg bg-slate-100">

              {distribution.map(([label, count], index) => (
                <div
                  key={label}
                  title={`${label}: ${count}`}
                  style={{
                    width: `${count / total * 100}%`,
                    backgroundColor:
                      classColors[index % classColors.length],
                  }}
                />
              ))}
            </div>

            <div className="mt-4 grid gap-3
                            sm:grid-cols-2">

              {distribution.map(([label, count], index) => (
                <div
                  key={label}
                  className="flex items-center
                             justify-between gap-3
                             rounded-lg bg-slate-50 p-3"
                >
                  <div className="flex items-center gap-2">

                    <span
                      className="h-3 w-3 rounded-sm"
                      style={{
                        backgroundColor:
                          classColors[index % classColors.length],
                      }}
                    />

                    <span className="text-sm
                                     text-slate-600">
                      {label}
                    </span>
                  </div>

                  <div className="text-right">
                    <p className="text-sm font-semibold
                                  text-slate-800">
                      {formatNumber(count)}
                    </p>

                    <p className="text-xs text-slate-500">
                      {(count / total * 100).toFixed(2)}%
                    </p>
                  </div>
                </div>
              ))}
            </div>
          </>
        ) : (
          <p className="mt-3 text-sm text-slate-500">
            Class distribution unavailable.
          </p>
        )}
      </div>


      {/* Supported evaluation methods */}
      <div className="mt-6 border-t
                      border-slate-100 pt-4">

        <p className="text-sm font-semibold
                      text-slate-700">
          Supported Training Partitions
        </p>

        <div className="mt-3 flex flex-wrap gap-2">

          {dataset.supported_splits?.length > 0 ? (
            dataset.supported_splits.map((split) => (
              <span
                key={split}
                className="rounded-lg border
                           border-slate-200 bg-slate-50
                           px-3 py-2 text-xs
                           text-slate-600"
              >
                {split === 'hotel'
                  ? 'Hotel-disjoint split'
                  : split === 'random'
                    ? 'Random stratified split'
                    : split}
              </span>
            ))
          ) : (
            <p className="text-sm text-slate-500">
              Reserved for external evaluation.
            </p>
          )}
        </div>
      </div>
    </section>
  )
}


function PartitionCard({ name, data }) {
  const partitions = data.partitions || []

  const overlap = Object.entries(
    data.hotel_overlap || {}
  ).filter(([, value]) => value !== null)

  const noOverlap =
    overlap.length > 0 &&
    overlap.every(([, value]) => value === 0)

  return (
    <section className={panelClass}>

      <div className="flex flex-wrap items-center
                      justify-between gap-3">

        <div>
          <h3 className="text-lg font-semibold
                         text-slate-900">
            {name}
          </h3>

          <p className="mt-1 text-sm text-slate-500">
            {formatNumber(data.total_hotels)} hotels
            {' · '}
            {formatNumber(data.total_reviews)} reviews
          </p>
        </div>

        <span className={`flex items-center gap-2
                          rounded-full px-3 py-1.5
                          text-xs font-medium ${
          noOverlap
            ? 'bg-emerald-50 text-emerald-700'
            : 'bg-amber-50 text-amber-700'
        }`}>
          {noOverlap
            ? <ShieldCheck size={16} />
            : <AlertTriangle size={16} />
          }

          {noOverlap
            ? 'Zero hotel overlap'
            : 'Check partition overlap'}
        </span>
      </div>


      {/* Partition visualization */}
      <div className="mt-6 flex h-10
                      overflow-hidden rounded-lg">

        {partitions.map((partition) => {
          const percentage = data.total_reviews
            ? partition.reviews / data.total_reviews * 100
            : 0

          return (
            <div
              key={partition.split}
              className="flex items-center
                         justify-center text-xs
                         font-semibold text-white"
              style={{
                width: `${percentage}%`,
                backgroundColor:
                  splitColors[partition.split] || '#64748b',
              }}
              title={
                `${partition.split}: ${percentage.toFixed(0)}%`
              }
            >
              {percentage.toFixed(0)}%
            </div>
          )
        })}
      </div>

      <div className="mt-3 flex flex-wrap gap-4">

        {partitions.map((partition) => (
          <div
            key={partition.split}
            className="flex items-center gap-2"
          >
            <span
              className="h-3 w-3 rounded-sm"
              style={{
                backgroundColor:
                  splitColors[partition.split],
              }}
            />

            <span className="text-xs capitalize
                             text-slate-600">
              {partition.split}
            </span>
          </div>
        ))}
      </div>


      {/* Partition table */}
      <div className="mt-6 overflow-x-auto">

        <table className="w-full text-left text-sm">
          <thead className="border-b border-slate-200
                            bg-slate-50 text-slate-600">

            <tr>
              {[
                'Partition',
                'Hotels',
                'Reviews',
                'Human',
                'AI',
              ].map((heading) => (
                <th
                  key={heading}
                  className="whitespace-nowrap
                             px-4 py-3 font-medium"
                >
                  {heading}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {partitions.map((partition) => (
              <tr
                key={partition.split}
                className="border-b border-slate-100"
              >
                <td className="px-4 py-4 capitalize
                               font-medium text-slate-700">
                  {partition.split}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(partition.hotels)}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(partition.reviews)}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(partition.human_reviews)}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(partition.ai_reviews)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>


      {/* Hotel overlap audit */}
      <div className="mt-6 rounded-lg
                      border border-slate-200
                      bg-slate-50 p-4">

        <h4 className="text-sm font-semibold
                       text-slate-700">
          Hotel Overlap Audit
        </h4>

        <div className="mt-3 grid gap-3
                        sm:grid-cols-3">

          {overlap.map(([key, value]) => (
            <div key={key}>
              <p className="text-xs capitalize
                            text-slate-500">
                {key.replaceAll('_', ' / ')}
              </p>

              <p className={`mt-1 text-lg font-bold ${
                value === 0
                  ? 'text-emerald-700'
                  : 'text-red-700'
              }`}>
                {value}
              </p>
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}


export default function Datasets() {

function OttTransformerPartitionCard({ data }) {
  const partitions = data.partitions || []

  const partitionLabels = {
    train: 'Training',
    validation: 'Validation',
    test: 'Testing',
  }

  return (
    <section className={panelClass}>

      {/* Dataset heading */}
      <div className="flex flex-wrap items-center
                      justify-between gap-3">

        <div>
          <h3 className="text-lg font-semibold
                         text-slate-900">
            {data.model}
          </h3>

          <p className="mt-1 text-sm text-slate-500">
            {data.dataset}
          </p>

          <p className="mt-1 text-sm text-slate-500">
            {data.evaluation}
            {' · '}
            Random seed: {data.random_state}
          </p>
        </div>

        <div className="text-right">

          <p className="text-2xl font-bold
                        text-slate-900">
            {formatNumber(data.total_reviews)}
          </p>

          <p className="text-xs text-slate-500">
            Total reviews
          </p>

        </div>
      </div>

      {/* Class balance */}
      <div className="mt-5 grid gap-3 sm:grid-cols-2">

        <div className="rounded-lg border
                        border-blue-200 bg-blue-50 p-4">

          <p className="text-sm font-medium
                        text-blue-700">
            Truthful Reviews
          </p>

          <p className="mt-2 text-2xl font-bold
                        text-slate-900">
            {formatNumber(data.total_truthful)}
          </p>

        </div>

        <div className="rounded-lg border
                        border-teal-200 bg-teal-50 p-4">

          <p className="text-sm font-medium
                        text-teal-700">
            Deceptive Reviews
          </p>

          <p className="mt-2 text-2xl font-bold
                        text-slate-900">
            {formatNumber(data.total_deceptive)}
          </p>

        </div>

      </div>

      {/* Partition visualization */}
      <div className="mt-6">

        <h4 className="text-sm font-semibold
                       text-slate-700">
          Training, Validation and Testing Distribution
        </h4>

        <div className="mt-4 flex h-10
                        overflow-hidden rounded-lg">

          {partitions.map((partition) => {
            const percentage = data.total_reviews
              ? partition.reviews /
                data.total_reviews * 100
              : 0

            return (
              <div
                key={partition.split}
                className="flex items-center
                           justify-center text-xs
                           font-semibold text-white"
                style={{
                  width: `${percentage}%`,
                  backgroundColor:
                    splitColors[partition.split] ||
                    '#64748b',
                }}
                title={
                  `${partitionLabels[partition.split]}: ` +
                  `${formatNumber(partition.reviews)} reviews`
                }
              >
                {percentage.toFixed(0)}%
              </div>
            )
          })}

        </div>

        {/* Partition legend */}
        <div className="mt-3 flex flex-wrap gap-4">

          {partitions.map((partition) => (
            <div
              key={partition.split}
              className="flex items-center gap-2"
            >
              <span
                className="h-3 w-3 rounded-sm"
                style={{
                  backgroundColor:
                    splitColors[partition.split] ||
                    '#64748b',
                }}
              />

              <span className="text-xs text-slate-600">
                {partitionLabels[partition.split] ||
                  partition.split}
              </span>
            </div>
          ))}

        </div>
      </div>

      {/* Partition table */}
      <div className="mt-6 overflow-x-auto">

        <table className="w-full text-left text-sm">

          <thead className="border-b border-slate-200
                            bg-slate-50 text-slate-600">

            <tr>
              {[
                'Partition',
                'Reviews',
                'Truthful',
                'Deceptive',
                'Percentage',
              ].map((heading) => (
                <th
                  key={heading}
                  className="whitespace-nowrap
                             px-4 py-3 font-medium"
                >
                  {heading}
                </th>
              ))}
            </tr>

          </thead>

          <tbody>

            {partitions.map((partition) => (
              <tr
                key={partition.split}
                className="border-b border-slate-100
                           text-slate-600"
              >

                <td className="px-4 py-4 font-medium
                               text-slate-700">
                  {partitionLabels[partition.split] ||
                    partition.split}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(partition.reviews)}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(
                    partition.truthful_reviews
                  )}
                </td>

                <td className="px-4 py-4">
                  {formatNumber(
                    partition.deceptive_reviews
                  )}
                </td>

                <td className="px-4 py-4">
                  {data.total_reviews
                    ? (
                        partition.reviews /
                        data.total_reviews * 100
                      ).toFixed(2)
                    : '0.00'}
                  %
                </td>

              </tr>
            ))}

          </tbody>

          <tfoot className="bg-slate-50 font-semibold
                            text-slate-800">

            <tr>
              <td className="px-4 py-3">
                Total
              </td>

              <td className="px-4 py-3">
                {formatNumber(data.total_reviews)}
              </td>

              <td className="px-4 py-3">
                {formatNumber(data.total_truthful)}
              </td>

              <td className="px-4 py-3">
                {formatNumber(data.total_deceptive)}
              </td>

              <td className="px-4 py-3">
                100%
              </td>
            </tr>

          </tfoot>

        </table>

      </div>

      {/* Partition methodology */}
      <div className="mt-6 rounded-lg border
                      border-slate-200 bg-slate-50 p-4">

        <h4 className="text-sm font-semibold
                       text-slate-700">
          Partition Methodology
        </h4>

        <div className="mt-3 space-y-3 text-sm
                        leading-relaxed text-slate-600">

          <p>
            <strong>Training partition:</strong>
            {' '}
            Used to fine-tune DistilBERT for
            truthful versus deceptive review
            classification.
          </p>

          <p>
            <strong>Validation partition:</strong>
            {' '}
            Used to monitor performance during
            fine-tuning and select the best model
            checkpoint based on validation F1-score.
          </p>

          <p>
            <strong>Testing partition:</strong>
            {' '}
            Reserved for internal evaluation after
            training and checkpoint selection.
          </p>

          <p>
            Stratified partitioning preserves the
            balanced truthful and deceptive class
            distribution across all three partitions.
          </p>

        </div>

      </div>

      {/* Classical and transformer comparison */}
      <div className="mt-4 flex items-start gap-3
                      rounded-lg border border-blue-200
                      bg-blue-50 p-4">

        <Info
          size={20}
          className="shrink-0 text-blue-600"
        />

        <div>

          <h4 className="text-sm font-semibold
                         text-slate-800">
            Classical and Transformer Training Differences
          </h4>

          <p className="mt-2 text-sm leading-relaxed
                        text-slate-600">
            In the cross-task experiment, classical
            machine learning models used 1,280 Ott
            training reviews and 320 internal test
            reviews. DistilBERT divided the development
            partition into 1,024 training reviews
            and 256 validation reviews, while retaining
            320 internal test reviews.
          </p>

          <p className="mt-2 text-sm leading-relaxed
                        text-slate-600">
            This difference in training configuration
            should be considered when comparing
            classical and transformer performance.
          </p>

        </div>

      </div>

    </section>
  )
}

  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')


  useEffect(() => {
    let cancelled = false

    async function loadDatasets() {
      try {
        const [datasetResponse, splitResponse] =
          await Promise.all([
            api.getDatasets(),
            api.getDatasetSplits(),
          ])

        if (!cancelled) {
          setData({
            datasets: datasetResponse.datasets,
            splits: splitResponse,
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

    loadDatasets()

    return () => {
      cancelled = true
    }
  }, [])


  if (loading) {
    return (
      <div className="flex min-h-[60vh] items-center
                      justify-center gap-3
                      text-slate-500">

        <LoaderCircle className="animate-spin" />

        Loading research datasets...
      </div>
    )
  }


  if (error) {
    return (
      <div
        role="alert"
        className="flex items-center gap-3
                   rounded-xl border border-red-200
                   bg-red-50 p-5 text-red-700"
      >
        <AlertCircle />

        Unable to load datasets: {error}
      </div>
    )
  }


  const datasets = data.datasets

  const totalReviews = datasets.reduce(
    (sum, dataset) =>
      sum + (dataset.total_reviews || 0),
    0
  )

  const trainingDatasets = datasets.filter(
    (dataset) =>
      dataset.training_supported && dataset.available
  ).length

  const splits = data.splits


  return (
    <div className="space-y-8">

      {/* Page heading */}
      <section>
        <p className="text-sm font-semibold text-blue-600">
          DATASET MANAGEMENT
        </p>

        <h1 className="mt-2 text-3xl font-bold
                       tracking-tight text-slate-900
                       sm:text-4xl">
          Research Datasets
        </h1>

        <p className="mt-3 max-w-3xl leading-relaxed
                      text-slate-500">
          Explore dataset characteristics, class
          distributions, supported evaluation methods,
          hotel-disjoint experimental partitions,
          transformer training partitions and
          cross-task dataset usage.
        </p>
      </section>


      {/* Summary statistics */}
      <section className="grid gap-4 sm:grid-cols-3">

        <StatCard
          label="Research Datasets"
          value={datasets.length}
          icon={Database}
        />

        <StatCard
          label="Dataset Entries"
          value={formatNumber(totalReviews)}
          icon={Files}
        />

        <StatCard
          label="Available Training Datasets"
          value={trainingDatasets}
          icon={FlaskConical}
        />
      </section>


      {/* Dataset inventory */}
      <section className="space-y-5">

        <h2 className="text-xl font-semibold
                       text-slate-900">
          Dataset Inventory
        </h2>

        {datasets.map((dataset) => (
          <DatasetCard
            key={dataset.id}
            dataset={dataset}
          />
        ))}
      </section>


      {/* Partition analysis */}
      <section className="space-y-5">

        <div>
          <h2 className="text-xl font-semibold
                         text-slate-900">
            Hotel-Disjoint Dataset Partitioning
          </h2>

          <p className="mt-2 text-sm text-slate-500">
            {splits.dataset} · {splits.evaluation}
          </p>
        </div>

        <PartitionCard
          name="Linear SVM"
          data={splits.models.svm}
        />

        <PartitionCard
          name="DistilBERT"
          data={splits.models.distilbert}
        />


        {/* Shared test hotels */}
        <div className={`flex items-start gap-3
                         rounded-xl border p-5 ${
          splits.same_test_hotels
            ? 'border-emerald-200 bg-emerald-50'
            : 'border-amber-200 bg-amber-50'
        }`}>

          {splits.same_test_hotels
            ? <ShieldCheck
                size={24}
                className="shrink-0 text-emerald-600"
              />
            : <AlertTriangle
                size={24}
                className="shrink-0 text-amber-600"
              />
          }

          <div>
            <h3 className="font-semibold text-slate-800">
              Test Hotel Consistency
            </h3>

            <p className="mt-2 text-sm leading-relaxed
                          text-slate-600">
              {splits.same_test_hotels
                ? 'Linear SVM and DistilBERT were evaluated on the same set of test hotels, supporting a more consistent model comparison.'
                : 'The models do not share identical test hotel sets. Comparisons should account for differences in evaluation partitions.'}
            </p>
          </div>
        </div>
      </section>


      {/* Ott transformer partition analysis */}
      <section className="space-y-5">

        <div>
          <h2 className="text-xl font-semibold
                         text-slate-900">
            Traditional Deception Dataset Partitioning
          </h2>

          <p className="mt-2 text-sm text-slate-500">
            Deceptive Opinion Spam Corpus
            {' · '}
            Transformer training and evaluation
          </p>
        </div>

        {splits.ott_transformer ? (
          <OttTransformerPartitionCard
            data={splits.ott_transformer}
          />
        ) : (
          <div className={panelClass}>
            <p className="text-sm text-slate-500">
              Ott transformer partition information
              is currently unavailable.
            </p>
          </div>
        )}

      </section>

      {/* Cross-task dataset usage */}
      <section className={panelClass}>

        <h2 className="text-lg font-semibold
                       text-slate-900">
          Cross-Task Dataset Usage
        </h2>

        <p className="mt-2 text-sm leading-relaxed
                      text-slate-500">
          Dataset roles in the transfer experiment
          from traditional deception detection to
          AI-generated review detection.
        </p>

        <div className="mt-5 grid gap-4 sm:grid-cols-2">

          {/* Source dataset */}
          <div className="rounded-lg border
                          border-blue-200 bg-blue-50 p-4">

            <p className="text-xs font-semibold
                          uppercase tracking-wide
                          text-blue-600">
              Source Dataset
            </p>

            <h3 className="mt-2 font-semibold
                           text-slate-900">
              Deceptive Opinion Spam Corpus
            </h3>

            <p className="mt-2 text-sm text-slate-600">
              Truthful versus deceptive reviews
            </p>

            <p className="mt-4 text-2xl font-bold
                          text-slate-900">
              {formatNumber(
                splits.ott_transformer?.total_reviews
              )}
            </p>

            <p className="mt-1 text-xs text-slate-500">
              Source dataset reviews
            </p>

            <p className="mt-3 text-sm leading-relaxed
                          text-slate-600">
              Used for source-task model training,
              transformer validation and internal
              deception detection evaluation.
            </p>

          </div>

          {/* Target dataset */}
          <div className="rounded-lg border
                          border-teal-200 bg-teal-50 p-4">

            <p className="text-xs font-semibold
                          uppercase tracking-wide
                          text-teal-600">
              Target Dataset
            </p>

            <h3 className="mt-2 font-semibold
                           text-slate-900">
              MAiDE-up English
            </h3>

            <p className="mt-2 text-sm text-slate-600">
              Human-written versus AI-generated reviews
            </p>

            <p className="mt-4 text-2xl font-bold
                          text-slate-900">
              {formatNumber(
                datasets.find(
                  (dataset) => dataset.id === 'maide'
                )?.total_reviews
              )}
            </p>

            <p className="mt-1 text-xs text-slate-500">
              Target dataset reviews
            </p>

            <p className="mt-3 text-sm leading-relaxed
                          text-slate-600">
              Used as the target evaluation dataset
              without additional target-task training
              in the cross-task experiment.
            </p>

          </div>

        </div>

        {/* Label mapping */}
        <div className="mt-6 overflow-x-auto">

          <h3 className="mb-3 text-sm font-semibold
                         text-slate-700">
            Operational Label Mapping
          </h3>

          <table className="w-full text-left text-sm">

            <thead className="border-b border-slate-200
                              bg-slate-50 text-slate-600">

              <tr>
                <th className="px-4 py-3 font-medium">
                  Numeric Label
                </th>

                <th className="px-4 py-3 font-medium">
                  Source Class
                </th>

                <th className="px-4 py-3 font-medium">
                  Target Class
                </th>
              </tr>

            </thead>

            <tbody className="text-slate-600">

              <tr className="border-b border-slate-100">
                <td className="px-4 py-3">0</td>
                <td className="px-4 py-3">Truthful</td>
                <td className="px-4 py-3">Human-Written</td>
              </tr>

              <tr className="border-b border-slate-100">
                <td className="px-4 py-3">1</td>
                <td className="px-4 py-3">Deceptive</td>
                <td className="px-4 py-3">AI-Generated</td>
              </tr>

            </tbody>

          </table>

        </div>

        {/* Research limitations */}
        <div className="mt-5 flex items-start gap-3
                        rounded-lg border border-slate-200
                        bg-slate-50 p-4">

          <Info
            size={20}
            className="shrink-0 text-blue-600"
          />

          <div className="space-y-3 text-sm
                          leading-relaxed text-slate-600">

            <p>
              The label mapping is an experimental
              convention rather than an assertion
              that traditional deception and AI
              authorship are equivalent.
              AI-generated reviews are not necessarily
              deceptive, and human-written reviews
              are not necessarily truthful.
            </p>

            <p>
              Exact normalized text overlap checks
              between the relevant source development
              reviews and target evaluation reviews
              returned zero matches. However, these
              checks do not exclude semantic
              similarities or prior language model
              pretraining exposure.
            </p>

            <p>
              MAiDE-up is also used for training in
              separate AI-generated review detection
              experiments. Its role as an evaluation-only
              target applies specifically to the
              cross-task transfer experiment.
            </p>

          </div>

        </div>

      </section>


      {/* Research integrity */}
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
            Dataset Integrity and Limitations
          </h3>

          <div className="mt-2 space-y-3 text-sm
                          leading-relaxed text-slate-600">

            <p>
              Hotel-disjoint partitioning prevents the
              same hotel from appearing across training,
              validation and testing partitions within
              the corresponding experiment.
            </p>

            <p>
              The Ott/Llama external dataset is reserved
              for evaluation of models trained on
              MAiDE-up. It is not used for training
              those models.
            </p>

            <p>
              Combined dataset entry counts do not
              necessarily represent unique reviews
              across all datasets. The datasets also
              differ in their sources, collection
              procedures and labeling objectives.
            </p>

            <p>
              This interface exposes aggregate dataset
              statistics rather than individual review
              records. Original dataset files remain
              unchanged.
            </p>
          </div>
        </div>
      </section>
    </div>
  )
}
