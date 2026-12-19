import { lazy, Suspense, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  House,
  Database,
  RotateCcw,
  Pin,
  SlidersHorizontal,
  ChartNoAxesColumn,
  LoaderCircle,
} from 'lucide-react';
const ErrorChart = lazy(() => import('./ErrorChart'));
import { Card, Toggle } from './ui';
import { Dropdown } from './Select';
import './style.css';

const initial = {
  OverallQual: 7,
  GrLivArea: 1700,
  TotalBsmtSF: 950,
  YearBuilt: 2003,
  GarageArea: 500,
  FullBath: 2,
  Neighborhood: 'Blmngtn',
};
const fields = [
  ['OverallQual', 'Overall quality', 1, 10, 1],
  ['YearBuilt', 'Year built', 1900, 2010, 1],
  ['GrLivArea', 'Living area', 500, 5000, 50],
  ['TotalBsmtSF', 'Basement', 0, 3000, 50],
  ['GarageArea', 'Garage', 0, 1400, 25],
  ['FullBath', 'Full bathrooms', 1, 4, 1],
];
const areas = {
  Blmngtn: 'Bloomington Heights',
  Blueste: 'Bluestem',
  BrDale: 'Briardale',
  BrkSide: 'Brookside',
  ClearCr: 'Clear Creek',
  CollgCr: 'College Creek',
  Crawfor: 'Crawford',
  GrnHill: 'Green Hills',
  IDOTRR: 'Iowa DOT and Rail Road',
  Landmrk: 'Landmark',
  MeadowV: 'Meadow Village',
  Mitchel: 'Mitchell',
  NAmes: 'North Ames',
  NPkVill: 'Northpark Villa',
  NWAmes: 'Northwest Ames',
  NoRidge: 'Northridge',
  NridgHt: 'Northridge Heights',
  OldTown: 'Old Town',
  SWISU: 'South and West of Iowa State University',
  SawyerW: 'Sawyer West',
  Somerst: 'Somerset',
  StoneBr: 'Stone Brook',
  Timber: 'Timberland',
};
const money = (n) =>
  n.toLocaleString('en-US', { style: 'currency', currency: 'USD', maximumFractionDigits: 0 });
const compact = (n) => `${n < 0 ? '−' : ''}$${Math.abs(n) / 1000}k`;
const short = (name) => name.replace(' Regressor', '');
const muted = 'text-xs text-muted-foreground';
const action =
  'flex items-center gap-1.5 rounded-md border border-border px-3 py-2 text-xs font-medium hover:bg-muted disabled:opacity-50';

function useData(url, body) {
  const [result, set] = useState({});
  const [retry, again] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(
      async () => {
        try {
          const response = await fetch(url, {
            signal: controller.signal,
            ...(body && {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(body),
            }),
          });
          if (!response.ok) throw Error();
          const data = await response.json();
          if (!controller.signal.aborted) set({ data, body });
        } catch {
          if (!controller.signal.aborted) set({ error: true, body });
        }
      },
      body ? 100 : 0,
    );
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [url, body, retry]);
  return {
    ...result,
    pending: result.body !== body || (!result.data && !result.error),
    retry: () => {
      set({});
      again(retry + 1);
    },
  };
}

function Distribution({ bins, price }) {
  const [hover, setHover] = useState(null);
  const max = Math.max(800000, Math.ceil(price / 200000) * 200000);
  const peak = Math.max(...bins.map((b) => b.count));
  const counts = new Map(bins.map((b) => [b.price, b.count]));
  const bin = Math.floor(price / 10000) * 10000;
  return (
    <figure className="mt-5">
      <figcaption className={`flex justify-between ${muted}`}>
        <span>Sale prices · 2006–2010</span>
        <span>
          {hover === null
            ? '$10k intervals'
            : `${compact(hover)} to ${compact(hover + 10000)} · ${counts.get(hover) || 0} sales`}
        </span>
      </figcaption>
      <div
        className="relative mt-3 flex h-32 items-end gap-px sm:h-40 sm:gap-0.5"
        onPointerLeave={() => setHover(null)}
      >
        {[0, 50, 100].map((y) => (
          <div
            key={y}
            className="absolute inset-x-0 border-t border-dashed border-border"
            style={{ top: y + '%' }}
          />
        ))}
        {Array.from({ length: max / 10000 }, (_, i) => i * 10000).map((n) => (
          <div
            className="relative flex h-full flex-1 items-end"
            key={n}
            onPointerEnter={() => setHover(n)}
          >
            <div
              className="w-full rounded-t-sm bg-voltage"
              style={{
                height: `${((counts.get(n) || 0) / peak) * 90}%`,
                opacity: n === bin || hover === n ? 1 : 0.48,
              }}
            />
          </div>
        ))}
        <div
          className="pointer-events-none absolute inset-y-0 border-l border-voltage"
          style={{ left: `${(price / max) * 100}%` }}
        >
          <span className="absolute -left-[4.5px] -top-1 size-2 rounded-full bg-voltage" />
        </div>
      </div>
      <div className={`flex justify-between pt-2 ${muted}`}>
        {[0, 1, 2, 3, 4].map((i) => (
          <span key={i}>{i ? compact((max * i) / 4) : '$0'}</span>
        ))}
      </div>
    </figure>
  );
}

function Controls({ house, setHouse, options }) {
  const change = (key, value) => setHouse((prev) => ({ ...prev, [key]: value }));
  return (
    <Card className="p-5 sm:p-6">
      <div className="flex items-center justify-between">
        <h2>
          <SlidersHorizontal size={17} />
          Property details
        </h2>
        <button className={action} onClick={() => setHouse(initial)}>
          <RotateCcw size={13} />
          Reset
        </button>
      </div>
      <label htmlFor="neighborhood" className="mt-5 block text-sm">
        Neighborhood
      </label>
      <Dropdown
        id="neighborhood"
        label="Neighborhood"
        value={house.Neighborhood}
        onChange={(value) => change('Neighborhood', value)}
        className="mt-2 w-full"
        options={options}
        names={areas}
      />
      <div className="mt-5 grid grid-cols-2 gap-x-6 gap-y-3">
        {fields.map(([key, label, min, max, step]) => {
          const value = house[key];
          const display =
            key === 'YearBuilt'
              ? value
              : value.toLocaleString('en-US') +
                (max >= 1000 ? ' ft²' : key === 'OverallQual' ? '/10' : '');
          return (
            <label key={key} className="min-w-0 text-sm">
              <span className="flex flex-wrap items-center justify-between gap-1">
                {label}
                <span className="text-voltage">{display}</span>
              </span>
              <input
                type="range"
                className="angle-slider"
                aria-label={label}
                aria-valuetext={String(display)}
                value={value}
                min={min}
                max={max}
                step={step}
                onChange={(e) => change(key, +e.target.value)}
                style={{ '--angle-fill': `${(100 * (value - min)) / (max - min)}%` }}
              />
            </label>
          );
        })}
      </div>
      <p className={muted}>All five models use only these seven inputs.</p>
    </Card>
  );
}

function Estimate({ summary }) {
  const [house, setHouse] = useState(initial);
  const [saved, pin] = useState(null);
  const { data, pending, error, retry } = useData('/api/estimate', house);
  const best = summary.scores[0].Model;
  const price = data?.[best];
  const diff = price - saved?.[best];
  return (
    <>
      <Card className="p-5 sm:p-6">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-sm text-muted-foreground">Estimated historical sale price</p>
            <div className="my-1 flex items-center gap-3">
              <output
                aria-busy={pending}
                className="text-4xl font-semibold tracking-tight sm:text-[42px]"
              >
                {data ? money(price) : '…'}
              </output>
              {pending && (
                <LoaderCircle className="animate-spin motion-reduce:animate-none" size={16} />
              )}
            </div>
            <p className={muted}>
              {best}
              {saved && ` · ${diff > 0 ? '+' : ''}${money(diff)} vs. ${money(saved[best])}`}
            </p>
          </div>
          <button
            className={action}
            disabled={!data || pending}
            onClick={() => pin(saved ? null : data)}
          >
            <Pin size={14} />
            {saved ? 'Clear comparison' : 'Pin estimate'}
          </button>
        </div>
        {error ? (
          <Failure retry={retry} />
        ) : data ? (
          <Distribution bins={summary.distribution} price={price} />
        ) : (
          <div className="h-44" />
        )}
      </Card>
      <div className="mt-4 grid gap-4 lg:grid-cols-[1.25fr_1fr]">
        <Controls house={house} setHouse={setHouse} options={summary.areas} />
        <Card className="p-5 sm:p-6">
          <h2>
            <ChartNoAxesColumn size={18} />
            Model estimates
          </h2>
          <div className="mt-4 divide-y divide-border">
            {data &&
              summary.scores.map(({ Model: name }) => (
                <div key={name} className="flex items-center justify-between gap-2 py-3.5 text-sm">
                  <span className={name === best ? 'text-voltage' : ''}>{short(name)}</span>
                  <div className="text-right font-medium">
                    {money(data[name])}
                    {saved && (
                      <p className={muted}>
                        {data[name] > saved[name] ? '+' : ''}
                        {money(data[name] - saved[name])}
                      </p>
                    )}
                  </div>
                </div>
              ))}
          </div>
          <p className={`mt-3 ${muted}`}>
            {best} had the lowest validation RMSE. Its average absolute error on the test set was{' '}
            {money(summary.test['MAE ($)'])}.
          </p>
        </Card>
      </div>
    </>
  );
}

function Analysis({ summary: { scores, errors, importance, test } }) {
  const [metric, choose] = useState('RMSE ($)');
  const metrics = ['RMSE ($)', 'MAE ($)', 'R²', 'MAPE (%)'];
  const rows = [...scores].sort(
    (a, b) => (a[metric] - b[metric]) * (metric === 'R²' ? -1 : 1),
  );
  return (
    <div className="grid gap-4">
      <Card className="p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2>Model performance</h2>
          <Dropdown
            label="Metric"
            value={metric}
            onChange={choose}
            options={metrics}
            className="w-full sm:w-44"
          />
        </div>
        <p className={`mt-2 ${muted}`}>
          Average across five validation folds · {metric === 'R²' ? 'Higher' : 'Lower'} is better
        </p>
        {rows.map((row, i) => (
          <div
            className="mt-5 grid grid-cols-[minmax(7rem,1fr)_2fr_4rem] items-center gap-2 text-sm sm:grid-cols-[10rem_1fr_6rem]"
            key={row.Model}
          >
            {short(row.Model)}
            <div className="rounded-full bg-muted">
              <div
                className={`h-2 rounded-full ${i ? 'bg-zinc-500' : 'bg-voltage'}`}
                style={{
                  width: `${(row[metric] / Math.max(...scores.map((s) => s[metric]))) * 100}%`,
                }}
              />
            </div>
            <span className="text-right">
              {metric.includes('$')
                ? money(row[metric])
                : metric === 'R²' ? row[metric].toFixed(4) : `${row[metric].toFixed(2)}%`}
            </span>
          </div>
        ))}
      </Card>
      <Card className="p-5 sm:p-6">
        <h2>Test results · {short(scores[0].Model)}</h2>
        <p className="mt-3 text-sm">
          {errors.length} sales · RMSE {money(test['RMSE ($)'])} · MAE {money(test['MAE ($)'])}
          {' '}· R² {test['R²'].toFixed(4)} · MAPE {test['MAPE (%)'].toFixed(2)}%
        </p>
        <p className={`my-3 ${muted}`}>
          {scores[0].Model} · Each dot is a sale. Homes above zero sold for more than predicted.
        </p>
        <Suspense fallback={<div className="h-[265px]">Loading chart…</div>}>
          <ErrorChart errors={errors} compact={compact} money={money} />
        </Suspense>
        <p className={`${muted} text-center`}>Predicted sale price</p>
      </Card>
      <Card className="p-5 sm:p-6">
        <h2>Feature importance</h2>
        <p className={`mt-2 ${muted}`}>
          Gradient Boosting · Share of the model’s total feature importance
        </p>
        {importance.map(({ name, weight }) => (
          <div key={name} className="mt-3 flex items-center justify-between text-sm">
            <span>{name.replace(/([a-z])([A-Z])/g, '$1 $2').replaceAll('_', ' ')}</span>
            <span>{(weight * 100).toFixed(2)}%</span>
          </div>
        ))}
      </Card>
    </div>
  );
}

function Failure({ retry }) {
  return (
    <div role="alert" className="mt-5 flex items-center gap-4 text-sm">
      Couldn’t reach the models.
      <button className={action} onClick={retry}>
        Retry
      </button>
    </div>
  );
}

function App() {
  const [tab, select] = useState('Estimate');
  const { data, error, retry } = useData('/api/summary');
  return (
    <main className="mx-auto max-w-5xl px-4 py-6 sm:px-8 sm:py-10">
      <header className="mb-5 flex flex-wrap items-center justify-between gap-3 sm:mb-7">
        <h1 className="flex items-center gap-3 text-xl font-semibold tracking-tight sm:text-2xl">
          <House className="text-voltage" />
          Ames Housing
        </h1>
        <div
          role="group"
          aria-label="Dashboard"
          className="flex gap-1 rounded-lg border border-border bg-card p-1"
        >
          {['Estimate', 'Analytics'].map((t) => (
            <Toggle key={t} aria-pressed={t === tab} onClick={() => select(t)}>
              {t}
            </Toggle>
          ))}
        </div>
      </header>
      {error ? (
        <Failure retry={retry} />
      ) : !data ? (
        <p role="status">Loading the five models…</p>
      ) : (
        <>
          <p className={`mb-3 flex items-center gap-2 ${muted}`}>
            <Database size={14} />
            Ames, Iowa · {data.sales.toLocaleString('en-US')} sales · 2006–2010 · No inflation adjustment
          </p>
          <div hidden={tab !== 'Estimate'}>
            <Estimate summary={data} />
          </div>
          {tab === 'Analytics' && <Analysis summary={data} />}
        </>
      )}
    </main>
  );
}

createRoot(document.getElementById('root')).render(<App />);
