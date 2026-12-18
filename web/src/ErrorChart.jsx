import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  ReferenceLine,
  Tooltip,
} from 'recharts';

export default function ErrorChart({ errors, compact, money }) {
  return (
    <div className="overflow-hidden">
      <ResponsiveContainer width="100%" height={265}>
        <ScatterChart margin={{ right: 24, top: 10 }}>
          <CartesianGrid stroke="var(--color-border)" strokeDasharray="3 5" />
          <XAxis
            type="number"
            dataKey="price"
            name="Estimate"
            tickFormatter={compact}
            fontSize={11}
            minTickGap={28}
          />
          <YAxis type="number" dataKey="error" name="Error" tickFormatter={compact} fontSize={11} />
          <ReferenceLine y={0} stroke="var(--color-muted-foreground)" />
          <Tooltip
            formatter={money}
            contentStyle={{
              background: 'var(--color-card)',
              borderColor: 'var(--color-border)',
              borderRadius: 10,
            }}
          />
          <Scatter
            data={errors}
            fill="var(--color-voltage)"
            fillOpacity={0.6}
            isAnimationActive={false}
          />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );
}
