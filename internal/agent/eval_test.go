package agent_test

import (
	"context"
	"testing"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/stretchr/testify/require"
)

func TestEvalCELMathDurationsAndDates(t *testing.T) {
	now := time.Date(2026, time.December, 11, 19, 30, 0, 0, agent.LoadTimezone())
	cases := []struct {
		name string
		expr string
		want string
	}{
		{
			name: "budget delta exact",
			expr: "12684.15 - (4150.0 + 3076.67 + 833.33 + 362.52 + 4053.01 + 525.04)",
			want: "-316.42",
		},
		{
			name: "pace diff in seconds",
			expr: `duration("11m16s") - duration("10m51s")`,
			want: "25s",
		},
		{
			name: "pace average via avg helper",
			expr: `avg([duration("11m16s"), duration("10m51s"), duration("9m43s"), duration("9m31s"), duration("9m49s")])`,
			want: "10m14s",
		},
		{
			name: "days helper and days_between",
			expr: `{"finish": timestamp("2026-12-12T00:00:00-08:00") + days(18), "until_fsa": int(math.round(days_between(now, timestamp("2026-12-31T19:30:00-08:00"))))}`,
			want: `{"finish":"2026-12-30T00:00:00-08:00","until_fsa":20}`,
		},
		{
			name: "days accepts double from math.ceil",
			expr: `timestamp("2026-12-13T00:00:00-08:00") + days(math.ceil(double(170 - 41) / 7.0) - 1.0)`,
			want: "2026-12-31T00:00:00-08:00",
		},
		{
			name: "nested list formats durations cleanly",
			expr: `[duration("11m16s") - duration("9m31s"), avg([10, 20, 30])]`,
			want: `["1m45s",20]`,
		},
		{
			name: "math helpers",
			expr: `math.greatest([4437, 4797, 4615]) - 4150`,
			want: "647",
		},
		{
			name: "reading days remaining",
			expr: `int(math.ceil(double(170 - 41) / 8.0))`,
			want: "17",
		},
		{
			name: "cel bind with rounding",
			expr: `cel.bind(monthly, 4578.05, math.round(monthly * 12.0 * 100.0) / 100.0)`,
			want: "54936.6",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := agent.EvalCEL(context.Background(), tc.expr, now)
			require.NoError(t, err)
			require.Equal(t, tc.want, got)
		})
	}
}

func TestEvalCELRejectsInvalidAndMixedTypesCleanly(t *testing.T) {
	_, err := agent.EvalCEL(context.Background(), "", time.Now())
	require.Error(t, err)

	_, err = agent.EvalCEL(context.Background(), "12684.15 - 4150", time.Now())
	require.Error(t, err)

	_, err = agent.EvalCEL(context.Background(), "1 / 0", time.Now())
	require.Error(t, err)
}
