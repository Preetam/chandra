package agent_test

import (
	"testing"
	"time"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestEvalMZ(t *testing.T) {
	now := time.Date(2026, time.December, 12, 3, 30, 0, 0, time.UTC)

	for name, tc := range map[string]struct{ source, want string }{
		"whole numbers and decimals mix":    {`(- 12684.15 4150)`, `8534.15`},
		"binary rounding is hidden":         {`(* 1.15 800)`, `920`},
		"rounding reaches nested values":    {`{"totals" [(* 1.15 800)]}`, `{"totals":[920]}`},
		"printed text comes first":          {`(print "tax") 3`, "tax\n3"},
		"now is household time":             {`(time.now)`, `2026-12-11T19:30:00-08:00`},
		"days count from today":             {`(time.days-between (time.now) "2026-12-31")`, `20`},
		"winter times are household":        {`(time.parse "2026-12-12T09:00:00")`, `2026-12-12T09:00:00-08:00`},
		"summer times are household":        {`(time.parse "2027-05-12T09:00:00")`, `2027-05-12T09:00:00-07:00`},
		"other offsets show as household":   {`(time.parse "2027-01-24T04:00:00Z")`, `2027-01-23T20:00:00-08:00`},
		"a day later across a clock change": {`(time.add-date "2027-03-13T09:00:00" 0 0 1)`, `2027-03-14T09:00:00-07:00`},
		"average pace":                      {`(time.format-duration (mean (map ["11m16s" "10m51s" "9m43s"] time.duration)))`, `10m36.666666667s`},
	} {
		t.Run(name, func(t *testing.T) {
			got, err := agent.EvalMZ(t.Context(), tc.source, now)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}

	for name, source := range map[string]string{
		"an empty program":          ` `,
		"a missing parenthesis":     `(+ 1 (* 2 3)`,
		"division by zero":          `(/ 1 0)`,
		"reading files":             `(fs.read "/etc/passwd")`,
		"a program that never ends": `(define loop (lambda (n) (loop (+ n 1)))) (loop 0)`,
	} {
		t.Run("rejects "+name, func(t *testing.T) {
			_, err := agent.EvalMZ(t.Context(), source, now)
			assert.Error(t, err)
		})
	}

	t.Run("each call starts fresh", func(t *testing.T) {
		_, err := agent.EvalMZ(t.Context(), `(define x 1)`, now)
		require.NoError(t, err)

		_, err = agent.EvalMZ(t.Context(), `x`, now)
		assert.Error(t, err)
	})
}
