package agent

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/Preetam/mz"
)

// EvalMZ runs a Mazaa program and returns anything it printed followed by its
// last value. Each call is a new session with no access to files or the network;
// mz's default limits bound the work. now is what time.now reports.
func EvalMZ(ctx context.Context, source string, now time.Time) (string, error) {
	if strings.TrimSpace(source) == "" {
		return "", errors.New("source is required")
	}

	rt := mz.New(mz.Config{DefaultTimeLocation: LoadTimezone()})
	if err := rt.Register("time.now", "Current household time.", func(context.Context, []any) (any, error) {
		return now, nil
	}); err != nil {
		return "", fmt.Errorf("register time.now: %w", err)
	}

	result, err := rt.Eval(ctx, source)
	if err != nil {
		return "", err
	}

	value, err := rt.Format(ctx, roundFloats(result.Value))
	if err != nil {
		return "", err
	}

	return result.Output + value, nil
}

// roundFloats keeps 12 significant digits, so binary rounding never reaches a
// reply: 1.15 * 800 reads as 920 instead of 919.9999999999999.
func roundFloats(value any) any {
	switch v := value.(type) {
	case float64:
		rounded, err := strconv.ParseFloat(strconv.FormatFloat(v, 'g', 12, 64), 64)
		if err != nil {
			return v
		}

		return rounded
	case []any:
		for i := range v {
			v[i] = roundFloats(v[i])
		}
	case map[string]any:
		for key := range v {
			v[key] = roundFloats(v[key])
		}
	}

	return value
}

func evalTool() Tool {
	return Tool{
		Name: ToolEval,
		Description: "Calculate exactly: money, totals, percentages, paces and dates.\n\n" + mz.Guide() +
			"\nEach call is a new session, so put a whole calculation in one program. " +
			"(time.now) is the current household time. Leave the offset off household times, " +
			"as in \"2027-05-12T09:00:00\".",
		Parameters: RequiredProps(
			Prop("source", "string", "Mazaa program to run"),
		),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			out, err := EvalMZ(ctx, StringArg(args, "source"), time.Now())
			return ToolResult{Text: out}, err
		},
	}
}
