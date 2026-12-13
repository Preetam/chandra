package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"

	"cel.dev/cel-go/cel"
	"cel.dev/cel-go/common/types"
	"cel.dev/cel-go/common/types/ref"
	"cel.dev/cel-go/common/types/traits"
	"cel.dev/cel-go/ext"
)

const (
	// evalCostLimit bounds CEL runtime evaluation steps so adversarial or
	// accidentally quadratic comprehensions fail fast instead of burning CPU.
	evalCostLimit uint64 = 100_000
	// maxDurationDays keeps days(n) safely within Go time.Duration's ~292-year
	// int64 range so large arguments return a clean error instead of wrapping.
	maxDurationDays = 100_000
)

// sharedCELEnv compiles the immutable CEL environment once per process. CEL
// environments are safe for concurrent Program compilation, and reusing the
// environment avoids re-registering standard and extension libraries on every
// eval call.
var (
	celEnvOnce sync.Once
	celEnv     *cel.Env
	celEnvErr  error
)

func sharedCELEnv() (*cel.Env, error) {
	celEnvOnce.Do(func() {
		celEnv, celEnvErr = cel.NewEnv(
			cel.Variable("now", cel.TimestampType),
			cel.CrossTypeNumericComparisons(true),
			ext.Math(),
			ext.Lists(),
			ext.Strings(),
			ext.Bindings(),
			daysFunc(),
			daysBetweenFunc(),
			avgFunc(),
		)
	})
	return celEnv, celEnvErr
}

func daysFunc() cel.EnvOption {
	return cel.Function("days",
		cel.Overload("days_int", []*cel.Type{cel.IntType}, cel.DurationType,
			cel.UnaryBinding(func(v ref.Val) ref.Val {
				n, ok := v.Value().(int64)
				if !ok {
					return types.NewErr("days: expected int")
				}
				if n < -maxDurationDays || n > maxDurationDays {
					return types.NewErr("days: value out of range")
				}
				return types.Duration{Duration: time.Duration(n) * 24 * time.Hour}
			}),
		),
		cel.Overload("days_double", []*cel.Type{cel.DoubleType}, cel.DurationType,
			cel.UnaryBinding(func(v ref.Val) ref.Val {
				d, ok := v.Value().(float64)
				if !ok || math.IsNaN(d) || math.IsInf(d, 0) {
					return types.NewErr("days: expected finite double")
				}
				if d < -maxDurationDays || d > maxDurationDays {
					return types.NewErr("days: value out of range")
				}
				return types.Duration{Duration: time.Duration(math.Round(d * float64(24*time.Hour)))}
			}),
		),
	)
}

func daysBetweenFunc() cel.EnvOption {
	return cel.Function("days_between",
		cel.Overload("days_between_ts_ts", []*cel.Type{cel.TimestampType, cel.TimestampType}, cel.DoubleType,
			cel.BinaryBinding(func(startVal, endVal ref.Val) ref.Val {
				start, ok1 := startVal.Value().(time.Time)
				end, ok2 := endVal.Value().(time.Time)
				if !ok1 || !ok2 {
					return types.NewErr("days_between: expected timestamps")
				}
				return types.Double(end.Sub(start).Hours() / 24.0)
			}),
		),
	)
}

func avgFunc() cel.EnvOption {
	return cel.Function("avg",
		cel.Overload("avg_list_double", []*cel.Type{cel.ListType(cel.DoubleType)}, cel.DoubleType, cel.UnaryBinding(avgDoubles)),
		cel.Overload("avg_list_int", []*cel.Type{cel.ListType(cel.IntType)}, cel.DoubleType, cel.UnaryBinding(avgInts)),
		cel.Overload("avg_list_duration", []*cel.Type{cel.ListType(cel.DurationType)}, cel.DurationType, cel.UnaryBinding(avgDurations)),
	)
}

func extractNonEmptyList(v ref.Val) (traits.Lister, int64, ref.Val) {
	lister, ok := v.(traits.Lister)
	if !ok {
		return nil, 0, types.NewErr("avg: expected list")
	}
	sz, ok := lister.Size().(types.Int)
	if !ok || sz <= 0 {
		return nil, 0, types.NewErr("avg: empty list")
	}
	return lister, int64(sz), nil
}

func avgDoubles(v ref.Val) ref.Val {
	lister, n, errVal := extractNonEmptyList(v)
	if errVal != nil {
		return errVal
	}
	var sum float64
	for i := range n {
		f, ok := lister.Get(types.Int(i)).Value().(float64)
		if !ok {
			return types.NewErr("avg: expected double element")
		}
		sum += f
	}
	return types.Double(sum / float64(n))
}

func avgInts(v ref.Val) ref.Val {
	lister, n, errVal := extractNonEmptyList(v)
	if errVal != nil {
		return errVal
	}
	var sum int64
	for i := range n {
		x, ok := lister.Get(types.Int(i)).Value().(int64)
		if !ok {
			return types.NewErr("avg: expected int element")
		}
		sum += x
	}
	return types.Double(float64(sum) / float64(n))
}

func avgDurations(v ref.Val) ref.Val {
	lister, n, errVal := extractNonEmptyList(v)
	if errVal != nil {
		return errVal
	}
	var sum int64
	for i := range n {
		d, ok := lister.Get(types.Int(i)).Value().(time.Duration)
		if !ok {
			return types.NewErr("avg: expected duration element")
		}
		sum += int64(d)
	}
	return types.Duration{Duration: time.Duration(sum / n)}
}

// EvalCEL compiles and evaluates a sandboxed CEL expression with `now` bound
// to now (defaulting to current PT time when zero).
func EvalCEL(ctx context.Context, expr string, now time.Time) (string, error) {
	expr = strings.TrimSpace(expr)
	if expr == "" {
		return "", errors.New("expression is required")
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	env, err := sharedCELEnv()
	if err != nil {
		return "", fmt.Errorf("init cel env: %w", err)
	}
	prg, err := compileCEL(env, expr)
	if err != nil {
		return "", err
	}
	if now.IsZero() {
		now = time.Now().In(LoadTimezone())
	}
	out, _, err := prg.ContextEval(ctx, map[string]any{"now": now})
	if err != nil {
		return "", err
	}
	return formatCELVal(out), nil
}

func compileCEL(env *cel.Env, expr string) (cel.Program, error) {
	ast, issues := env.Compile(expr)
	if issues != nil && issues.Err() != nil {
		return nil, issues.Err()
	}
	return env.Program(ast, cel.CostLimit(evalCostLimit), cel.InterruptCheckFrequency(100))
}

func formatCELVal(val ref.Val) string {
	if val == nil {
		return "null"
	}
	norm := normalizeCELVal(val)
	if s, ok := norm.(string); ok {
		return s
	}
	if b, err := json.Marshal(norm); err == nil {
		return string(b)
	}
	return fmt.Sprint(norm)
}

func normalizeCELVal(val ref.Val) any {
	if val == nil {
		return nil
	}
	if lister, ok := val.(traits.Lister); ok {
		return normalizeCELList(lister)
	}
	if mapper, ok := val.(traits.Mapper); ok {
		return normalizeCELMap(mapper)
	}
	return normalizeScalar(val.Value())
}

func normalizeCELList(l traits.Lister) []any {
	sz, ok := l.Size().(types.Int)
	if !ok || sz <= 0 {
		return []any{}
	}
	n := int64(sz)
	out := make([]any, 0, n)
	for i := range n {
		out = append(out, normalizeCELVal(l.Get(types.Int(i))))
	}
	return out
}

func normalizeCELMap(m traits.Mapper) map[string]any {
	out := map[string]any{}
	it := m.Iterator()
	for it.HasNext() == types.True {
		k := it.Next()
		out[fmt.Sprint(k.Value())] = normalizeCELVal(m.Get(k))
	}
	return out
}

func normalizeScalar(v any) any {
	switch x := v.(type) {
	case time.Duration:
		return x.String()
	case time.Time:
		return x.In(LoadTimezone()).Format(time.RFC3339)
	case float64:
		return cleanFloat(x)
	case int64:
		return x
	case uint64:
		return x
	case bool, string:
		return x
	default:
		return fmt.Sprint(x)
	}
}

func cleanFloat(v float64) any {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return strconv.FormatFloat(v, 'g', -1, 64)
	}
	s := strconv.FormatFloat(v, 'g', 12, 64)
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return f
	}
	return v
}

func evalTool() Tool {
	return Tool{
		Name: ToolEval,
		Description: "Evaluate a CEL expression for exact math, budgets, pace/durations, or date math. " +
			"Use consistent numeric types (e.g. 12684.15 - 4150.0, double(x) / 7.0), RFC3339 timestamps (e.g. days_between(timestamp(\"2026-10-01T00:00:00Z\"), now), NOT JS Date or date()), " +
			"and CEL comprehension syntax list.map(x, expr) (not JS =>). " +
			"Helpers: days(n) (int or double) for day durations (timestamp(\"2026-10-01T00:00:00Z\") + days(18)), days_between(startTs, endTs), " +
			"avg([duration(\"11m16s\"), duration(\"9m31s\")]) or avg([1.0, 2.0]), duration(\"11m16s\") - duration(\"10m51s\"), " +
			"now (current PT timestamp), math.round/floor/ceil/abs/sqrt/greatest/least, and cel.bind.",
		Parameters: RequiredProps(
			Prop("expression", "string", "CEL expression to evaluate"),
		),
		Handler: func(ctx context.Context, args map[string]any) (ToolResult, error) {
			out, err := EvalCEL(ctx, StringArg(args, "expression"), time.Time{})
			return ToolResult{Text: out}, err
		},
	}
}
