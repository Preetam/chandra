package main

import (
	"encoding/json"

	"github.com/Preetam/chandra/openrouter"
)

func allTools() []openrouter.Tool {
	return []openrouter.Tool{
		funcTool("update_daily_memory",
			"Append a note to today's daily memory log. Use for facts, preferences, decisions, plans.",
			requiredProps(prop("content", "string", "Brief factual entry to append")),
		),
		funcTool("write_daily_memory",
			"Replace the entire daily memory file for one date (YYYY-MM-DD).",
			requiredProps(
				prop("date", "string", "Calendar date YYYY-MM-DD"),
				prop("content", "string", "Full new markdown body for that day"),
			),
		),
		funcTool("read_memories",
			"Read daily memory files for a date or inclusive range (YYYY-MM-DD).",
			optionalProps(
				prop("date", "string", "Single date YYYY-MM-DD"),
				prop("start_date", "string", "Start of range YYYY-MM-DD"),
				prop("end_date", "string", "End of range YYYY-MM-DD"),
			),
		),
		funcTool("search_memories",
			"Search daily and weekly memory markdown with a RE2 regexp; returns matching lines with file:line.",
			requiredProps(prop("pattern", "string", "RE2 regexp")),
		),
		funcTool("read_always",
			"Read ALWAYS.md (standing instructions loaded every turn).",
			optionalProps(),
		),
		funcTool("append_always",
			"Append a durable preference or rule to ALWAYS.md.",
			requiredProps(prop("content", "string", "Markdown to append")),
		),
		funcTool("write_always",
			"Replace the entire ALWAYS.md file. Call read_always first, then write the complete new file.",
			requiredProps(prop("content", "string", "Full new ALWAYS.md body")),
		),
	}
}

func dispatchTool(name string, args map[string]any, layout DataLayout) string {
	switch name {
	case "update_daily_memory":
		c, _ := args["content"].(string)
		if c == "" {
			return "content is required"
		}
		return updateDailyMemory(layout, c)

	case "write_daily_memory":
		d, _ := args["date"].(string)
		c, _ := args["content"].(string)
		if d == "" {
			return "date is required (YYYY-MM-DD)"
		}
		return writeDailyMemoryFull(layout, d, c)

	case "read_memories":
		date, _ := args["date"].(string)
		start, _ := args["start_date"].(string)
		end, _ := args["end_date"].(string)
		return readMemories(layout, date, start, end)

	case "search_memories":
		pat, _ := args["pattern"].(string)
		return searchMemories(layout, pat)

	case "read_always":
		s, err := readAlwaysMarkdown(layout.AlwaysMD)
		if err != nil {
			return "Error: " + err.Error()
		}
		return s

	case "append_always":
		c, _ := args["content"].(string)
		if c == "" {
			return "content is required"
		}
		if err := appendAlwaysMarkdown(layout.AlwaysMD, c); err != nil {
			return "Failed: " + err.Error()
		}
		return "Saved to ALWAYS.md."

	case "write_always":
		c, ok := args["content"].(string)
		if !ok {
			return "content is required"
		}
		if err := writeAlwaysMarkdown(layout.AlwaysMD, c); err != nil {
			return "Failed: " + err.Error()
		}
		return "ALWAYS.md updated."

	default:
		return "Unknown tool"
	}
}

type propDef struct {
	name, typ, desc string
}

func prop(name, typ, desc string) propDef { return propDef{name, typ, desc} }

func funcTool(name, desc string, params map[string]any) openrouter.Tool {
	return openrouter.Tool{
		Type: "function",
		Function: openrouter.ToolFunction{
			Name:        name,
			Description: desc,
			Parameters:  params,
		},
	}
}

func requiredProps(ps ...propDef) map[string]any {
	props := map[string]any{}
	req := make([]string, 0, len(ps))
	for _, p := range ps {
		props[p.name] = map[string]any{"type": p.typ, "description": p.desc}
		req = append(req, p.name)
	}
	return map[string]any{"type": "object", "properties": props, "required": req}
}

func optionalProps(ps ...propDef) map[string]any {
	props := map[string]any{}
	for _, p := range ps {
		props[p.name] = map[string]any{"type": p.typ, "description": p.desc}
	}
	return map[string]any{"type": "object", "properties": props}
}

func parseToolArgs(raw string) map[string]any {
	var m map[string]any
	_ = json.Unmarshal([]byte(raw), &m)
	return m
}
