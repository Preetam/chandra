package main

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/openrouter"
)

type envConfig struct {
	BotToken    string
	APIKey      string
	Model       string
	Provider    *openrouter.ProviderConfig
	Allowed     map[int64]struct{}
	PrimaryUser int64
	GroupID     int64
}

func loadEnvConfig() (envConfig, error) {
	cfg := envConfig{
		BotToken: os.Getenv("TELEGRAM_BOT_TOKEN"),
		APIKey:   os.Getenv("OPENROUTER_API_KEY"),
		Model:    os.Getenv("OPENROUTER_MODEL"),
		Provider: parseProviderConfig(os.Getenv("OPENROUTER_PROVIDER_ORDER")),
	}
	if cfg.BotToken == "" {
		return envConfig{}, errors.New("TELEGRAM_BOT_TOKEN is required")
	}
	if cfg.APIKey == "" {
		return envConfig{}, errors.New("OPENROUTER_API_KEY is required")
	}
	if cfg.Model == "" {
		cfg.Model = agent.DefaultModel
	}
	allowedRaw := os.Getenv("TELEGRAM_USER_IDS")
	var err error
	if cfg.Allowed, err = parseUserIDs(allowedRaw); err != nil {
		return envConfig{}, fmt.Errorf("TELEGRAM_USER_IDS: %w", err)
	}
	cfg.PrimaryUser = firstUserID(allowedRaw)
	if cfg.GroupID, err = parseGroupID(os.Getenv("TELEGRAM_GROUP_ID")); err != nil {
		return envConfig{}, fmt.Errorf("TELEGRAM_GROUP_ID: %w", err)
	}
	return cfg, nil
}

func parseUserID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, errors.New("set it to your numeric Telegram user id")
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id <= 0 {
		return 0, errors.New("must be a positive integer")
	}
	return id, nil
}

func parseUserIDs(s string) (map[int64]struct{}, error) {
	out := map[int64]struct{}{}
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		id, err := parseUserID(part)
		if err != nil {
			return nil, err
		}
		out[id] = struct{}{}
	}
	if len(out) == 0 {
		return nil, errors.New("set it to your numeric Telegram user id")
	}
	return out, nil
}

func firstUserID(s string) int64 {
	for part := range strings.SplitSeq(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if id, err := parseUserID(part); err == nil && id > 0 {
			return id
		}
	}
	return 0
}

func parseGroupID(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, nil
	}
	id, err := strconv.ParseInt(s, 10, 64)
	if err != nil || id >= 0 {
		return 0, errors.New("must be the negative group chat id")
	}
	return id, nil
}

// defaultProviderOrder keeps consecutive turns on one upstream so the ~23K-token
// prompt prefix stays cached. Unpinned routing spread deepseek-v4.1-flash-1214
// across ~10 providers (many fp4) and cut the cache hit rate from 82% to 68%;
// these held their caches best in production logs (Dec 2026).
var defaultProviderOrder = []string{"cloudflare", "together", "deepinfra", "fireworks", "cohere"}

// parseProviderConfig parses OPENROUTER_PROVIDER_ORDER. Unset selects
// defaultProviderOrder; "auto" or "none" hands routing entirely to OpenRouter.
// Fallbacks stay enabled so a provider outage never blocks a turn.
func parseProviderConfig(raw string) *openrouter.ProviderConfig {
	raw = strings.TrimSpace(raw)
	if strings.EqualFold(raw, "auto") || strings.EqualFold(raw, "none") {
		return nil
	}
	if raw == "" {
		raw = strings.Join(defaultProviderOrder, ",")
	}
	var order []string
	for part := range strings.SplitSeq(raw, ",") {
		if p := strings.TrimSpace(part); p != "" {
			order = append(order, p)
		}
	}
	if len(order) == 0 {
		return nil
	}
	allow := true
	return &openrouter.ProviderConfig{Order: order, AllowFallbacks: &allow}
}
