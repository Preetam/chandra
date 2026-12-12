package main

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/Preetam/chandra/internal/agent"
	"github.com/Preetam/chandra/openrouter"
)

// defaultProviderOrder prefers cache-friendly, fp8-first OpenRouter slugs so
// consecutive turns stay sticky to one upstream provider without sacrificing
// model quality or cache-read pricing.
var defaultProviderOrder = []string{"cohere", "deepinfra", "deepseek", "fireworks", "relace"}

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

// parseProviderConfig parses OPENROUTER_PROVIDER_ORDER. An empty value selects
// defaultProviderOrder with fallbacks enabled so consecutive turns stay sticky
// to one upstream provider (preserving prefix cache hits) while automatically
// failing over during provider outages. "auto" or "none" delegates routing
// completely to OpenRouter.
func parseProviderConfig(raw string) *openrouter.ProviderConfig {
	raw = strings.TrimSpace(raw)
	if strings.EqualFold(raw, "auto") || strings.EqualFold(raw, "none") {
		return nil
	}
	allow := true
	if raw == "" {
		return &openrouter.ProviderConfig{
			Order:          slices.Clone(defaultProviderOrder),
			AllowFallbacks: &allow,
		}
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
	return &openrouter.ProviderConfig{Order: order, AllowFallbacks: &allow}
}
